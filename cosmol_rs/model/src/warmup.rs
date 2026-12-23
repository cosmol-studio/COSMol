//! Shared first-use GPU warmup for an already loaded model.
use crate::{COSMol, ConformerOptions, DockingBatch, DockingOptions};
use cosmol_dock_utils::{
    AtomGraph, Bond, Ligand, PreparedDocking, PreparedLigand, PreparedProtein, Protein,
    UnboundLigand,
};

use anyhow::{Result, ensure};
use burn::tensor::{DType, Shape, Tensor, TensorData};
use burn_cubecl::{ops::numeric, tensor::CubeTensor};
use cubecl::bytes::Bytes;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Output {
    Left,
    Right,
    Separate,
}

impl COSMol {
    /// Run the same synthetic workloads as the CLI without reading input files.
    /// Use a dedicated model so adaptive batch limits do not affect later jobs.
    pub fn warmup(&self) -> Result<()> {
        let gpu = self.gpu;
        let sample = synthetic_complex(4, 64, 13)?;
        if self.ranker.is_some() {
            ranker_binops(gpu)?;
            self.warmup_ranker_activation()?;
            self.warmup_pockets(&sample)?;
            self.warmup_strict_matmuls()?;
            let one_step = DockingOptions {
                steps: 1,
                ..Default::default()
            };
            // Cover full pocket batches, an odd tail and the scoring cap above 999 atoms.
            let large =
                DockingBatch::collate(vec![synthetic_complex(12, 1234, 13)?])?.into_device(gpu);
            self.dock(&large, &one_step)?;
            let blind = DockingBatch::collate(vec![sample.clone()])?.into_device(gpu);
            self.dock(&blind, &one_step)?;
            // Cover dock and screening batches, including partial batches.
            let mut fixed = sample.clone();
            fixed.pocket_center = Some([0.; 3]);
            self.warmup_batches(fixed, (1..=40).chain([80, 160, 320, 640]))?;

            // A single isolated atom takes the no-edge branch in both backbones.
            let mut isolated = synthetic_complex(3, 16, 1)?;
            isolated.pocket_center = Some([100.; 3]);
            self.warmup_batches(isolated, 1..=40)?;

            // Narrow reductions and different alignments of flattened ligand vectors.
            for atoms in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 32] {
                let mut small = synthetic_complex(3, 16, atoms)?;
                small.pocket_center = Some([0.; 3]);
                self.warmup_batches(small, [1, 2, 3, 4, 7, 8, 16])?;
            }
        }
        let input = UnboundLigand {
            heavy_indices: (0..sample.ligand.nodes().graph.elements.len()).collect(),
            ligand: sample.ligand,
        };
        // Standalone conformers and screening support use different batch sizes.
        // With 13 atoms and xyz coordinates these sizes span the 1/2/4/8
        // warp copy kernels selected by CubeDim::new for short conformer tails.
        let short = [1, 2, 4].map(|num_conformations| ConformerOptions {
            num_conformations,
            ..ConformerOptions::standalone()
        });
        for options in short
            .into_iter()
            .chain([ConformerOptions::standalone(), ConformerOptions::default()])
        {
            self.generate_conformers(
                std::slice::from_ref(&input),
                &ConformerOptions {
                    steps: 2,
                    ..options
                },
            )?;
        }
        self.memory_cleanup()?;
        Ok(())
    }

    fn warmup_batches(
        &self,
        input: PreparedDocking,
        counts: impl IntoIterator<Item = usize>,
    ) -> Result<()> {
        let jobs = DockingBatch::collate(vec![input])?.into_device(self.gpu);
        for count in counts {
            self.dock(
                &jobs,
                &DockingOptions {
                    steps: 1,
                    num_conformations: count,
                    pose_batch_size: count,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }

    fn warmup_ranker_activation(&self) -> Result<()> {
        // Exercise both writable and shared inputs for the FP32 DyT activation.
        use crate::network::try_download;
        for rows in [1, 2, 4, 8, 16] {
            // Start from a materialized tensor: a lazy fill may itself fuse
            // with the activation and would exercise a different expression.
            let x = Tensor::<2>::from_data(
                TensorData::new(vec![1f32; rows * 128], [rows, 128]),
                &self.device,
            );
            try_download((x.clone() * 0.5).tanh())?;
            try_download((x * 0.5).tanh())?;
            let n = Tensor::<3>::from_data(
                TensorData::new(vec![1f32; rows * 128], [rows, 1, 128]),
                &self.device,
            );
            try_download((n.clone() * 0.5).tanh())?;
            try_download((n * 0.5).tanh())?;
        }
        Ok(())
    }

    fn warmup_strict_matmuls(&self) -> Result<()> {
        // Ranker projections use FP32 SIMT with a transposed right operand.
        for (k, n) in [
            (128, 128),
            (128, 256),
            (128, 384),
            (256, 256),
            (256, 1),
            (512, 256),
        ] {
            let weight = Tensor::<2>::zeros([n, k], &self.device).transpose();
            for m in [
                1, 2, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 513, 1024, 2048, 4096,
            ] {
                let x = Tensor::<2>::zeros([m, k], &self.device);
                crate::network::try_download(crate::strict_matmul::matmul(x, weight.clone()))?;
            }
        }
        Ok(())
    }

    fn warmup_pockets(&self, sample: &PreparedDocking) -> Result<()> {
        use crate::network::try_download;
        use cosmol_dock_utils::graph::{SpatialIndex, rank_centers};
        // Edge vectors are cast in groups of 3. Small complete graphs with
        // 2, 6, 8 and 10 nodes exercise all four CUDA launch widths.
        for nodes in [2, 6, 8, 10] {
            let tiny = synthetic_complex(3, nodes, 1)?;
            try_download(self.joint.pocket(&tiny.protein.backbone_graph()))?;
        }
        // Only the selection length controls the projection's M = 3 * CB.
        // Reuse valid indices so large M does not require a huge spatial graph.
        let mut graph = sample.protein.backbone_graph();
        let indices = graph.ligand_indices.clone();
        for count in projection_counts(32768) {
            graph.ligand_indices = indices.iter().copied().cycle().take(count).collect();
            try_download(self.joint.pocket(&graph))?;
        }
        let protein = &sample.protein.nodes().graph;
        let index = SpatialIndex::new(&protein.positions, 8.0);
        for count in projection_counts(crate::docking::DEFAULT_POCKET_CHUNK_SIZE) {
            let centers = vec![[0.; 3]; count];
            let graph = rank_centers(protein, &index, &centers, 8.);
            try_download(self.joint.rank(&graph))?;
        }
        Ok(())
    }
}

// Autotune rounds M up to a power of two. The compiled blueprint also
// depends on actual tile boundaries and the vector width of the tail.
fn projection_counts(max: usize) -> Vec<usize> {
    let mut counts = std::collections::BTreeSet::new();
    for power in 0..=max.ilog2() {
        let n = 1usize << power;
        for tail in [0, 1, 2, 4, 8, 16, 32, 64] {
            if n > tail {
                counts.insert(n - tail);
            }
        }
        // 3 * count crosses its bucket boundary inside this interval.
        counts.insert(n / 3 + 1);
    }
    counts.into_iter().collect()
}

// Exercise output alias choices inside the ranker part of the shared workload.
fn ranker_binops(gpu: usize) -> Result<()> {
    let device = cubecl::Device::Cuda(cubecl::device::CudaDevice::new(gpu));
    let client = device.client();
    let tensor = |dims: &[usize], pitched: bool| {
        let shape = Shape::from(dims);
        let len = shape.num_elements() * if pitched { 2 } else { 1 };
        let handle = client.create(Bytes::from_elems(vec![1f32; len]));
        let mut t =
            CubeTensor::new_contiguous(client.clone(), device.clone(), shape, handle, DType::F32);
        if pitched {
            // A view of half the channels of a wider projection.
            t.meta.strides_mut()[0] *= 2;
        }
        t
    };

    let run = |op: fn(CubeTensor, CubeTensor) -> CubeTensor,
               left: &[usize],
               right: &[usize],
               pitched: bool|
     -> Result<()> {
        for output in [Output::Left, Output::Right, Output::Separate] {
            // A broadcast operand cannot hold the expanded result.
            if output == Output::Right && left != right {
                continue;
            }
            let lhs = tensor(left, false);
            let rhs = tensor(right, pitched);
            let id = |t: &CubeTensor| t.handle.clone().binding().memory.id();
            let (l, r) = (id(&lhs), id(&rhs));
            // CubeCL permits up to two handle references for in-place writes.
            let share = |t: &CubeTensor| [t.handle.clone(), t.handle.clone()];
            let _left = (output != Output::Left).then(|| share(&lhs));
            let _right = (output != Output::Right).then(|| share(&rhs));
            let result = op(lhs, rhs);
            let actual = match id(&result) {
                x if x == l => Output::Left,
                x if x == r => Output::Right,
                _ => Output::Separate,
            };
            ensure!(
                actual == output,
                "ranker warmup {left:?} {right:?} pitched={pitched}: expected {output:?}, got {actual:?}"
            );
        }
        Ok(())
    };

    // Four FP32 lanes per unit, with 1/2/4/8 planes per workgroup.
    for rows in [1, 2, 4, 8, 128] {
        let matrix = &[rows, 128];
        for op in [numeric::add, numeric::sub, numeric::mul] {
            run(op, matrix, matrix, false)?;
        }
        run(numeric::add, matrix, matrix, true)?;
        for op in [numeric::add, numeric::mul] {
            run(op, matrix, &[1, 128], false)?;
        }
        run(numeric::mul, &[rows, 3, 128], &[rows, 1, 128], false)?;
    }
    cubecl::future::block_on(client.sync())?;
    Ok(())
}

fn synthetic_complex(side: u32, backbone: usize, atoms: u32) -> Result<PreparedDocking> {
    fn graph(n: u32, side: u32) -> AtomGraph {
        AtomGraph {
            elements: vec![6; n as usize],
            positions: (0..n)
                .map(|i| {
                    [
                        (i % side) as f32 * 2. - side as f32 + 1.,
                        (i / side % side) as f32 * 2. - side as f32 + 1.,
                        (i / (side * side)) as f32 * 2. - side as f32 + 1.,
                    ]
                })
                .collect(),
            bonds: (1..n)
                .flat_map(|i| {
                    [
                        Bond {
                            src: i - 1,
                            dst: i,
                            kind: 1,
                        },
                        Bond {
                            src: i,
                            dst: i - 1,
                            kind: 1,
                        },
                    ]
                })
                .collect(),
            chirality: vec![0; n as usize],
            centers: vec![],
        }
    }
    let protein = graph(side.pow(3), side);

    Ok(PreparedDocking {
        seed: None,
        name: "warmup".into(),
        ligand: PreparedLigand::new(Ligand {
            graph: graph(atoms, 4),
            sdf_template: String::new(),
        })?
        .into(),
        protein: PreparedProtein::new(Protein {
            backbone_positions: protein.positions[..backbone].to_vec(),
            backbone_atom_types: [3, 4].repeat(backbone / 2),
            backbone_residue_types: vec![0; backbone],
            graph: protein,
        })?
        .into(),
        pocket_center: None,
    })
}
