use burn::tensor::{Device, Int, Tensor};
use cosmol_dock_model::{
    DockingBatch,
    gpu_graph::{GpuDockingGraph, StaticGraphData},
    network::{GpuGraph, download},
};
use cosmol_dock_utils::{
    docking_graph::DockingGraphBuilder,
    graph::{Graph, SpatialIndex},
    *,
};
use std::sync::Arc;
fn ints(t: Tensor<1, Int>) -> Vec<i32> {
    t.into_data().try_to_vec().unwrap()
}
fn compare(a: GpuGraph, b: &Graph) {
    assert_eq!(a.nodes, b.elements.len(), "nodes");
    macro_rules! eq {
        ($a:ident,$b:ident) => {
            assert_eq!(ints(a.$a), b.$b, "{}", stringify!($a));
        };
    }
    eq!(x, elements);
    eq!(chirality, chirality);
    eq!(ligand_mask, ligand_mask);
    eq!(src, src);
    eq!(dst, dst);
    eq!(types, kinds);
    eq!(edge_chiral, edge_chiral);
    eq!(ptr, indptr);
    eq!(ligand, ligand_indices);
    assert_eq!(
        ints(a.ligand_ptr),
        b.ligand_ptr.iter().map(|&v| v as i32).collect::<Vec<_>>()
    );
    let fp32 = a.vectors.dtype() == burn::tensor::DType::F32;
    let expected: Vec<f32> = b
        .vectors
        .iter()
        .flatten()
        .map(|&v| {
            if fp32 {
                v
            } else {
                half::f16::from_f32(v).to_f32()
            }
        })
        .collect();
    assert_eq!(download(a.vectors), expected, "vectors");
}
fn prepared((ligand, protein): &(Ligand, Protein)) -> anyhow::Result<PreparedDocking> {
    Ok(PreparedDocking {
        seed: None,
        name: "test".into(),
        ligand: Arc::new(PreparedLigand::deferred(ligand.clone())?),
        protein: Arc::new(PreparedProtein::without_backbone_edges(protein.clone())?),
        pocket_center: None,
    })
}
fn synthetic(p: usize) -> (Ligand, Protein) {
    let ligand = AtomGraph {
        elements: vec![6, 7, 8, 6],
        positions: vec![[0., 0., 0.], [1., 0., 0.], [20., 0., 0.], [0., 1., 0.]],
        bonds: vec![
            Bond {
                src: 3,
                dst: 0,
                kind: 4,
            },
            Bond {
                src: 2,
                dst: 0,
                kind: 1,
            },
            Bond {
                src: 0,
                dst: 0,
                kind: 2,
            },
        ],
        chirality: vec![1, 0, 0, 0],
        centers: vec![(0, [2, 1, -1])],
    };
    let protein = AtomGraph {
        elements: (0..p).map(|i| 6 + (i % 3) as i32).collect(),
        positions: (0..p)
            .map(|i| {
                if i == 0 {
                    [8., 0., 0.]
                } else if i == 1 {
                    [f32::from_bits(8f32.to_bits() - 1), 0., 0.]
                } else {
                    [
                        (i % 23) as f32 - 11.,
                        ((i / 23) % 13) as f32 - 6.,
                        (i / 299) as f32 - 2.,
                    ]
                }
            })
            .collect(),
        bonds: (1..p)
            .flat_map(|i| {
                [
                    Bond {
                        src: (i - 1) as u32,
                        dst: i as u32,
                        kind: 1,
                    },
                    Bond {
                        src: i as u32,
                        dst: (i - 1) as u32,
                        kind: 2,
                    },
                ]
            })
            .collect(),
        chirality: vec![0; p],
        centers: vec![],
    };
    (
        Ligand {
            graph: ligand,
            sdf_template: String::new(),
        },
        Protein {
            graph: protein,
            backbone_positions: vec![],
            backbone_atom_types: vec![],
            backbone_residue_types: vec![],
        },
    )
}
#[test]
#[ignore = "requires CUDA; COSMOL_GPU defaults to 1"]
fn gpu_graph_exact_cpu_csr_and_reuse() -> anyhow::Result<()> {
    cosmol_dock_model::allow_compilation();
    cosmol_dock_model::initialize();
    let gpu = std::env::var("COSMOL_GPU").unwrap_or("1".into()).parse()?;
    let d = Device::cuda(gpu);
    let mut cases = vec![synthetic(1), synthetic(787)];
    let root =
        std::path::PathBuf::from(std::env::var_os("COSMOL_ASSETS").ok_or_else(|| {
            anyhow::anyhow!("set COSMOL_ASSETS to the molecular fixture directory")
        })?);
    for (name, protein) in [("6fe5", "6fe5_protein.pdb"), ("1sre", "1sre_clean.pdb")] {
        cases.push((
            chemistry::ligand(&root.join(format!("input/{name}_ligand.sdf")))?,
            chemistry::protein(&root.join("input").join(protein))?,
        ));
    }
    let inputs = cases
        .iter()
        .map(prepared)
        .collect::<anyhow::Result<Vec<_>>>()?;
    let batch = DockingBatch::collate(inputs)?.into_device(gpu);
    let shared = batch.graph().clone();
    let ids = [0, 1, 2, 3, 2];
    let mut plan = GpuDockingGraph::new(shared, &ids, &d)?;
    for layout in [
        vec![0, 1, 2, 3, 2],
        vec![3],
        vec![1, 0, 3],
        vec![0, 1, 2, 3, 2],
    ] {
        plan.reconfigure(&layout)?;
        let ids = &layout;
        for (cutoff, cap, shift) in [
            (8., 9999, 0.),
            (6., 999, 0.),
            (8., 1, 0.),
            (8., 0, 0.),
            (8., 9999, 1000.),
            (8., 9999, 0.),
        ] {
            let positions: Vec<Vec<Point>> = ids
                .iter()
                .enumerate()
                .map(|(k, &i)| {
                    cases[i]
                        .0
                        .graph
                        .positions
                        .iter()
                        .map(|p| [p[0] + shift + k as f32 * 0.07, p[1], p[2]])
                        .collect()
                })
                .collect();
            let graphs: Vec<_> = ids
                .iter()
                .zip(&positions)
                .map(|(&i, p)| {
                    let c = &cases[i];
                    DockingGraphBuilder::new(&c.0.graph, &c.1.graph).build(
                        &SpatialIndex::new(&c.1.graph.positions, 8.),
                        p,
                        cutoff,
                        cap,
                    )
                })
                .collect();
            eprintln!("cutoff={cutoff} cap={cap} shift={shift}");
            compare(
                plan.build(positions.iter().map(|p| p.as_slice()), cutoff, cap)?,
                &Graph::batch(&graphs),
            );
            compare(
                plan.build_fp32(positions.iter().map(|p| p.as_slice()), cutoff, cap)?,
                &Graph::batch(&graphs),
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA; COSMOL_GPU defaults to 1"]
fn gpu_graph_cutoff_rounding_and_empty_edges() -> anyhow::Result<()> {
    cosmol_dock_model::allow_compilation();
    cosmol_dock_model::initialize();
    let gpu = std::env::var("COSMOL_GPU").unwrap_or("1".into()).parse()?;
    let d = Device::cuda(gpu);
    let mut c = synthetic(1);
    let ligand = &mut c.0;
    ligand.graph.elements = vec![6];
    ligand.graph.chirality = vec![0];
    ligand.graph.positions = vec![[0.; 3]];
    ligand.graph.bonds.clear();
    ligand.graph.centers.clear();
    let protein = &mut c.1;
    let mut positions = Vec::new();
    for i in 1u32..16385 {
        let hash = i.wrapping_mul(1664525).wrapping_add(1013904223);
        let v = [
            (hash & 1023) as f32 - 511.,
            ((hash >> 10) & 1023) as f32 - 511.,
            ((hash >> 20) & 1023) as f32 - 511.,
        ];
        let norm = dot(v, v).sqrt();
        let v = v.map(|x| x * 8. / norm);
        for offset in [-1i32, 0, 1] {
            positions.push(v.map(|x| {
                if x == 0.0 {
                    x
                } else {
                    f32::from_bits(x.to_bits().wrapping_add_signed(offset))
                }
            }));
        }
    }
    let n = positions.len();
    protein.graph.positions = positions;
    protein.graph.elements = vec![6; n];
    protein.graph.chirality = vec![0; n];
    protein.graph.bonds.clear();
    let mut plan = GpuDockingGraph::new(
        DockingBatch::collate(vec![prepared(&c)?])?
            .into_device(gpu)
            .graph()
            .clone(),
        &[0],
        &d,
    )?;
    let origin = [[0.; 3]];
    let far = [[1000.; 3]];
    for p in [&origin, &far, &origin] {
        let cpu = DockingGraphBuilder::new(&c.0.graph, &c.1.graph).build(
            &SpatialIndex::new(&c.1.graph.positions, 8.),
            p,
            8.,
            99999,
        );
        compare(
            plan.build([p.as_slice()], 8., 99999)?,
            &Graph::batch(&[cpu]),
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA; COSMOL_GPU defaults to 1"]
fn conformer_graph_matches_cpu_in_both_precisions() -> anyhow::Result<()> {
    cosmol_dock_model::allow_compilation();
    cosmol_dock_model::initialize();
    let gpu = std::env::var("COSMOL_GPU").unwrap_or("1".into()).parse()?;
    let device = Device::cuda(gpu);
    let c = synthetic(1);
    let atoms = &c.0.graph;
    let mut p = atoms.positions.clone();
    p[1][0] = 1.012345;
    let expected = graph::conformation(atoms, &p, 8.0);
    let input = UnboundLigand {
        ligand: Arc::new(PreparedLigand::deferred(c.0)?),
        heavy_indices: vec![0, 1, 2, 3],
    };
    let shared = StaticGraphData::ligand_only(&[input], gpu)?;
    let mut plan = GpuDockingGraph::new(shared, &[0], &device)?;
    let coords = Tensor::<2>::from_data(
        burn::tensor::TensorData::new(p.as_flattened().to_vec(), [p.len(), 3]),
        &device,
    );
    compare(
        plan.build_tensor::<half::f16>(coords.clone(), 8.0, 999)?,
        &expected,
    );
    compare(plan.build_tensor::<f32>(coords, 8.0, 999)?, &expected);
    Ok(())
}

#[test]
#[ignore = "requires CUDA; COSMOL_GPU defaults to 6"]
fn batch_prefix_uses_active_poses_after_resize() -> anyhow::Result<()> {
    cosmol_dock_model::allow_compilation();
    cosmol_dock_model::initialize();
    let gpu = std::env::var("COSMOL_GPU").unwrap_or("6".into()).parse()?;
    let cases = [synthetic(1), synthetic(37)];
    let inputs = cases
        .iter()
        .map(prepared)
        .collect::<anyhow::Result<Vec<_>>>()?;
    let batch = DockingBatch::collate(inputs)?.into_device(gpu);
    let mut plan = GpuDockingGraph::new(batch.graph().clone(), &[0], &Device::cuda(gpu))?;
    let expected = cases
        .iter()
        .map(|(l, p)| {
            DockingGraphBuilder::new(&l.graph, &p.graph).build(
                &SpatialIndex::new(&p.graph.positions, 8.),
                &l.graph.positions,
                8.,
                999,
            )
        })
        .collect::<Vec<_>>();
    // A short tail must not scan unused entries in the previous, larger buffers.
    for n in [40, 1, 7, 16, 39, 2, 40] {
        let ids = (0..n).map(|i| i % 2).collect::<Vec<_>>();
        plan.reconfigure(&ids)?;
        let graphs = ids.iter().map(|&i| expected[i].clone()).collect::<Vec<_>>();
        let positions = || ids.iter().map(|&i| cases[i].0.graph.positions.as_slice());
        let reference = Graph::batch(&graphs);
        compare(plan.build(positions(), 8., 999)?, &reference);
        compare(plan.build_fp32(positions(), 8., 999)?, &reference);
    }
    Ok(())
}
