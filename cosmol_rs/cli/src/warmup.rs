//! First-use GPU warmup. Only the CLI opts in; library inference is unchanged.
use anyhow::Result;
use cosmol_dock_model::{
    COSMol, ConformerOptions, DockingBatch, DockingOptions, ModelConfig, fused,
};
use cosmol_dock_utils::{
    AtomGraph, Bond, Ligand, PreparedDocking, PreparedLigand, PreparedProtein, Protein,
    UnboundLigand,
};
use cubecl_environment::persistence::{CacheOption, Namespace, Store, StoreOptions};
use std::time::Instant;

pub fn once(config: &ModelConfig, gpu: usize) {
    if let Err(error) = prepare(config, gpu) {
        eprintln!("GPU warmup incomplete ({error:#}). Continuing with on-demand compilation.");
    }
}

fn prepare(config: &ModelConfig, gpu: usize) -> Result<()> {
    cosmol_dock_model::initialize();
    let context = cudarc::driver::CudaContext::new(gpu)?;
    // Match the CUDA driver version used by the CUBIN cache.
    let mut driver = 0;
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver).result()? };
    // Store completion alongside the kernels so clearing the cache also resets warmup.
    let key = format!(
        "{:?}/{:?}/{driver}/{:?}/{:?}/{}",
        buildid::build_id(),
        context.compute_capability()?,
        fused::mode(),
        config.precision,
        config.ranker.is_some()
    );
    let mut ready = Store::<String, bool>::new(
        StoreOptions::new()
            .storage(Namespace::new("cosmol/warmup"))
            .cache(CacheOption::Eager),
    );
    if ready.get(&key) == Some(&true) {
        return Ok(());
    }
    let start = Instant::now();
    eprintln!("Preparing GPU kernels for first use on GPU {gpu}...");
    // Keep adaptive batch limits separate from the real job.
    let model = COSMol::load(config, gpu)?;
    let sample = synthetic_complex(4, 64)?;
    if config.ranker.is_some() {
        model.warmup_ranker_binops()?;
        let one_step = DockingOptions {
            steps: 1,
            ..Default::default()
        };
        // Cover full pocket batches, an odd tail and the scoring cap above 999 atoms.
        let large = DockingBatch::collate(vec![synthetic_complex(12, 1234)?])?.into_device(gpu);
        model.dock(&large, &one_step)?;
        let blind = DockingBatch::collate(vec![sample.clone()])?.into_device(gpu);
        model.dock(&blind, &one_step)?;
        let mut fixed = sample.clone();
        fixed.pocket_center = Some([0.; 3]);
        let jobs = DockingBatch::collate(vec![fixed])?.into_device(gpu);
        // Screening uses the same forward pass with a fixed center and larger batches.
        for count in [80, 160, 320, 640] {
            model.dock(
                &jobs,
                &DockingOptions {
                    num_conformations: count,
                    pose_batch_size: count,
                    ..one_step
                },
            )?;
        }
    }
    let input = UnboundLigand {
        heavy_indices: (0..sample.ligand.nodes().graph.elements.len()).collect(),
        ligand: sample.ligand,
    };
    // Standalone conformers and screening support use different batch sizes.
    for options in [ConformerOptions::standalone(), ConformerOptions::default()] {
        model.generate_conformers(
            std::slice::from_ref(&input),
            &ConformerOptions {
                steps: 2,
                ..options
            },
        )?;
    }
    model.memory_cleanup()?;
    ready
        .insert(key, true)
        .map_err(|_| anyhow::anyhow!("cannot persist warmup status"))?;
    eprintln!(
        "GPU kernel warmup completed in {:.2}s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn synthetic_complex(side: u32, backbone: usize) -> Result<PreparedDocking> {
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
            graph: graph(13, 4),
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
