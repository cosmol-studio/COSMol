//! First-use GPU warmup. Only the CLI opts in; library inference is unchanged.
use anyhow::Result;
use cosmol_dock_model::{ConformerOptions, DockingOptions, ModelConfig, fused};
use cosmol_dock_utils::{AtomGraph, Bond, Ligand, PreparedComplex, Protein, UnboundLigand};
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
    let mut models = config.clone();
    // A standalone Joint installation does not require the optional ranker.
    if models.ranker.is_none() {
        let ranker = models.joint.with_file_name("Pose_ranker_v6.ckpt");
        if ranker.is_file() {
            models.ranker = Some(ranker);
        }
    }
    // Store completion alongside the kernels so clearing the cache also resets warmup.
    let key = format!(
        "{:?}/{:?}/{driver}/{:?}/{:?}/{:?}/{:?}/{}",
        buildid::build_id(),
        context.compute_capability()?,
        fused::mode(),
        models.precision,
        models.pocket_precision,
        models.ranker_precision,
        models.ranker.is_some()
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
    // Keep replay plans and adaptive batch limits separate from the real job.
    let mut runtime = models.load(gpu)?;
    let mut sample = synthetic_complex(4, 64);
    if models.ranker.is_some() {
        let one_step = DockingOptions {
            steps: 1,
            ..Default::default()
        };
        // Cover full pocket batches, an odd tail and the scoring cap above 999 atoms.
        runtime.infer(&[synthetic_complex(12, 1234)], &one_step)?;
        runtime.infer(std::slice::from_ref(&sample), &one_step)?;
        sample.pocket_center = Some([0.; 3]);
        // Screening uses the same forward pass with a fixed center and larger batches.
        for count in [80, 160, 320, 640] {
            runtime.infer(
                std::slice::from_ref(&sample),
                &DockingOptions {
                    num_conformations: count,
                    pose_batch_size: count,
                    ..one_step
                },
            )?;
        }
        runtime.enable_conformations(&models.joint, models.precision.flags().0)?;
    }
    let input = UnboundLigand {
        heavy_indices: (0..sample.ligand.graph.elements.len()).collect(),
        ligand: sample.ligand,
    };
    // Standalone conformers and screening support use different batch sizes.
    for options in [ConformerOptions::standalone(), ConformerOptions::default()] {
        runtime.infer_conformations(
            std::slice::from_ref(&input),
            &ConformerOptions {
                steps: 2,
                ..options
            },
        )?;
    }
    runtime.memory_cleanup()?;
    ready
        .insert(key, true)
        .map_err(|_| anyhow::anyhow!("cannot persist warmup status"))?;
    eprintln!(
        "GPU kernel warmup completed in {:.2}s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn synthetic_complex(side: u32, backbone: usize) -> PreparedComplex {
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

    PreparedComplex {
        version: 1,
        name: "warmup".into(),
        ligand: Ligand {
            graph: graph(13, 4),
            sdf_template: String::new(),
        }
        .into(),
        protein: Protein {
            backbone_positions: protein.positions[..backbone].to_vec(),
            backbone_atom_types: [3, 4].repeat(backbone / 2),
            backbone_residue_types: vec![0; backbone],
            graph: protein,
        }
        .into(),
        pocket_center: None,
    }
}
