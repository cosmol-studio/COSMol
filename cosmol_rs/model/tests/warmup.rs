//! The verifier must not inherit the builder's process-wide compilation flag.
use anyhow::{Result, ensure};
use cosmol_dock_model::{COSMol, ConformerOptions, DockingBatch, DockingOptions, ModelConfig};
use cosmol_dock_utils::chemistry;
use std::{env, fs, path::Path, process::Command};

#[test]
#[ignore = "requires CUDA and COSMOL_ASSETS/ckpt"]
fn cold_cache_replay() -> Result<()> {
    let gpu = env::var("COSMOL_GPU").unwrap_or("6".into()).parse()?;
    let root = std::path::PathBuf::from(env::var("COSMOL_ASSETS")?);
    let config = ModelConfig::docking(
        root.join("ckpt/Joint_all_v6.2.ckpt"),
        root.join("ckpt/Pose_ranker_v6.ckpt"),
    );
    config.validate()?;
    let Some(dir) = env::var_os("COSMOL_REPLAY_DIR") else {
        let dir = env::temp_dir().join(format!("cosmol-warmup-{}", std::process::id()));
        fs::create_dir(&dir)?;
        for stage in ["build", "replay"] {
            let status = Command::new(env::current_exe()?)
                .args(["--ignored", "--exact", "cold_cache_replay", "--nocapture"])
                .env("COSMOL_REPLAY_DIR", &dir)
                .env("COSMOL_REPLAY_STAGE", stage)
                .env("CUDA_CACHE_DISABLE", "1")
                .env(
                    "CUDA_DISABLE_PTX_JIT",
                    if stage == "build" { "0" } else { "1" },
                )
                .status()?;
            ensure!(
                status.success(),
                "{stage} failed: {status}, cache in {}",
                dir.display()
            );
        }
        fs::remove_dir_all(dir)?;
        return Ok(());
    };
    let dir = Path::new(&dir);
    let bundle = dir.join("kernels.db");
    cosmol_dock_model::initialize();
    if env::var("COSMOL_REPLAY_STAGE")? == "build" {
        cosmol_dock_model::allow_compilation();
        cubecl::environment::set_root(dir.join("empty"));
        COSMol::load(&config, gpu)?.warmup()?;
        cubecl::environment::bundle().save(&bundle, cubecl::bundle::BundleFormat::Sqlite)?;
        return Ok(());
    }
    cubecl::environment::load(&bundle);
    let model = COSMol::load(&config, gpu)?;
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/data");
    let pdb = data.join("6fe5_protein.pdb");
    let sdf = data.join("6fe5_ligand.sdf");
    let mut inputs = vec![chemistry::prepare("6fe5".into(), &pdb, &sdf)?];
    if let Some(extra) = env::var_os("COSMOL_TEST_PROTEIN") {
        inputs.push(chemistry::prepare("extra".into(), Path::new(&extra), &sdf)?);
    }
    inputs.push(chemistry::prepare_description("small".into(), &pdb, "CCO")?);
    for mut input in inputs {
        for center in [None, Some([18., 46., 43.])] {
            input.pocket_center = center;
            let batch = DockingBatch::collate(vec![input.clone()])?.into_device(gpu);
            let first = if center.is_some() { 1 } else { 40 };
            for count in first..=40 {
                eprintln!("replay {} center={center:?} poses={count}", input.name);
                let options = DockingOptions {
                    num_conformations: count,
                    steps: if center.is_some() { 2 } else { 50 },
                    ..Default::default()
                };
                let (out, _) = model.dock(&batch, &options)?;
                ensure!(
                    out[0].poses.len() == count
                        && out[0].poses.iter().all(|p| p.score.is_finite()
                            && p.coordinates.iter().flatten().all(|v| v.is_finite())),
                    "invalid output"
                );
            }
        }
    }
    // Sweep every possible last chunk of the pocket scorer. Keep a small
    // binding site and vary the number of CB indices, independently of warmup.
    let mut input = chemistry::prepare_description("tail".into(), &pdb, "C")?;
    let mut receptor = chemistry::protein(&pdb)?;
    receptor.backbone_positions.clear();
    receptor.backbone_atom_types.clear();
    receptor.backbone_residue_types.clear();
    let options = DockingOptions {
        num_conformations: 1,
        steps: 1,
        ..Default::default()
    };
    for count in 1..=cosmol_dock_model::docking::DEFAULT_POCKET_CHUNK_SIZE {
        let x = (count as f32) * 3.5;
        receptor
            .backbone_positions
            .extend([[x, 0., 0.], [x, 1., 0.]]);
        receptor.backbone_atom_types.extend([3, 4]);
        receptor.backbone_residue_types.extend([0, 0]);
        input.protein = cosmol_dock_utils::PreparedProtein::new(receptor.clone())?.into();
        let batch = DockingBatch::collate(vec![input.clone()])?.into_device(gpu);
        eprintln!("replay CB count={count}");
        let (out, _) = model.dock(&batch, &options)?;
        ensure!(
            out[0].poses[0].score.is_finite(),
            "invalid score for {count} centers"
        );
    }
    let ligand = chemistry::unbound_description(Path::new("."), "CCO", false)?;
    for count in [1, 7, 20, 40] {
        let (poses, _) = model.generate_conformers(
            std::slice::from_ref(&ligand),
            &ConformerOptions {
                steps: 2,
                num_conformations: count,
                ..ConformerOptions::standalone()
            },
        )?;
        ensure!(poses[0].len() == count, "missing conformers");
    }
    Ok(())
}
