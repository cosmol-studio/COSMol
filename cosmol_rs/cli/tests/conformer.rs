use anyhow::{Context, Result, ensure};
use cosmol_dock_model::{
    COSMol, DockingBatch, DockingOptions, ModelConfig, conformation::ConformerOptions,
};
use cosmol_dock_utils::{UnboundLigand, chemistry};
use cosmolkit::Molecule;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .to_path_buf()
}
fn command() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_cosmol_rs"));
    command.current_dir(root()).arg("conformer");
    command
}
fn read_sdf(path: &Path) -> Result<Molecule> {
    Ok(Molecule::read_sdf_with_params(
        path.to_str().unwrap(),
        &cosmolkit::SdfReadParams {
            remove_hs: false,
            ..Default::default()
        },
    )?)
}
fn successful(output: Output) -> Result<()> {
    ensure!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

#[test]
fn help_does_not_require_config_or_cuda() -> Result<()> {
    let output = command().arg("--help").output()?;
    ensure!(output.status.success());
    let help = String::from_utf8(output.stdout)?;
    ensure!(help.contains("--num_conformations 40") && help.contains("--flow_temperature 1.0"));
    ensure!(help.contains("--no-add-hydrogens"));
    ensure!(help.contains("Hydrogens are added by default."));
    Ok(())
}

#[test]
#[ignore = "requires CUDA; select the card with COSMOL_TEST_GPU (default 6)"]
fn real_generation_uses_joint_only_and_preserves_explicit_h_output() -> Result<()> {
    let gpu: usize = std::env::var("COSMOL_TEST_GPU")
        .unwrap_or("6".into())
        .parse()?;
    let assets = PathBuf::from(
        std::env::var_os("COSMOL_ASSETS")
            .context("set COSMOL_ASSETS to the checkpoint directory")?,
    );
    let joint = assets.join("ckpt/Joint_all_v6.2.ckpt");
    let score = assets.join("ckpt/Pose_ranker_v6.ckpt");
    // Enable compilation for the direct COSMol comparisons below.
    cosmol_dock_model::allow_compilation();
    let only_joint = COSMol::load(&ModelConfig::conformations(&joint), gpu)?;
    ensure!(
        only_joint
            .scoring_protocol_for(&Default::default())
            .is_null()
    );
    let sample = chemistry::prepare(
        "6fe5".into(),
        &assets.join("input/6fe5_protein.pdb"),
        &assets.join("input/6fe5_ligand.sdf"),
    )?;
    let batch = DockingBatch::collate(vec![sample])?.into_device(gpu);
    ensure!(
        only_joint
            .dock(&batch, &DockingOptions::default())
            .unwrap_err()
            .to_string()
            .contains("requires a PoseRanker")
    );
    let inputs = ["CCO", "N[C@@H](C)C(=O)O"]
        .iter()
        .map(|smiles| chemistry::unbound_description(Path::new("."), smiles, false))
        .collect::<Result<Vec<UnboundLigand>>>()?;
    let options = ConformerOptions {
        num_conformations: 2,
        temperature: 1.0,
        ..Default::default()
    };
    let initial = inputs
        .iter()
        .flat_map(|input| {
            (0..2).map(move |pose| {
                (0..input.ligand.nodes().graph.elements.len())
                    .map(|atom| {
                        let x = (atom * 3 + pose) as f32;
                        [x.sin(), (x + 1.0).cos(), (x * 0.7).sin()]
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect::<Vec<_>>();
    let (expected, _) =
        only_joint.generate_conformers_with_initial(&inputs, &options, Some(&initial))?;
    let screening = COSMol::load(&ModelConfig::docking(&joint, &score), gpu)?;
    let (actual, _) =
        screening.generate_conformers_with_initial(&inputs, &options, Some(&initial))?;
    ensure!(
        expected == actual,
        "standalone and screening conformer engines differ with fixed initial coordinates"
    );
    drop((only_joint, screening));

    let out = std::env::temp_dir().join(format!("cosmol-conformer-test-{}", std::process::id()));
    fs::create_dir_all(out.join("config"))?;
    fs::create_dir_all(out.join("weights/ckpt"))?;
    fs::copy(&joint, out.join("weights/ckpt/Joint_all_v6.2.ckpt"))?;
    // This config points to a directory containing Joint files, with no ranker.
    let config = out.join("config/conformer.toml");
    let joint_config = out.join("config/joint.toml");
    fs::write(
        &joint_config,
        "[paths]\ncheckpoint='ckpt/Joint_all_v6.2.ckpt'\n[model]\ninput_dim=128\n[model.backbone]\nnum_layers=8\nconf_num_layers=8\nradius_cutoff=8.0\nnormalization='postDyt'\n[model.output.conf]\nname='Conformation_generation'\n[dataset.conf]\nradius_cutoff=8.0\n",
    )?;

    fs::write(
        &config,
        format!(
            "source_root = {:?}\nprecision = \"fp16\"\n[docking_joint]\nconfig = {:?}\n[score]\nconfig = \"missing-ranker.toml\"\n",
            out.join("weights").to_str().unwrap(),
            joint_config.to_str().unwrap()
        ),
    )?;
    let single = out.join("single");
    let gpu = gpu.to_string();
    let invoke = |directory: &Path| {
        let mut cmd = command();
        cmd.env(
            "CUBECL_ENVIRONMENT",
            format!("joint-only-{}", std::process::id()),
        );
        cmd.args([
            "-c",
            config.to_str().unwrap(),
            "--gpu",
            &gpu,
            "--out_dir",
            directory.to_str().unwrap(),
        ]);
        cmd
    };
    let default = invoke(&out.join("on-demand"))
        .args(["--ligand_description", "N[C@@H](C)C(=O)O"])
        .output()?;
    ensure!(!String::from_utf8_lossy(&default.stderr).contains("Preparing GPU kernels"));
    successful(default)?;
    let cache = Path::new(env!("CARGO_BIN_EXE_cosmol_rs"))
        .parent()
        .unwrap()
        .join("cache")
        .join(env!("CARGO_PKG_VERSION"))
        .join(format!("joint-only-{}.db", std::process::id()));
    ensure!(
        cache.is_file(),
        "missing release cache at {}",
        cache.display()
    );
    let first = invoke(&single)
        .arg("--warmup")
        .args(["--ligand_description", "N[C@@H](C)C(=O)O"])
        .output()?;
    let first_log = String::from_utf8_lossy(&first.stderr);
    ensure!(
        first_log.contains("GPU kernel warmup completed"),
        "{first_log}"
    );
    successful(first)?;
    let manifest: serde_json::Value = serde_json::from_slice(&fs::read(single.join("run.json"))?)?;
    ensure!(manifest["precision"] == "fp16");
    ensure!(
        manifest["options"]["num_conformations"] == 40 && manifest["options"]["temperature"] == 1.0
    );
    ensure!(
        manifest["options"]["steps"] == 50 && manifest["weights"].as_array().unwrap().len() == 1
    );
    ensure!(manifest.get("scores").is_none() && !single.join("scores.csv").exists());
    for index in 0..40 {
        let molecule = read_sdf(&single.join(format!("{index}.sdf")))?;
        ensure!(
            molecule.num_atoms() == 13 && molecule.atomic_numbers().contains(&1),
            "explicit hydrogen atoms missing"
        );
        ensure!(
            molecule
                .coordinates_3d(0)?
                .iter()
                .flatten()
                .all(|x| x.is_finite())
        );
    }
    // Repeating the same input reuses its populated cache.
    let cached = out.join("cached");
    let cached_output = invoke(&cached)
        .arg("--warmup")
        .args(["--ligand_description", "N[C@@H](C)C(=O)O"])
        .output()?;
    ensure!(
        !String::from_utf8_lossy(&cached_output.stderr).contains("COMPILATION_STARTED"),
        "repeated input compiled new kernels"
    );
    ensure!(
        !String::from_utf8_lossy(&cached_output.stderr).contains("Preparing GPU kernels"),
        "warmup ran twice for the same configuration"
    );
    successful(cached_output)?;
    for i in 0..40 {
        ensure!(
            fs::read(single.join(format!("{i}.sdf")))?
                == fs::read(out.join("on-demand").join(format!("{i}.sdf")))?,
            "warmup changed coordinates"
        );
        ensure!(
            fs::read(single.join(format!("{i}.sdf")))?
                == fs::read(cached.join(format!("{i}.sdf")))?,
            "cached run changed coordinates"
        );
    }
    for (name, smiles) in [("full-h", "[H]C([H])([H])O[H]"), ("partial-h", "[H]CO")] {
        let source = Molecule::from_smiles_with_params(
            smiles,
            &cosmolkit::SmilesParseParams {
                remove_hs: false,
                ..Default::default()
            },
        )?;
        let source = source.with_only_3d_conformer(
            (0..source.num_atoms())
                .map(|i| [i as f64, (i as f64).sin(), (i as f64).cos()])
                .collect(),
        )?;
        let input_file = out.join(format!("{name}.sdf"));
        fs::write(&input_file, source.to_sdf_3d()?)?;
        let directory = out.join(name);
        successful(
            invoke(&directory)
                .args([
                    "--ligand_description",
                    input_file.to_str().unwrap(),
                    "--no-add-hydrogens",
                    "--num_conformations",
                    "2",
                ])
                .output()?,
        )?;
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.join("run.json"))?)?;
        ensure!(manifest["no_add_hydrogens"] == true);
        for index in 0..2 {
            let output = read_sdf(&directory.join(format!("{index}.sdf")))?;
            ensure!(output.atomic_numbers() == source.atomic_numbers());
            ensure!(output.num_bonds() == source.num_bonds());
            for (a, b) in output.bonds().iter().zip(source.bonds()) {
                ensure!(a.begin() == b.begin() && a.end() == b.end() && a.order() == b.order());
            }
            ensure!(
                output
                    .coordinates_3d(0)?
                    .iter()
                    .flatten()
                    .all(|v| v.is_finite())
            );
        }
    }
    let csv = out.join("ligands.csv");
    let mol2 = out.join("ethanol.mol2");
    fs::write(
        &mol2,
        "@<TRIPOS>MOLECULE\nethanol\n9 8 0 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n1 C1 0 0 0 C.3 1 LIG 0\n2 C2 1.5 0 0 C.3 1 LIG 0\n3 O1 2.8 0.4 0 O.3 1 LIG 0\n4 H1 -0.5 0.9 0 H 1 LIG 0\n5 H2 -0.5 -0.9 0 H 1 LIG 0\n6 H3 0 0 1 H 1 LIG 0\n7 H4 1.5 0 -1 H 1 LIG 0\n8 H5 1.5 -1 0 H 1 LIG 0\n9 H6 3.5 0.5 0 H 1 LIG 0\n@<TRIPOS>BOND\n1 1 2 1\n2 2 3 1\n3 1 4 1\n4 1 5 1\n5 1 6 1\n6 2 7 1\n7 2 8 1\n8 3 9 1\n",
    )?;
    fs::write(
        &csv,
        format!(
            "ligand_name,ligand_description\nsdf,{}\nmol2,{}\nsmiles,c1ccccc1\nbad,C1CC\n",
            single.join("0.sdf").display(),
            mol2.display()
        ),
    )?;
    let batch = out.join("batch");
    let output = invoke(&batch)
        .args([
            "--ligand_csv",
            csv.to_str().unwrap(),
            "--num_conformations",
            "2",
        ])
        .output()?;
    ensure!(
        !output.status.success(),
        "invalid CSV ligand should produce nonzero exit"
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &fs::read(batch.join("run.json"))
            .context(String::from_utf8_lossy(&output.stderr).into_owned())?,
    )?;
    ensure!(
        manifest["ligands"].as_array().unwrap().len() == 3
            && manifest["failures"].as_array().unwrap().len() == 1
    );
    for name in ["sdf", "mol2", "smiles"] {
        for i in 0..2 {
            read_sdf(&batch.join(name).join(format!("{i}.sdf")))?;
        }
    }
    println!("Conformer CLI GPU validation: {}", out.display());
    Ok(())
}
