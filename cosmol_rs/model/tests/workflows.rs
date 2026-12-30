//! Exercises public APIs without depending on the CLI crate.
use anyhow::{Result, ensure};
use cosmol_dock_model::{
    COSMol, ConformerOptions, DockingBatch, DockingOptions, ModelConfig,
    screening::{self, ScreeningConfig, ScreeningOptions},
};
use cosmol_dock_utils::{
    DockingTask, PocketMode, chemistry, mean, output, prepare_tasks,
    screening::{ScoreAggregation, ScreeningRecord, prepare_records},
};
use std::fs;

#[test]
#[ignore = "requires model checkpoints and CUDA; COSMOL_TEST_GPU defaults to 6"]
fn library_docking_screening_and_conformations() -> Result<()> {
    let assets = std::path::PathBuf::from(std::env::var_os("COSMOL_ASSETS").ok_or_else(|| {
        anyhow::anyhow!("set COSMOL_ASSETS to the checkpoint and fixture directory")
    })?);
    let out = std::env::temp_dir().join(format!("cosmol-workflows-{}", std::process::id()));
    fs::create_dir_all(&out)?;
    let gpu: usize = std::env::var("COSMOL_TEST_GPU")
        .unwrap_or("6".into())
        .parse()?;
    cosmol_dock_model::allow_compilation();
    let models = ModelConfig::docking(
        assets.join("ckpt/Joint_all_v6.2.ckpt"),
        assets.join("ckpt/Pose_ranker_v6.ckpt"),
    );
    let model = COSMol::load(&models, gpu)?;
    let tasks = [DockingTask {
        complex_name: Some("6fe5".into()),
        protein_path: "input/6fe5_protein.pdb".into(),
        ligand_description: "input/6fe5_ligand.sdf".into(),
        pocket_description: None,
    }];
    let inputs = prepare_tasks(&assets, &tasks, PocketMode::LigandCenter)?;
    let options = DockingOptions {
        num_conformations: 2,
        steps: 2,
        ..Default::default()
    };
    let (results, _) = model.dock(
        &DockingBatch::collate(inputs.clone())?.into_device(gpu),
        &options,
    )?;
    ensure!(results.len() == 1 && results[0].poses.len() == 2);
    ensure!(
        results[0]
            .poses
            .windows(2)
            .all(|pair| pair[0].score >= pair[1].score)
    );
    output::write_docking_results(&out.join("dock"), &inputs, &results)?;
    ensure!(out.join("dock/6fe5/scores.csv").is_file());

    // Reuse the very same model for a screening batch and optional free ensemble.
    let records: Vec<_> = ["CCO", "C1CC", "N[C@@H](C)C(=O)O"]
        .into_iter()
        .enumerate()
        .map(|(i, smiles)| ScreeningRecord {
            smiles: smiles.into(),
            mol_id: format!("mol-{i}"),
            source_index: i,
            label: None,
            original_id: format!("source-{i}"),
            extra: vec![],
        })
        .collect();
    let prepared = prepare_records(&records, true);
    let center = inputs[0].pocket_center.unwrap();
    let batch_options = ScreeningOptions {
        options: DockingOptions {
            num_conformations: 5,
            steps: 2,
            ..Default::default()
        },
        unbound: Some(ConformerOptions {
            num_conformations: 2,
            steps: 2,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (rows, _) = screening::infer_batch(
        &model,
        &prepared,
        &inputs[0].protein,
        center,
        &batch_options,
        &out.join("batch"),
    )?;
    ensure!(rows.len() == 3 && rows[1].ranker_score.is_none());
    for index in [0, 2] {
        ensure!(rows[index].matches_with_aggregation(
            &records[index],
            5,
            ScoreAggregation::TopkMean
        ));
        ensure!(cosmol_dock_utils::conformer_archive::complete(
            &out.join("batch").join(&rows[index].conformer_file)
        ));
    }
    cosmol_dock_utils::screening::write_results(&out.join("batch/scores.csv"), &rows)?;
    drop(model);

    // Dataset API owns workers and reports; the second call resumes without work.
    let data = out.join("data");
    let target = data.join("fixture");
    fs::create_dir_all(target.join("protein"))?;
    fs::copy(
        assets.join("input/6fe5_protein.pdb"),
        target.join("protein/fixture_protein.pdb"),
    )?;
    let p = mean(&inputs[0].ligand.nodes().graph.positions);
    fs::write(
        target.join("protein/fixture_ligand.mol2"),
        format!(
            "@<TRIPOS>MOLECULE\npocket\n@<TRIPOS>ATOM\n1 C1 {} {} {} C.3\n@<TRIPOS>BOND\n",
            p[0], p[1], p[2]
        ),
    )?;
    fs::write(
        target.join("active_decoys.smi"),
        "CCO BDB1\nc1ccccc1 ZINC2\n",
    )?;
    let mut config = ScreeningConfig::new(models, data, out.join("screen"));
    config.gpus = vec![gpu];
    config.options = options;
    let first = screening::run(config.clone())?;
    ensure!(first.scored == 2 && first.inferred == 2 && first.failed == 0);
    ensure!(first.report.is_file());
    let resumed = screening::run(config.clone())?;
    ensure!(resumed.inferred == 0 && resumed.targets[0]["reused"] == 2);
    config.options.steps += 1;
    let changed = screening::run(config).unwrap_err();
    ensure!(format!("{changed:#}").contains("run settings, scoring protocol or inputs changed"));

    // Joint-only loader and the data crate's atom-preserving export.
    let model = COSMol::load(
        &ModelConfig::conformations(assets.join("ckpt/Joint_all_v6.2.ckpt")),
        gpu,
    )?;
    ensure!(model.scoring_protocol_for(&Default::default()).is_null());
    let input = chemistry::unbound_description(&assets, "[H]C([H])([H])O[H]", true)?;
    ensure!(input.ligand.nodes().graph.elements == [1, 6, 1, 1, 8, 1]);
    let (mut poses, _) = model.generate_conformers(
        std::slice::from_ref(&input),
        &ConformerOptions::standalone(),
    )?;
    ensure!(poses[0].len() == 40);
    output::write_conformers(&out.join("conformer"), &input, &mut poses[0])?;
    ensure!(out.join("conformer/39.sdf").is_file());
    let read = chemistry::unbound_description(&out.join("conformer"), "39.sdf", true)?;
    ensure!(read.ligand.nodes().graph.elements == input.ligand.nodes().graph.elements);
    println!("Library workflow validation: {}", out.display());
    Ok(())
}
