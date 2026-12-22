use anyhow::Result;
use cosmol_dock_utils::{
    DockResult, DockingTask, PocketMode, Pose, PreparedBatch, input, output, prepare_tasks,
};
use std::{fs, sync::Arc};

#[test]
fn prepare_wire_and_export_without_model_dependency() -> Result<()> {
    let root = std::env::temp_dir().join(format!("cosmol-data-workflow-{}", std::process::id()));
    fs::create_dir_all(&root)?;
    fs::write(
        root.join("protein.pdb"),
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N  \nATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00 20.00           C  \nATOM      3  C   ALA A   1       2.000   1.400   0.000  1.00 20.00           C  \nATOM      4  O   ALA A   1       1.500   2.400   0.000  1.00 20.00           O  \nATOM      5  CB  ALA A   1       1.900  -0.700   1.200  1.00 20.00           C  \nEND\n",
    )?;
    fs::write(
        root.join("tasks.csv"),
        "complex_name,protein_path,ligand_description\none,protein.pdb,CCO\ntwo,protein.pdb,CCO\n",
    )?;
    let tasks = input::read_tasks(&root.join("tasks.csv"))?;
    let inputs = prepare_tasks(&root, &tasks, PocketMode::Blind)?;
    assert!(Arc::ptr_eq(&inputs[0].protein, &inputs[1].protein));
    assert!(Arc::ptr_eq(&inputs[0].ligand, &inputs[1].ligand));
    assert!(inputs.iter().all(|i| i.pocket_center.is_none()));
    assert!(prepare_tasks(&root, &tasks, PocketMode::LigandCenter).is_err());
    assert!(prepare_tasks(&root, &tasks, PocketMode::Reference).is_err());
    fs::write(
        root.join("pockets.csv"),
        "complex_name,protein_path,ligand_description,pocket_description\n\
         xyz,protein.pdb,CCO,\"[-1.5, 0, 2e1]\"\n\
         file,protein.pdb,CCO,protein.pdb\n",
    )?;
    let mut pockets = input::read_tasks(&root.join("pockets.csv"))?;
    let prepared = prepare_tasks(&root, &pockets, PocketMode::Reference)?;
    assert_eq!(prepared[0].pocket_center, Some([-1.5, 0., 20.]));
    assert!(prepared[1].pocket_center.is_some());
    for invalid in [
        "[1,2]",
        "[1,2,3,4]",
        "[1,true,3]",
        "[1,NaN,3]",
        "[1,2,1e40]",
    ] {
        pockets[0].pocket_description = Some(invalid.into());
        assert!(prepare_tasks(&root, &pockets, PocketMode::Reference).is_err());
    }
    PreparedBatch::new(&inputs).write(&root.join("batch.csm"))?;
    let restored = input::read_prepared(&root.join("batch.csm"))?;
    assert!(restored[0].ligand.has_prior());
    assert!(Arc::ptr_eq(&restored[0].ligand, &restored[1].ligand));
    fs::write(root.join("old.csm"), b"COSMOL\x01")?;
    assert!(
        input::read_prepared(&root.join("old.csm"))
            .unwrap_err()
            .to_string()
            .contains("regenerate")
    );
    assert!(Arc::ptr_eq(&restored[0].protein, &restored[1].protein));
    let results: Vec<_> = restored
        .iter()
        .map(|input| DockResult {
            name: input.name.clone(),
            poses: vec![Pose {
                conformation_index: 0,
                score: 0.5,
                coordinates: vec![[0., 0., 0.], [1.5, 0., 0.], [2.7, 0.4, 0.]],
            }],
        })
        .collect();
    output::write_docking_results(&root.join("results"), &restored, &results)?;
    assert!(root.join("results/one/rank01_0.500.sdf").is_file());
    assert!(
        fs::read_to_string(root.join("results/two/scores.csv"))?
            .contains("1,0.50000000,rank01_0.500.sdf")
    );
    let duplicate = [tasks[0].clone(), tasks[0].clone()];
    assert!(prepare_tasks(&root, &duplicate, PocketMode::Blind).is_err());
    let bad = DockingTask {
        complex_name: Some("../escape".into()),
        ..tasks[0].clone()
    };
    assert!(prepare_tasks(&root, &[bad], PocketMode::Blind).is_err());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn screening_cpu_preparation_keeps_failed_records_and_original_indices() {
    use cosmol_dock_utils::screening::{ScreeningRecord, prepare_records};
    let records: Vec<_> = ["CCO", "C1CC", "N[C@@H](C)C(=O)O"]
        .into_iter()
        .enumerate()
        .map(|(i, smiles)| ScreeningRecord {
            smiles: smiles.into(),
            mol_id: format!("mol-{i}"),
            original_id: format!("source-{i}"),
            source_index: i + 10,
            label: None,
            extra: vec![],
        })
        .collect();
    let inputs = prepare_records(&records, true);
    assert_eq!(inputs.len(), 3);
    assert!(inputs[0].ligand.is_some() && inputs[0].unbound.is_some());
    assert!(inputs[1].ligand.is_none() && inputs[1].error.is_some());
    assert_eq!(inputs[2].record.source_index, 12);
    assert_eq!(inputs[2].record.original_id, "source-2");
}
