use anyhow::Result;
use cosmol_dock_utils::{DockingTask, PocketMode, prepare_tasks};
use std::{path::Path, sync::Arc};

#[test]
fn warmup_is_an_inference_option() -> Result<()> {
    let cli = env!("CARGO_BIN_EXE_cosmol_rs");
    for command in ["dock", "screen", "conformer"] {
        let result = std::process::Command::new(cli)
            .args([command, "--warmup", "--help"])
            .output()?;
        assert!(result.status.success());
        assert!(String::from_utf8(result.stdout)?.contains("--warmup"));
    }
    let result = std::process::Command::new(cli)
        .args(["prepare", "--warmup"])
        .output()?;
    assert!(!result.status.success());
    assert!(String::from_utf8(result.stderr)?.contains("unknown argument --warmup"));
    Ok(())
}

#[test]
fn chirality_options_are_opt_in_for_docking_and_screening() -> Result<()> {
    assert!(!cosmol_dock_model::DockingOptions::default().correct_prior_chirality);
    assert!(!cosmol_dock_model::DockingOptions::default().chirality_penalty);
    for command in ["dock", "screen"] {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_cosmol_rs"))
            .args([
                command,
                "--correct-prior-chirality",
                "--chirality-penalty",
                "--help",
            ])
            .output()?;
        assert!(result.status.success());
        let help = String::from_utf8(result.stdout)?;
        assert!(help.contains("--correct-prior-chirality"));
        assert!(help.contains("--chirality-penalty"));
    }
    Ok(())
}

#[test]
fn stage_shared_resources_before_batching() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/data");
    let tasks = ["first", "second"].map(|name| DockingTask {
        complex_name: Some(name.into()),
        protein_path: "6fe5_protein.pdb".into(),
        ligand_description: "6fe5_ligand.sdf".into(),
        pocket_description: None,
    });
    for mode in [PocketMode::Blind, PocketMode::LigandCenter] {
        let jobs = prepare_tasks(&root, &tasks, mode)?;
        assert!(Arc::ptr_eq(&jobs[0].protein, &jobs[1].protein));
        assert!(Arc::ptr_eq(&jobs[0].ligand, &jobs[1].ligand));
        assert!(jobs[0].ligand.has_prior());
        assert_eq!(
            jobs[0].pocket_center.is_none(),
            matches!(mode, PocketMode::Blind)
        );
        assert_eq!(
            jobs[0].protein.backbone_edges().is_some(),
            matches!(mode, PocketMode::Blind)
        );
    }
    Ok(())
}
