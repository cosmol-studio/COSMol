use anyhow::Result;
use cosmol_dock_model::{COSMol, DockingBatch, DockingOptions, ModelConfig};
use cosmol_dock_utils::{
    chemistry,
    prepared::{PreparedDocking, PreparedLigand, PreparedProtein},
};
use std::{path::Path, sync::Arc};

#[test]
#[ignore = "requires CUDA, COSMOL_ASSETS and COSMOL_TEST_GPU"]
fn cached_and_deferred_docking_match() -> Result<()> {
    let root = Path::new(&std::env::var("COSMOL_ASSETS")?).join("input");
    let ckpt = std::path::PathBuf::from(std::env::var("COSMOL_ASSETS")?).join("ckpt");
    let gpu = std::env::var("COSMOL_TEST_GPU")?.parse()?;
    cosmol_dock_model::allow_compilation();
    let config = ModelConfig::docking(
        ckpt.join("Joint_all_v6.2.ckpt"),
        ckpt.join("Pose_ranker_v6.ckpt"),
    );
    let model = COSMol::load(&config, gpu)?;
    let c = chemistry::prepare(
        "sample".into(),
        &root.join("6fe5_protein.pdb"),
        &root.join("6fe5_ligand.sdf"),
    )?;
    let center = cosmol_dock_utils::mean(&c.ligand.nodes().graph.positions);
    let ligand = Arc::new(PreparedLigand::new(
        chemistry::LigandDescription::resolve(&root, "N[C@@H](C)C(=O)O")?.read()?,
    )?);
    let other = PreparedDocking {
        seed: None,
        name: "other".into(),
        pocket_center: Some(center),
        ligand,
        ..c.clone()
    };
    let mut opts = DockingOptions {
        num_conformations: 2,
        steps: 2,
        pose_batch_size: 3,
        ..Default::default()
    };
    for blind in [true, false] {
        let first = PreparedDocking {
            pocket_center: if blind { None } else { Some(center) },
            ..c.clone()
        };
        let mut second = other.clone();
        if !blind {
            second.protein = Arc::new(PreparedProtein::without_backbone_edges(
                chemistry::protein(&root.join("6fe5_protein.pdb"))?,
            )?);
        }
        let batch = [first, second];
        let (expected, _) = model.dock(
            &DockingBatch::collate(batch.to_vec())?.into_device(gpu),
            &opts,
        )?;
        let mut jobs = vec![];
        for (i, item) in batch.iter().enumerate() {
            let p = &item.protein;
            let l = if i == 0 {
                item.ligand.clone()
            } else {
                Arc::new(PreparedLigand::deferred(
                    chemistry::LigandDescription::resolve(&root, "N[C@@H](C)C(=O)O")?.read()?,
                )?)
            };
            jobs.push(PreparedDocking {
                seed: None,
                name: item.name.clone(),
                protein: Arc::new(PreparedProtein::from_bytes(&p.to_bytes()?)?),
                ligand: Arc::new(PreparedLigand::from_bytes(&l.to_bytes()?)?),
                pocket_center: item.pocket_center,
            });
        }
        if blind {
            jobs[1].protein = jobs[0].protein.clone();
        }
        assert!(jobs[0].ligand.has_prior());
        assert!(!jobs[1].ligand.has_prior());
        let (actual, _) = model.dock(
            &DockingBatch::collate(jobs.clone())?.into_device(gpu),
            &opts,
        )?;
        assert!(jobs[1].ligand.has_prior());
        assert_eq!(serde_json::to_vec(&expected)?, serde_json::to_vec(&actual)?);
        opts.seed += 1;
    }
    #[cfg(feature = "validation")]
    {
        let a = PreparedDocking {
            seed: Some(42),
            ..c.clone()
        };
        let b = PreparedDocking {
            seed: Some(43),
            ..other
        };
        let record = |samples| -> Result<_> {
            let batch = DockingBatch::collate(samples)?.into_device(gpu);
            Ok(model.dock_record_initial(&batch, &opts)?.2)
        };
        let single = record(vec![a.clone()])?;
        let ab = record(vec![a.clone(), b.clone()])?;
        let ba = record(vec![b, a.clone()])?;
        for i in 0..opts.num_conformations {
            assert_eq!(single[i], ab[2 * i]);
            assert_eq!(ab[2 * i], ba[2 * i + 1]);
            assert_eq!(ab[2 * i + 1], ba[2 * i]);
        }
        assert_ne!(
            single,
            record(vec![PreparedDocking {
                seed: Some(43),
                ..a
            }])?
        );
    }
    Ok(())
}
