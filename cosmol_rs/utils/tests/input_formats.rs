use anyhow::Result;
use cosmol_dock_utils::{
    chemistry::{self, LigandDescription},
    prior::HarmonicPrior,
};
use rand::{SeedableRng, rngs::StdRng};
use std::path::Path;
const MOL2: &str = "@<TRIPOS>MOLECULE\nethanol\n3 2 1 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n1 C1 1.0 2.0 3.0 C.3 1 LIG 0.0\n2 C2 2.5 2.0 3.0 C.3 1 LIG 0.0\n3 O1 3.7 2.4 3.0 O.3 1 LIG 0.0\n@<TRIPOS>BOND\n1 1 2 1\n2 2 3 1\n@<TRIPOS>SUBSTRUCTURE\n1 LIG 1\n";
#[test]
fn description_dispatch_mol2_and_smiles_pose_export() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("cosmol-input-formats-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("ethanol file.MOL2"), MOL2)?;
    let input = LigandDescription::resolve(&dir, "ethanol file.MOL2")?;
    assert!(input.has_reference_coordinates());
    let file = input.read()?;
    assert_eq!(file.graph.elements, vec![6, 6, 8]);
    assert_eq!(file.graph.bonds.len(), 4);
    assert_eq!(file.graph.positions[0], [1.0, 2.0, 3.0]);
    let center = chemistry::pocket_center(&dir.join("ethanol file.MOL2"))?;
    assert!((center[0] - 2.4).abs() < 1e-5 && (center[1] - 2.1333333).abs() < 1e-5);
    assert!(LigandDescription::resolve(&dir, "missing.mol2").is_err());
    assert!(!LigandDescription::is_file_description("CC.CN"));
    assert!(LigandDescription::is_file_description("upper.SDF"));
    assert!(LigandDescription::is_file_description(".mol2"));
    std::fs::write(dir.join(".mol2"), MOL2)?;
    assert_eq!(
        LigandDescription::resolve(&dir, ".mol2")?
            .read()?
            .graph
            .elements,
        file.graph.elements
    );
    for smiles in [
        "CCO",
        r"C/C=C\C",
        "c1ccccc1",
        "CC.CN",
        "N[C@@H](C)C(=O)O",
        "N[C@H](C)C(=O)O",
    ] {
        let input = LigandDescription::resolve(Path::new("/not/a/real/input_dir"), smiles)?;
        assert_eq!(input, LigandDescription::Smiles(smiles.into()));
        assert!(!input.has_reference_coordinates());
        let ligand = input.read()?;
        assert!(!ligand.sdf_template.is_empty());
        assert!(ligand.graph.positions.iter().all(|p| *p == [0.0; 3]));
        let plain = chemistry::ligand_smiles(smiles)?;
        assert_eq!(ligand.graph.elements, plain.graph.elements);
        assert_eq!(ligand.graph.centers, plain.graph.centers);
        let points =
            HarmonicPrior::new(&ligand.graph).sample(&ligand.graph, &mut StdRng::seed_from_u64(42));
        let path = dir.join("pose.sdf");
        chemistry::write_pose(&ligand, &points, &path)?;
        let read = chemistry::ligand(&path)?;
        assert_eq!(read.graph.elements, ligand.graph.elements);
        assert_eq!(read.graph.bonds.len(), ligand.graph.bonds.len());
        if smiles.starts_with("N[C") {
            assert_eq!(
                cosmolkit::Molecule::read_sdf(path.to_str().unwrap())?.to_smiles()?,
                cosmolkit::Molecule::from_smiles(smiles)?.to_smiles()?
            );
        }
    }
    assert!(LigandDescription::resolve(&dir, "").is_err());
    assert!(LigandDescription::resolve(&dir, "C1CC")?.read().is_err());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn sdf_features_follow_default_hydrogen_removal_before_stereo() -> Result<()> {
    let smiles = "N[C@@H](C)C(=O)O";
    let heavy = chemistry::ligand_smiles(smiles)?;
    let full = chemistry::unbound_smiles(smiles, &heavy)?;
    let coords = full
        .ligand
        .prior()
        .sample(&full.ligand.nodes().graph, &mut StdRng::seed_from_u64(17));
    let mol = cosmolkit::Molecule::from_smiles(smiles)?
        .with_hydrogens()?
        .with_only_3d_conformer(coords.iter().map(|p| p.map(f64::from)).collect())?;
    let path = std::env::temp_dir().join(format!("cosmol-default-hs-{}.sdf", std::process::id()));
    std::fs::write(&path, mol.to_sdf_3d()?)?;
    let default = cosmolkit::Molecule::read_sdf(path.to_str().unwrap())?;
    let explicit = cosmolkit::Molecule::read_sdf_with_params(
        path.to_str().unwrap(),
        &cosmolkit::SdfReadParams {
            remove_hs: false,
            ..Default::default()
        },
    )?;
    assert!(
        explicit.num_atoms() > default.num_atoms(),
        "fixture must exercise SDF hydrogen removal"
    );
    assert!(default.atomic_numbers().iter().all(|&z| z != 1));
    let actual = chemistry::ligand(&path)?;
    assert_eq!(
        actual.graph.elements,
        default
            .atomic_numbers()
            .iter()
            .map(|&z| z as i32)
            .collect::<Vec<_>>()
    );
    let expected: Vec<_> = default
        .tetrahedral_stereo(false)?
        .into_iter()
        .filter_map(|c| {
            let neighbors: Vec<_> = c
                .ligands?
                .iter()
                .filter_map(|n| match n {
                    cosmolkit::LigandRef::Atom(i) => Some(i.index() as i32),
                    _ => None,
                })
                .collect();
            Some((
                c.center.index() as u32,
                [neighbors[0], neighbors[1], neighbors[2]],
            ))
        })
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(actual.graph.centers, expected);
    for (p, q) in actual
        .graph
        .positions
        .iter()
        .zip(default.coordinates_3d(0)?)
    {
        assert_eq!(*p, q.map(|x| x as f32));
    }
    std::fs::remove_file(path)?;
    Ok(())
}
