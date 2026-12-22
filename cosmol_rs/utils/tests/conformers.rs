use anyhow::Result;
use cosmol_dock_utils::{Point, chemistry};
use cosmolkit::Molecule;
use rand::{SeedableRng, rngs::StdRng};
use std::path::Path;

#[test]
fn standalone_input_matches_screening_explicit_h_graph_and_exports_all_atoms() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("cosmol-conformers-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    for smiles in ["CCO", "N[C@@H](C)C(=O)O", "c1ccccc1", "CC.CN", "[Na+]"] {
        let heavy = chemistry::ligand_smiles(smiles)?;
        let screening = chemistry::unbound_smiles(smiles, &heavy)?;
        let input = chemistry::unbound_description(Path::new("."), smiles, false)?;
        assert_eq!(
            input.ligand.nodes().graph.elements,
            screening.ligand.nodes().graph.elements
        );
        assert_eq!(
            input.ligand.nodes().graph.centers,
            screening.ligand.nodes().graph.centers
        );
        assert_eq!(
            input.ligand.nodes().graph.chirality,
            screening.ligand.nodes().graph.chirality
        );
        assert_eq!(input.heavy_indices, screening.heavy_indices);
        assert_eq!(input.heavy_indices.len(), heavy.graph.elements.len());
        assert!(!input.ligand.nodes().sdf_template.is_empty());
        if smiles == "CCO" {
            assert_eq!(input.ligand.nodes().graph.elements.len(), 9);
        }
        let positions = input
            .ligand
            .prior()
            .sample(&input.ligand.nodes().graph, &mut StdRng::seed_from_u64(42));
        let path = directory.join("all-h.sdf");
        chemistry::write_pose(input.ligand.nodes(), &positions, &path)?;
        let read = Molecule::read_sdf_with_params(
            path.to_str().unwrap(),
            &cosmolkit::SdfReadParams {
                remove_hs: false,
                ..Default::default()
            },
        )?;
        assert_eq!(
            read.atomic_numbers()
                .iter()
                .map(|&z| z as i32)
                .collect::<Vec<_>>(),
            input.ligand.nodes().graph.elements
        );
        assert_eq!(read.num_bonds() * 2, input.ligand.bonds().rows.src.len());
        // A single ion at the origin has no stored 3D conformer in the reader.
        if positions.len() > 1 {
            for (written, expected) in read
                .coordinates_3d(0)?
                .iter()
                .flatten()
                .zip(positions.iter().flatten())
            {
                assert!(
                    (written - f64::from(*expected)).abs() <= 0.000051,
                    "SDF changed coordinate/atom ordering"
                );
            }
        } else {
            assert_eq!(positions, vec![[0.0; 3]]);
        }
        if smiles.starts_with("N[C") {
            // Prior coordinates can have either handedness; compare the export
            // with native SDF serialization of these SAME coordinates, rather
            // than treating a random prior as a finished, stereocorrect pose.
            let native_path = directory.join("native.sdf");
            let native = Molecule::from_smiles(smiles)?
                .with_hydrogens()?
                .with_only_3d_conformer(positions.iter().map(|p| p.map(f64::from)).collect())?;
            std::fs::write(&native_path, native.to_sdf_3d()?)?;
            assert_eq!(
                read.without_hydrogens()?.to_smiles()?,
                Molecule::read_sdf(native_path.to_str().unwrap())?.to_smiles()?
            );
        }
        let file = chemistry::unbound_description(&directory, "all-h.sdf", false)?;
        assert_eq!(
            file.ligand.nodes().graph.elements,
            input.ligand.nodes().graph.elements
        );
    }
    let mol2 = "@<TRIPOS>MOLECULE\nethanol\n9 8 0 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n1 C1 0 0 0 C.3 1 LIG 0\n2 C2 1.5 0 0 C.3 1 LIG 0\n3 O1 2.8 0.4 0 O.3 1 LIG 0\n4 H1 -0.5 0.9 0 H 1 LIG 0\n5 H2 -0.5 -0.9 0 H 1 LIG 0\n6 H3 0 0 1 H 1 LIG 0\n7 H4 1.5 0 -1 H 1 LIG 0\n8 H5 1.5 -1 0 H 1 LIG 0\n9 H6 3.5 0.5 0 H 1 LIG 0\n@<TRIPOS>BOND\n1 1 2 1\n2 2 3 1\n3 1 4 1\n4 1 5 1\n5 1 6 1\n6 2 7 1\n7 2 8 1\n8 3 9 1\n";
    std::fs::write(directory.join("ethanol.MOL2"), mol2)?;
    assert_eq!(
        chemistry::unbound_description(&directory, "ethanol.MOL2", false)?
            .ligand
            .nodes()
            .graph
            .elements
            .len(),
        9
    );
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[test]
fn no_add_hydrogens_preserves_interleaved_and_incomplete_input_atoms() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("cosmol-keep-h-{}", std::process::id()));
    std::fs::create_dir_all(&directory)?;
    // Full, incomplete, and isotopic/chiral explicit-H inputs. H starts at index 0.
    for smiles in ["[H]C([H])([H])O[H]", "[H]CO", "[2H][C@@](F)(Cl)Br"] {
        let source = Molecule::from_smiles_with_params(
            smiles,
            &cosmolkit::SmilesParseParams {
                remove_hs: false,
                ..Default::default()
            },
        )?;
        let coordinates: Vec<_> = (0..source.num_atoms())
            .map(|i| [i as f64, (i as f64).sin(), (i as f64).cos()])
            .collect();
        let source = source.with_only_3d_conformer(coordinates.clone())?;
        std::fs::write(directory.join("input.sdf"), source.to_sdf_3d()?)?;
        for description in [smiles, "input.sdf"] {
            let input = chemistry::unbound_description(&directory, description, true)?;
            assert_eq!(
                input.ligand.nodes().graph.elements,
                source
                    .atomic_numbers()
                    .iter()
                    .map(|&z| z as i32)
                    .collect::<Vec<_>>()
            );
            assert_eq!(input.ligand.bonds().rows.src.len(), source.num_bonds() * 2);
            for bond in source.bonds() {
                assert!(
                    input
                        .ligand
                        .bonds()
                        .edges()
                        .any(|b| b.src as usize == bond.begin().index()
                            && b.dst as usize == bond.end().index())
                );
            }
            let output_path = directory.join("output.sdf");
            chemistry::write_pose(
                input.ligand.nodes(),
                &coordinates
                    .iter()
                    .map(|p| p.map(|v| v as f32))
                    .collect::<Vec<_>>(),
                &output_path,
            )?;
            let output = Molecule::read_sdf_with_params(
                output_path.to_str().unwrap(),
                &cosmolkit::SdfReadParams {
                    remove_hs: false,
                    ..Default::default()
                },
            )?;
            assert_eq!(output.atomic_numbers(), source.atomic_numbers());
            assert_eq!(output.num_bonds(), source.num_bonds());
        }
        if smiles == "[H]CO" {
            assert_eq!(source.num_atoms(), 3);
            assert_eq!(
                chemistry::unbound_description(&directory, "input.sdf", false)?
                    .ligand
                    .nodes()
                    .graph
                    .elements
                    .len(),
                6
            );
        }
    }
    // MOL2 must also bypass the reader's default hydrogen removal.
    std::fs::write(
        directory.join("input.mol2"),
        "@<TRIPOS>MOLECULE\nmethane\n5 4 0 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n1 H1 1 0 0 H 1 LIG 0\n2 C1 0 0 0 C.3 1 LIG 0\n3 H2 0 1 0 H 1 LIG 0\n4 H3 0 0 1 H 1 LIG 0\n5 H4 -1 -1 -1 H 1 LIG 0\n@<TRIPOS>BOND\n1 2 1 1\n2 2 3 1\n3 2 4 1\n4 2 5 1\n",
    )?;
    let input = chemistry::unbound_description(&directory, "input.mol2", true)?;
    assert_eq!(input.ligand.nodes().graph.elements, [1, 6, 1, 1, 1]);
    assert_eq!(input.heavy_indices, [1]);
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

fn volume(p: &[Point]) -> f32 {
    let a = nalgebra::Vector3::from(p[1]) - nalgebra::Vector3::from(p[0]);
    let b = nalgebra::Vector3::from(p[2]) - nalgebra::Vector3::from(p[0]);
    let c = nalgebra::Vector3::from(p[3]) - nalgebra::Vector3::from(p[0]);
    a.dot(&b.cross(&c))
}

#[test]
fn alignment_removes_rigid_motion_without_reflecting_chirality() -> Result<()> {
    let reference = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [0.0, 0.0, 3.0],
    ];
    let moved = reference
        .iter()
        .map(|p| [-p[1] + 5.0, p[0] - 2.0, p[2] + 7.0])
        .collect();
    let reflected = reference.iter().map(|p| [-p[0], p[1], p[2]]).collect();
    let mut poses = vec![reference.clone(), moved, reflected];
    chemistry::align_conformers(&mut poses)?;
    assert_eq!(poses[0], reference);
    for (p, q) in poses[1].iter().flatten().zip(reference.iter().flatten()) {
        assert!((p - q).abs() < 1e-5);
    }
    assert!((volume(&poses[1]) - volume(&reference)).abs() < 1e-5);
    assert!((volume(&poses[2]) + volume(&reference)).abs() < 1e-5);
    let mut atom = vec![vec![[0.0; 3]], vec![[1.0, 2.0, 3.0]]];
    chemistry::align_conformers(&mut atom)?;
    assert_eq!(atom[0], atom[1]);
    assert!(chemistry::align_conformers(&mut [vec![[f32::NAN; 3]]]).is_err());
    Ok(())
}
