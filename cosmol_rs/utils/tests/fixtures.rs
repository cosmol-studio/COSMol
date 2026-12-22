use anyhow::Result;
use cosmol_dock_utils::{PreparedBatch, chemistry};
use std::path::PathBuf;

#[test]
#[ignore = "requires molecular fixtures in COSMOL_ASSETS/input"]
fn real_input_wire_and_sdf_roundtrip() -> Result<()> {
    let root =
        PathBuf::from(std::env::var_os("COSMOL_ASSETS").ok_or_else(|| {
            anyhow::anyhow!("set COSMOL_ASSETS to the molecular fixture directory")
        })?);
    let c = chemistry::prepare(
        "6fe5".into(),
        &root.join("input/6fe5_protein.pdb"),
        &root.join("input/6fe5_ligand.sdf"),
    )?;
    c.validate()?;
    let protein = chemistry::protein(&root.join("input/6fe5_protein.pdb"))?;
    let ligand = chemistry::ligand(&root.join("input/6fe5_ligand.sdf"))?;
    let builder =
        cosmol_dock_utils::docking_graph::DockingGraphBuilder::new(&ligand.graph, &protein.graph);
    let index = cosmol_dock_utils::graph::SpatialIndex::new(&protein.graph.positions, 8.0);
    for radius in [6.0, 8.0] {
        for cap in [5, 9999] {
            let reference = cosmol_dock_utils::graph::docking_with_limit(
                &ligand.graph,
                &protein.graph,
                &index,
                &ligand.graph.positions,
                radius,
                cap,
            );
            let direct = builder.build(&index, &ligand.graph.positions, radius, cap);
            assert_eq!(
                serde_json::to_value(&reference)?,
                serde_json::to_value(&direct)?
            );
        }
    }
    assert_eq!(ligand.graph.elements.len(), 21);
    assert_eq!(protein.graph.elements.len(), 5519);
    assert_eq!(protein.backbone_positions.len(), 1330);
    assert_eq!(ligand.graph.centers.len(), 2);
    // dock.py reads SDF with default H removal before constructing features.
    // Reading with remove_hs=false used to produce (5, [4, 6, -1]) here.
    assert_eq!(
        ligand.graph.centers,
        vec![(5, [4, 9, 6]), (13, [12, 14, 17])]
    );
    let dir = std::env::temp_dir().join(format!("cosmol-dock-roundtrip-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let mut b = c.clone();
    b.name = "second".into();
    let batch = PreparedBatch::new(&[c.clone(), b]);
    batch.write(&dir.join("input.csm"))?;
    batch.write(&dir.join("input.json"))?;
    assert!(
        std::fs::metadata(dir.join("input.csm"))?.len()
            < std::fs::metadata(dir.join("input.json"))?.len() / 2
    );
    for name in ["input.csm", "input.json"] {
        let loaded = PreparedBatch::read(&dir.join(name))?.into_complexes()?;
        assert_eq!(loaded.len(), 2);
        assert!(std::sync::Arc::ptr_eq(
            &loaded[0].protein,
            &loaded[1].protein
        ));
        assert_eq!(
            loaded[0].ligand.nodes().graph.positions,
            ligand.graph.positions
        );
    }
    let moved: Vec<_> = ligand
        .graph
        .positions
        .iter()
        .map(|p| [p[0] + 1.25, p[1] - 2.0, p[2] + 3.5])
        .collect();
    chemistry::write_pose(c.ligand.nodes(), &moved, &dir.join("pose.sdf"))?;
    let read = chemistry::ligand(&dir.join("pose.sdf"))?;
    assert_eq!(read.graph.elements, ligand.graph.elements);
    // A removed explicit H becomes implicit, so an equivalent tetrahedron can
    // use a different ordered triple. Compare isomeric chemistry instead.
    assert_eq!(
        cosmolkit::Molecule::from_sdf(&read.sdf_template)?.to_smiles()?,
        cosmolkit::Molecule::from_sdf(&c.ligand.nodes().sdf_template)?.to_smiles()?
    );
    let mut actual: Vec<_> = read
        .graph
        .bonds
        .iter()
        .map(|b| (b.src, b.dst, b.kind))
        .collect();
    let mut expected: Vec<_> = ligand
        .graph
        .bonds
        .iter()
        .map(|b| (b.src, b.dst, b.kind))
        .collect();
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);
    for (a, b) in read
        .graph
        .positions
        .iter()
        .flatten()
        .zip(moved.iter().flatten())
    {
        assert!((a - b).abs() < 0.00011);
    }
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
