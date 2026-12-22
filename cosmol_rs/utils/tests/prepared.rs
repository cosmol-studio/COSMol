use anyhow::Result;
use cosmol_dock_utils::{
    AtomGraph, chemistry, graph,
    prepared::{PreparedDocking, PreparedLigand, PreparedProtein, UnsupportedVersion},
    prior::HarmonicPrior,
};
use rand::{SeedableRng, rngs::StdRng};
use std::{path::Path, sync::Arc};

fn bonds(g: &AtomGraph) -> Vec<(u32, u32, i32)> {
    let mut items = g
        .bonds
        .iter()
        .map(|b| (b.src, b.dst, b.kind))
        .collect::<Vec<_>>();
    items.sort_unstable();
    items
}

#[test]
fn cpu_stages_match_original_inputs() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/data");
    let original = chemistry::protein(&root.join("6fe5_protein.pdb"))?;
    let backbone = postcard::to_stdvec(&graph::backbone(&original, 8.0))?;
    for include_edges in [true, false] {
        let protein = if include_edges {
            PreparedProtein::new(original.clone())?
        } else {
            PreparedProtein::without_backbone_edges(original.clone())?
        };
        let bytes = protein.to_bytes()?;
        eprintln!(
            "backbone CSR={include_edges}, protein bytes={}",
            bytes.len()
        );
        let protein = Arc::new(PreparedProtein::from_bytes(&bytes)?);
        assert_eq!(protein.backbone_edges().is_some(), include_edges);
        assert_eq!(postcard::to_stdvec(&protein.backbone_graph())?, backbone);
        for input in ["6fe5_ligand.sdf", "N[C@@H](C)C(=O)O", "[Na+]"] {
            let ligand = chemistry::LigandDescription::resolve(&root, input)?.read()?;
            let prior = HarmonicPrior::new(&ligand.graph);
            let eager = PreparedLigand::new(ligand.clone())?.to_bytes()?;
            let deferred = PreparedLigand::deferred(ligand.clone())?.to_bytes()?;
            assert!(deferred.len() < eager.len());
            for (data, cached) in [(&deferred, false), (&eager, true)] {
                let l = PreparedLigand::from_bytes(data)?;
                assert_eq!(l.has_prior(), cached);
                let mut a = StdRng::seed_from_u64(42);
                let mut b = a.clone();
                assert_eq!(
                    prior.sample(&ligand.graph, &mut a),
                    l.prior().sample(&ligand.graph, &mut b)
                );
                assert!(l.has_prior());
                assert!(std::ptr::eq(l.prior(), l.prior()));
                assert_eq!(l.to_bytes()?, eager);
                let job = PreparedDocking {
                    seed: None,
                    name: "fixture".into(),
                    protein: protein.clone(),
                    ligand: Arc::new(l),
                    pocket_center: None,
                };
                job.validate()?;
                for (csr, raw) in [
                    (job.protein.bonds(), &original.graph),
                    (job.ligand.bonds(), &ligand.graph),
                ] {
                    let mut edges = csr
                        .edges()
                        .map(|b| (b.src, b.dst, b.kind))
                        .collect::<Vec<_>>();
                    edges.sort_unstable();
                    assert_eq!(edges, bonds(raw));
                }
                assert_eq!(
                    job.protein.nodes().graph.positions,
                    original.graph.positions
                );
                assert_eq!(job.ligand.nodes().sdf_template, ligand.sdf_template);
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_stale_mistyped_or_damaged_payloads() -> Result<()> {
    let mut data = PreparedLigand::new(chemistry::ligand_smiles("CCO")?)?.to_bytes()?;
    assert!(PreparedProtein::from_bytes(&data).is_err());
    assert!(PreparedLigand::from_bytes(&data[..data.len() - 1]).is_err());
    data.push(0);
    assert!(PreparedLigand::from_bytes(&data).is_err());
    data[4] = 0;
    assert!(
        PreparedLigand::from_bytes(&data)
            .err()
            .unwrap()
            .is::<UnsupportedVersion>()
    );
    Ok(())
}

#[test]
fn compact_features_and_prepared_ligands_share_the_wire_format() -> Result<()> {
    use cosmol_dock_utils::LigandFeatures;
    let original =
        chemistry::LigandDescription::resolve(Path::new("."), "N[C@@H](C)C(=O)O")?.read()?;
    let n = original.graph.elements.len();
    for cached in [false, true] {
        let (features, direct) = if cached {
            (
                LigandFeatures::new(original.clone())?,
                PreparedLigand::new(original.clone())?,
            )
        } else {
            (
                LigandFeatures::deferred(original.clone())?,
                PreparedLigand::deferred(original.clone())?,
            )
        };
        let bytes = features.to_bytes()?;
        assert_eq!(bytes, direct.to_bytes()?);
        let received = LigandFeatures::from_bytes(&bytes)?;
        assert_eq!(received.has_prior(), cached);
        let ready = received.prepare()?;
        assert_eq!(ready.has_prior(), cached);
        assert_eq!(ready.to_bytes()?, bytes);
        assert_eq!(ready.bond_matrix().len(), n * n);
        assert_eq!(ready.center_neighbors().len(), 3 * n);
        for bond in &original.graph.bonds {
            assert_eq!(
                ready.bond_matrix()[bond.dst as usize * n + bond.src as usize],
                bond.kind
            );
        }
        assert!(!original.graph.centers.is_empty());
        for &(i, neighbors) in &original.graph.centers {
            let start = 3 * i as usize;
            assert_eq!(ready.center_neighbors()[start..start + 3], neighbors);
        }
        let restored = PreparedLigand::from_bytes(&bytes)?;
        assert_eq!(restored.bond_matrix(), ready.bond_matrix());
        assert_eq!(restored.center_neighbors(), ready.center_neighbors());
    }
    Ok(())
}
