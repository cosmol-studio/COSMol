use cosmol_dock_utils::{
    graph::{Graph, SpatialIndex, docking},
    prior::HarmonicPrior,
    *,
};
use rand::{SeedableRng, rngs::StdRng};
use std::sync::Arc;

#[test]
fn prior_and_scoring_preserve_their_distinct_hydrogen_index_rules() {
    let p = [[0.0; 3], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let centers = [(0, [1, 2, -1])];
    assert_eq!(prior::chirality_loss(&p, &centers, true, 0.02), 0.0);
    assert!((prior::scoring_chirality_loss(&p, &centers) - (0.05 + 1.0 / 3.0)).abs() < 1e-6);
}

fn atom_graph(pos: Vec<Point>) -> AtomGraph {
    AtomGraph {
        elements: vec![6; pos.len()],
        chirality: vec![0; pos.len()],
        positions: pos,
        bonds: vec![],
        centers: vec![],
    }
}
#[test]
fn spatial_queries_match_exhaustive_search() {
    let positions: Vec<_> = (0..511)
        .map(|i| {
            [
                (i % 17) as f32 - 8.1,
                ((i / 17) % 7) as f32 * 2.3 - 9.0,
                (i / 119) as f32 * 3.1,
            ]
        })
        .collect();
    let index = SpatialIndex::new(&positions, 8.0);
    for p in [[0.0, 0.0, 0.0], [-10.0, 5.0, 2.0], [15.0, 20.0, -8.0]] {
        for radius in [0.5, 6.0, 8.0, 15.0] {
            for cap in [3, 999] {
                let expected: Vec<_> = positions
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &q)| {
                        (dot(sub(p, q), sub(p, q)) < radius * radius).then_some(i)
                    })
                    .take(cap)
                    .collect();
                assert_eq!(index.query(p, radius, cap), expected);
            }
        }
    }
}
#[test]
fn graph_batch_has_no_cross_complex_edges_and_keeps_bonds() {
    let mut ligand = atom_graph(vec![[0.0; 3], [1.0, 0.0, 0.0]]);
    ligand.bonds = vec![
        Bond {
            src: 0,
            dst: 1,
            kind: 1,
        },
        Bond {
            src: 1,
            dst: 0,
            kind: 1,
        },
    ];
    ligand.centers = vec![(0, [1, -1, -1])];
    ligand.chirality[0] = 1;
    let protein = atom_graph(vec![[2.0, 0.0, 0.0], [20.0, 0.0, 0.0]]);
    let index = SpatialIndex::new(&protein.positions, 8.0);
    let g = docking(&ligand, &protein, &index, &ligand.positions, 8.0);
    assert_eq!(g.elements.len(), 3);
    assert_eq!(g.src.len(), 6); // chemical edges replace overlapping radius edges
    for i in 0..g.src.len() {
        assert_eq!(
            g.edge_chiral[i],
            if g.src[i] == 1 && g.dst[i] == 0 { 1 } else { 0 }
        );
    }
    for i in 0..g.src.len() {
        if g.src[i] < 2 && g.dst[i] < 2 {
            assert_eq!(g.kinds[i], 1);
        }
    }
    let batch = Graph::batch(&[g.clone(), g]);
    assert_eq!(batch.ligand_indices, vec![0, 1, 3, 4]);
    assert_eq!(batch.ligand_ptr, vec![0, 2, 4]);
    assert_eq!(batch.indptr.last(), Some(&(batch.src.len() as i32)));
    for (&s, &d) in batch.src.iter().zip(&batch.dst) {
        assert_eq!(batch.batch[s as usize], batch.batch[d as usize]);
    }
}
#[test]
fn harmonic_samples_are_finite_and_centered() {
    let mut graph = atom_graph(vec![[0.0; 3]; 4]);
    for i in 0..3 {
        graph.bonds.push(Bond {
            src: i,
            dst: i + 1,
            kind: 1,
        });
        graph.bonds.push(Bond {
            src: i + 1,
            dst: i,
            kind: 1,
        });
    }
    let prior = HarmonicPrior::new(&graph);
    let mut rng = StdRng::seed_from_u64(12);
    for _ in 0..20 {
        let p = prior.sample(&graph, &mut rng);
        assert!(p.iter().flatten().all(|v| v.is_finite()));
        assert!(mean(&p).iter().all(|v| v.abs() < 1e-5));
    }
}
#[test]
fn wire_format_preserves_shared_receptor() {
    let protein = Protein {
        graph: atom_graph(vec![[0.0; 3]]),
        backbone_positions: vec![[0.0; 3]],
        backbone_atom_types: vec![4],
        backbone_residue_types: vec![0],
    };
    let ligand = Ligand {
        graph: atom_graph(vec![[0.0; 3]]),
        sdf_template: String::new(),
    };
    let a = PreparedDocking {
        seed: None,
        name: "a".into(),
        ligand: Arc::new(PreparedLigand::new(ligand).unwrap()),
        protein: Arc::new(PreparedProtein::new(protein).unwrap()),
        pocket_center: None,
    };
    let mut b = a.clone();
    b.name = "b".into();
    let wire = PreparedBatch::new(&[a, b]);
    assert_eq!(wire.proteins.len(), 1);
    assert_eq!(wire.ligands.len(), 1);
    let json = serde_json::to_vec(&wire).unwrap();
    let wire: PreparedBatch = serde_json::from_slice(&json).unwrap();
    let restored = wire.into_complexes().unwrap();
    assert!(Arc::ptr_eq(&restored[0].protein, &restored[1].protein));
}
