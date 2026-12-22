use cosmol_dock_utils::{chemistry, screening::*};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "cosmol-screen-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn top15_mean_handles_short_and_full_pose_sets() {
    assert_eq!(ScoreAggregation::default(), ScoreAggregation::TopkMean);
    assert_eq!(aggregate_ranker_scores(&[]), None);
    assert_eq!(aggregate_ranker_scores(&[f32::NAN]), None);
    assert_eq!(aggregate_ranker_scores(&[f32::INFINITY]), None);
    assert_eq!(aggregate_ranker_scores(&[0.25]), Some(0.25));
    assert_eq!(aggregate_ranker_scores(&[0.75, 0.25]), Some(0.5));
    let scores: Vec<_> = (0..40).map(|i| i as f32).collect();
    assert_eq!(aggregate_ranker_scores(&scores[..15]), Some(7.0));
    assert_eq!(aggregate_ranker_scores(&scores[..16]), Some(8.0));
    assert_eq!(aggregate_ranker_scores(&scores), Some(32.0));
    let mut shuffled = scores;
    shuffled.reverse();
    assert_eq!(aggregate_ranker_scores(&shuffled), Some(32.0));
    assert_eq!(ScoreAggregation::Max.aggregate(&shuffled), Some(39.0));
    assert_eq!(ScoreAggregation::TopkMean.aggregate(&shuffled), Some(32.0));
    assert_eq!(
        "max".parse::<ScoreAggregation>().unwrap(),
        ScoreAggregation::Max
    );
    assert_eq!(
        "topk_mean".parse::<ScoreAggregation>().unwrap(),
        ScoreAggregation::TopkMean
    );
    assert!("unknown".parse::<ScoreAggregation>().is_err());
}
#[test]
fn smiles_without_3d_preserve_chemistry_and_stereo() {
    let l = chemistry::ligand_smiles("c1ccccc1").unwrap();
    assert_eq!(l.graph.elements, vec![6; 6]);
    assert_eq!(l.graph.bonds.len(), 12);
    assert!(l.graph.bonds.iter().all(|b| b.kind == 12));
    assert_eq!(l.graph.positions, vec![[0.; 3]; 6]);
    assert!(l.sdf_template.is_empty());
    let a = chemistry::ligand_smiles("N[C@@H](C)C(=O)O").unwrap();
    let b = chemistry::ligand_smiles("N[C@H](C)C(=O)O").unwrap();
    assert_eq!(a.graph.elements, b.graph.elements);
    assert_eq!(a.graph.centers.len(), 1);
    assert_ne!(a.graph.centers, b.graph.centers);
    assert_eq!(a.graph.chirality.iter().sum::<i32>(), 1);
    let salt = chemistry::ligand_smiles("[Na+].[Cl-]").unwrap();
    assert_eq!(salt.graph.elements, vec![11, 17]);
    assert!(salt.graph.bonds.is_empty());
    assert!(chemistry::ligand_smiles("C1CC").is_err());
    assert!(chemistry::ligand_smiles("[H][H]").is_err());
}
#[test]
fn reference_centers_exclude_hydrogens() {
    let mol2 = "@<TRIPOS>MOLECULE\nx\n@<TRIPOS>ATOM\n1 C1 1 2 3 C.ar\n2 H1 999 999 999 H\n3 O1 3 4 5 O.2\n@<TRIPOS>BOND\n";
    assert_eq!(mol2_center(mol2).unwrap(), [2., 3., 4.]);
    assert!(mol2_center("@<TRIPOS>ATOM\n1 H1 0 0 0 H").is_err());
    assert!(mol2_center("@<TRIPOS>ATOM\n1 C1 NaN 0 0 C").is_err());
    let atom = |name: &str, elem: &str, x: f64| {
        format!(
            "HETATM    1 {name:>4} LIG A   1    {x:8.3}{:8.3}{:8.3}  1.00  0.00          {elem:>2}\n",
            2., 4.
        )
    };
    let pdb = atom("C1", "C", 1.)
        + &atom("O1", "O", 3.)
        + &atom("H1", "H", 999.)
        + &atom("D1", "D", 999.)
        + &atom("1H1", "", 999.);
    assert_eq!(pdb_center(&pdb).unwrap(), [2., 2., 4.]);
    assert!(pdb_center("ATOM  ").is_err());
}
#[test]
fn dataset_records_keep_labels_ids_and_physical_lines() {
    let t = Temp::new();
    fs::write(
        t.0.join("active_decoys.smi"),
        "CCO BDB10 extra\n\nc1ccccc1 ZINC20\nCC custom\n",
    )
    .unwrap();
    let r = read_records(&t.0, InputFormat::Dekois).unwrap();
    assert_eq!(
        r.iter().map(|r| r.label).collect::<Vec<_>>(),
        [Some(1), Some(0), None]
    );
    assert_eq!(r[1].source_index, 1);
    assert_eq!(r[0].extra, ["extra"]);
    validate_records(&r).unwrap();
    assert!(validate_records(&[r[0].clone(), r[0].clone()]).is_err());
    fs::write(t.0.join("ligands.smi"), "CCO CHEMBL1\n\nCC\n").unwrap();
    fs::write(t.0.join("decoys.smi"), "CN CHEMBL1\n").unwrap();
    let r = read_records(&t.0, InputFormat::Dudez).unwrap();
    assert_eq!(r.len(), 3);
    assert!(r[1].mol_id.ends_with(":1:3"));
    assert_eq!(r[1].original_id, "3");
    assert_eq!(r[2].original_id, "CHEMBL1");
    assert!(r[2].mol_id.ends_with(":0:1"));
    assert_eq!(r[2].source_index, 2);
    validate_records(&r).unwrap();
    fs::write(t.0.join("active_decoys.smi"), "CCO\n").unwrap();
    assert!(read_records(&t.0, InputFormat::Dekois).is_err());
    assert!(discover_targets(&t.0, InputFormat::Dudez, Some("../escape")).is_err());
}

#[test]
fn explicit_hydrogen_conformer_inputs_keep_heavy_mapping() -> anyhow::Result<()> {
    for smiles in [
        "CCO",
        "N[C@@H](C)C(=O)O",
        "[H]O[H]",
        "CC.CN",
        "[Na+]",
        "c1ccccc1",
    ] {
        let heavy = cosmol_dock_utils::chemistry::ligand_smiles(smiles)?;
        let free = cosmol_dock_utils::chemistry::unbound_smiles(smiles, &heavy)?;
        assert_eq!(free.heavy_indices.len(), heavy.graph.elements.len());
        assert!(free.ligand.nodes().graph.elements.len() >= heavy.graph.elements.len());
        for (i, &j) in free.heavy_indices.iter().enumerate() {
            assert_eq!(
                free.ligand.nodes().graph.elements[j],
                heavy.graph.elements[i]
            );
        }
    }
    let heavy = cosmol_dock_utils::chemistry::ligand_smiles("CCO")?;
    let free = cosmol_dock_utils::chemistry::unbound_smiles("CCO", &heavy)?;
    assert_eq!(free.ligand.nodes().graph.elements.len(), 9);
    Ok(())
}

use anyhow::Result;
#[test]
fn csv_contract_and_resume_validation() -> Result<()> {
    let record = ScreeningRecord {
        smiles: "CCO".into(),
        mol_id: "BDB1".into(),
        original_id: "external,quoted".into(),
        source_index: 0,
        label: Some(1),
        extra: vec![],
    };
    let a = ScoreRow {
        mol_id: record.mol_id.clone(),
        smiles: record.smiles.clone(),
        ranker_score: Some(0.5),
        ranker_scores: vec![0.75, 0.25],
        status: "ok".into(),
        source_index: 0,
        label: Some(1),
        original_id: record.original_id.clone(),
        conformer_file: "conformations/00000000.npz".into(),
    };
    assert!(a.matches_with_aggregation(&record, 2, ScoreAggregation::TopkMean));
    assert!(!a.matches_with_aggregation(&record, 3, ScoreAggregation::TopkMean));
    assert!(a.matches(&record, 2));
    let mut wrong = a.clone();
    wrong.ranker_score = Some(0.75); // Old max aggregate is no longer valid.
    assert!(!wrong.matches_with_aggregation(&record, 2, ScoreAggregation::TopkMean));
    assert!(!wrong.matches(&record, 2));
    assert!(wrong.matches_with_aggregation(&record, 2, ScoreAggregation::Max));
    let mut b = a.clone();
    b.mol_id = "ZINC2".into();
    b.source_index = 1;
    b.label = Some(0);
    b.ranker_score = Some(0.625);
    b.ranker_scores = vec![0.625, 0.625];
    let c = ScoreRow::failed(&record, "invalid, input".into());
    let dir = std::env::temp_dir().join(format!("cosmol-screen-csv-{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let path = dir.join("scores.csv");
    write_results(&path, &[a, b, c])?;
    let mut reader = csv::Reader::from_path(&path)?;
    assert_eq!(
        reader.headers()?.iter().collect::<Vec<_>>(),
        [
            "rank",
            "mol_id",
            "smiles",
            "ranker_score",
            "ranker_scores",
            "status",
            "source_index",
            "label",
            "original_id",
            "conformer_file"
        ]
    );
    let rows = reader
        .records()
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(&rows[0][1], "ZINC2");
    // Mean ranks B first; max would incorrectly rank A first.
    assert_eq!(&rows[0][4], "0.625;0.625");
    assert_eq!(&rows[1][8], "external,quoted");
    assert_eq!(&rows[1][9], "conformations/00000000.npz");
    assert_eq!(&rows[2][9], "");
    assert_eq!(&rows[2][0], "");
    assert_eq!(&rows[2][3], "");
    assert_eq!(&rows[2][5], "failed: invalid, input");
    drop(reader);
    fs::remove_dir_all(dir)?;
    Ok(())
}
