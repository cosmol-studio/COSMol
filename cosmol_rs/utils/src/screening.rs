//! CPU-only virtual-screening dataset inputs; no model or CUDA dependency.
use crate::Point;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum InputFormat {
    Dekois,
    Dudez,
}
impl FromStr for InputFormat {
    type Err = anyhow::Error;
    fn from_str(v: &str) -> Result<Self> {
        match v {
            "dekois" => Ok(Self::Dekois),
            "dudez" => Ok(Self::Dudez),
            _ => anyhow::bail!("input format must be dekois or dudez"),
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ScreeningRecord {
    pub smiles: String,
    pub mol_id: String,
    pub original_id: String,
    pub source_index: usize,
    pub label: Option<u8>,
    pub extra: Vec<String>,
}

/// CPU-prepared ligand or a per-record error; suitable for an application queue.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedScreeningRecord {
    pub record: ScreeningRecord,
    pub ligand: Option<std::sync::Arc<crate::PreparedLigand>>,
    pub unbound: Option<crate::UnboundLigand>,
    pub error: Option<String>,
}

/// Invalid ligands stay in the batch as failed rows; valid inputs continue.
pub fn prepare_records(
    records: &[ScreeningRecord],
    unbound_support: bool,
) -> Vec<PreparedScreeningRecord> {
    records
        .par_iter()
        .map(|record| {
            let result = std::panic::catch_unwind(|| -> Result<_> {
                let ligand = crate::chemistry::ligand_smiles(&record.smiles)?;
                let unbound = if unbound_support {
                    Some(crate::chemistry::unbound_smiles(&record.smiles, &ligand)?)
                } else {
                    None
                };
                Ok((crate::PreparedLigand::new(ligand)?, unbound))
            });
            match result {
                Ok(Ok((ligand, unbound))) => PreparedScreeningRecord {
                    record: record.clone(),
                    ligand: Some(std::sync::Arc::new(ligand)),
                    unbound,
                    error: None,
                },
                Ok(Err(error)) => PreparedScreeningRecord {
                    record: record.clone(),
                    ligand: None,
                    unbound: None,
                    error: Some(format!("{error:#}")),
                },
                Err(_) => PreparedScreeningRecord {
                    record: record.clone(),
                    ligand: None,
                    unbound: None,
                    error: Some("SMILES preprocessing panicked".into()),
                },
            }
        })
        .collect()
}
#[derive(Debug)]
pub struct ScreeningTarget {
    pub name: String,
    pub protein_path: PathBuf,
    pub reference_path: PathBuf,
    pub center: Point,
    pub records: Vec<ScreeningRecord>,
}
pub fn validate_records(records: &[ScreeningRecord]) -> Result<()> {
    ensure!(!records.is_empty(), "no ligand records");
    let mut ids = HashSet::new();
    for r in records {
        ensure!(ids.insert(&r.mol_id), "duplicate ligand ID {}", r.mol_id);
    }
    Ok(())
}
fn number(text: &str) -> Result<f64> {
    let v: f64 = text.parse().context("invalid reference coordinate")?;
    ensure!(v.is_finite(), "nonfinite reference coordinate");
    Ok(v)
}
fn center(points: &[[f64; 3]]) -> Result<Point> {
    ensure!(!points.is_empty(), "no heavy reference atoms");
    let mut s = [0.; 3];
    for p in points {
        for k in 0..3 {
            s[k] += p[k];
        }
    }
    let c = s.map(|v| (v / points.len() as f64) as f32);
    ensure!(
        c.iter().all(|v| v.is_finite()),
        "reference center exceeds FP32 range"
    );
    Ok(c)
}
pub fn mol2_center(text: &str) -> Result<Point> {
    let mut active = false;
    let mut xyz = vec![];
    for line in text.lines().map(str::trim) {
        if line == "@<TRIPOS>ATOM" {
            active = true;
            continue;
        }
        if active && line.starts_with("@<TRIPOS>") {
            break;
        }
        if active {
            let p: Vec<_> = line.split_whitespace().collect();
            if p.len() < 6 {
                continue;
            }
            if p[5].split('.').next().unwrap().eq_ignore_ascii_case("H") {
                continue;
            }
            xyz.push([number(p[2])?, number(p[3])?, number(p[4])?]);
        }
    }
    center(&xyz)
}
pub fn pdb_center(text: &str) -> Result<Point> {
    let mut xyz = vec![];
    for line in text
        .lines()
        .filter(|l| l.starts_with("ATOM  ") || l.starts_with("HETATM"))
    {
        let elem = line.get(76..78).unwrap_or("").trim().to_ascii_uppercase();
        let name = line
            .get(12..16)
            .unwrap_or("")
            .trim()
            .trim_start_matches(|c: char| c.is_ascii_digit())
            .to_ascii_uppercase();
        if matches!(elem.as_str(), "H" | "D")
            || (elem.is_empty() && (name.starts_with('H') || name.starts_with('D')))
        {
            continue;
        }
        let x = line.get(30..38).context("short reference PDB atom line")?;
        let y = line.get(38..46).context("short reference PDB atom line")?;
        let z = line.get(46..54).context("short reference PDB atom line")?;
        xyz.push([number(x.trim())?, number(y.trim())?, number(z.trim())?]);
    }
    center(&xyz)
}
fn unique_suffix(dir: &Path, suffix: &str) -> Result<PathBuf> {
    let mut files = vec![];
    for f in fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let p = f?.path();
        if p.is_file()
            && p.file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with(suffix))
        {
            files.push(p);
        }
    }
    ensure!(
        files.len() == 1,
        "expected exactly one *{suffix} in {}, found {}",
        dir.display(),
        files.len()
    );
    Ok(files.remove(0))
}
pub fn read_records(root: &Path, format: InputFormat) -> Result<Vec<ScreeningRecord>> {
    let mut records = vec![];
    match format {
        InputFormat::Dekois => {
            let path = root.join("active_decoys.smi");
            for (line_no, line) in fs::read_to_string(&path)?.lines().enumerate() {
                let p: Vec<_> = line.split_whitespace().collect();
                if p.is_empty() {
                    continue;
                }
                ensure!(
                    p.len() >= 2,
                    "{}:{} needs SMILES and molecule ID",
                    path.display(),
                    line_no + 1
                );
                let label = if p[1].starts_with("BDB") {
                    Some(1)
                } else if p[1].starts_with("ZINC") {
                    Some(0)
                } else {
                    None
                };
                records.push(ScreeningRecord {
                    smiles: p[0].into(),
                    mol_id: p[1].into(),
                    original_id: p[1].into(),
                    source_index: records.len(),
                    label,
                    extra: p[2..].iter().map(|s| s.to_string()).collect(),
                });
            }
        }
        InputFormat::Dudez => {
            let target = root
                .file_name()
                .context("target has no name")?
                .to_string_lossy();
            for (filename, label) in [("ligands.smi", 1), ("decoys.smi", 0)] {
                let path = root.join(filename);
                for (line_no, line) in fs::read_to_string(&path)?.lines().enumerate() {
                    let p: Vec<_> = line.split_whitespace().collect();
                    if p.is_empty() {
                        continue;
                    }
                    records.push(ScreeningRecord {
                        smiles: p[0].into(),
                        mol_id: format!("{target}:{label}:{}", line_no + 1),
                        original_id: p
                            .get(1)
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| (line_no + 1).to_string()),
                        source_index: records.len(),
                        label: Some(label),
                        extra: vec![],
                    });
                }
            }
        }
    }
    Ok(records)
}
pub fn load_target(root: &Path, format: InputFormat) -> Result<ScreeningTarget> {
    let name = root
        .file_name()
        .context("target has no directory name")?
        .to_str()
        .context("non-UTF8 target name")?
        .to_string();
    ensure!(
        name != "." && name != ".." && !name.contains(['/', '\\']),
        "invalid target directory name"
    );
    let (protein_path, reference_path) = match format {
        InputFormat::Dekois => (
            unique_suffix(&root.join("protein"), "_protein.pdb")?,
            unique_suffix(&root.join("protein"), "_ligand.mol2")?,
        ),
        InputFormat::Dudez => (root.join("rec.crg.pdb"), root.join("xtal-lig.pdb")),
    };
    ensure!(protein_path.is_file(), "missing {}", protein_path.display());
    let raw = fs::read_to_string(&reference_path)?;
    let center = match format {
        InputFormat::Dekois => mol2_center(&raw)?,
        InputFormat::Dudez => pdb_center(&raw)?,
    };
    Ok(ScreeningTarget {
        name,
        protein_path,
        reference_path,
        center,
        records: read_records(root, format)?,
    })
}
pub fn discover_targets(
    root: &Path,
    format: InputFormat,
    target: Option<&str>,
) -> Result<Vec<PathBuf>> {
    if let Some(name) = target {
        ensure!(
            !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\']),
            "--target must be a directory name"
        );
        let p = root.join(name);
        ensure!(p.is_dir(), "missing target {}", p.display());
        return Ok(vec![p]);
    }
    let marker = match format {
        InputFormat::Dekois => "active_decoys.smi",
        InputFormat::Dudez => "ligands.smi",
    };
    let mut dirs = vec![];
    for f in fs::read_dir(root)? {
        let p = f?.path();
        if p.is_dir() && p.join(marker).is_file() {
            dirs.push(p);
        }
    }
    dirs.sort();
    dirs.reverse();
    ensure!(
        !dirs.is_empty(),
        "no target directories in {}",
        root.display()
    );
    Ok(dirs)
}

pub const RANKER_TOP_K: usize = 15;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScoreAggregation {
    Max,
    #[default]
    TopkMean,
}
impl FromStr for ScoreAggregation {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "max" => Ok(Self::Max),
            "topk_mean" => Ok(Self::TopkMean),
            _ => anyhow::bail!("score.aggregation must be max or topk_mean (top 15)"),
        }
    }
}
impl ScoreAggregation {
    pub fn aggregate(self, scores: &[f32]) -> Option<f32> {
        match self {
            Self::TopkMean => aggregate_ranker_scores(scores),
            Self::Max if scores.iter().all(|s| s.is_finite()) => {
                scores.iter().copied().reduce(f32::max)
            }
            Self::Max => None,
        }
    }
}

/// Official virtual screening: mean of the best min(15, num_poses) scores.
/// Accumulate in f64 like NumPy; round once to the existing f32 output type.
pub fn aggregate_ranker_scores(scores: &[f32]) -> Option<f32> {
    if scores.is_empty() || scores.iter().any(|s| !s.is_finite()) {
        return None;
    }
    let mut sorted = scores.to_vec();
    sorted.sort_unstable_by(f32::total_cmp);
    let top = &sorted[sorted.len().saturating_sub(RANKER_TOP_K)..];
    Some((top.iter().map(|&s| s as f64).sum::<f64>() / top.len() as f64) as f32)
}

/// Serializable screening output independent of CUDA.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ScoreRow {
    pub mol_id: String,
    pub smiles: String,
    pub ranker_score: Option<f32>,
    pub ranker_scores: Vec<f32>,
    pub status: String,
    pub source_index: usize,
    pub label: Option<u8>,
    pub original_id: String,
    #[serde(default)]
    pub conformer_file: String,
}
impl ScoreRow {
    pub fn failed(r: &ScreeningRecord, error: String) -> Self {
        Self {
            mol_id: r.mol_id.clone(),
            smiles: r.smiles.clone(),
            ranker_score: None,
            ranker_scores: vec![],
            status: format!("failed: {error}"),
            source_index: r.source_index,
            label: r.label,
            original_id: r.original_id.clone(),
            conformer_file: String::new(),
        }
    }
    pub fn matches(&self, r: &ScreeningRecord, n: usize) -> bool {
        self.matches_with_aggregation(r, n, ScoreAggregation::default())
    }
    pub fn matches_with_aggregation(
        &self,
        r: &ScreeningRecord,
        n: usize,
        aggregation: ScoreAggregation,
    ) -> bool {
        n > 0
            && self.mol_id == r.mol_id
            && self.smiles == r.smiles
            && self.source_index == r.source_index
            && self.label == r.label
            && self.original_id == r.original_id
            && self.status == "ok"
            && self.ranker_scores.len() == n
            && self.ranker_scores.iter().all(|v| v.is_finite())
            && self.ranker_score == aggregation.aggregate(&self.ranker_scores)
    }
}

pub fn write_results(path: &Path, rows: &[ScoreRow]) -> Result<()> {
    let mut sorted: Vec<_> = rows.iter().collect();
    sorted.sort_by(|a, b| {
        match (a.ranker_score, b.ranker_score) {
            (Some(a), Some(b)) => b.total_cmp(&a),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            _ => std::cmp::Ordering::Equal,
        }
        .then_with(|| a.source_index.cmp(&b.source_index))
    });
    let tmp = path.with_extension("csv.tmp");
    let mut writer = csv::Writer::from_path(&tmp)?;
    writer.write_record([
        "rank",
        "mol_id",
        "smiles",
        "ranker_score",
        "ranker_scores",
        "status",
        "source_index",
        "label",
        "original_id",
        "conformer_file",
    ])?;
    let mut rank = 0usize;
    for r in sorted {
        let rank = if r.ranker_score.is_some() {
            rank += 1;
            rank.to_string()
        } else {
            String::new()
        };
        let scores = r
            .ranker_scores
            .iter()
            .map(|&v| (v as f64).to_string())
            .collect::<Vec<_>>()
            .join(";");
        writer.write_record([
            rank,
            r.mol_id.clone(),
            r.smiles.clone(),
            r.ranker_score
                .map(|v| (v as f64).to_string())
                .unwrap_or_default(),
            scores,
            r.status.clone(),
            r.source_index.to_string(),
            r.label.map(|v| v.to_string()).unwrap_or_default(),
            r.original_id.clone(),
            r.conformer_file.clone(),
        ])?;
    }
    writer.flush()?;
    drop(writer);
    fs::rename(tmp, path)?;
    Ok(())
}
