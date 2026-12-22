//! Inference results and SDF/CSV export; this module does not depend on the model.
use crate::{Point, PreparedDocking, UnboundLigand, chemistry, input::validate_batch};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{collections::HashSet, fs, path::Path};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Pose {
    pub conformation_index: usize,
    pub coordinates: Vec<Point>,
    pub score: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DockResult {
    pub name: String,
    pub poses: Vec<Pose>,
}

pub fn write_docking_results(
    out: &Path,
    complexes: &[PreparedDocking],
    results: &[DockResult],
) -> Result<()> {
    validate_batch(complexes)?;
    ensure!(
        results.len() == complexes.len(),
        "docking result count mismatch"
    );
    for (result, complex) in results.iter().zip(complexes) {
        ensure!(
            result.name == complex.name,
            "docking result/input name mismatch"
        );
        ensure!(
            result.poses.iter().all(|p| p.score.is_finite()),
            "nonfinite docking score"
        );
    }
    for (result, complex) in results.iter().zip(complexes) {
        let directory = out.join(&result.name);
        fs::create_dir_all(&directory)?;
        let mut written = HashSet::new();
        let mut csv = String::from("rank,score,file\n");
        let width = 2.max(result.poses.len().to_string().len());
        for (i, pose) in result.poses.iter().enumerate() {
            let name = format!("rank{:0width$}_{:.3}.sdf", i + 1, pose.score);
            chemistry::write_pose(
                complex.ligand.nodes(),
                &pose.coordinates,
                &directory.join(&name),
            )?;
            written.insert(name.clone());
            csv.push_str(&format!("{},{:.8},{}\n", i + 1, pose.score, name));
        }
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let ranked = name
                .strip_prefix("rank")
                .and_then(|v| v.split_once('_'))
                .is_some_and(|(rank, _)| {
                    !rank.is_empty() && rank.bytes().all(|c| c.is_ascii_digit())
                });
            if ranked && name.ends_with(".sdf") && !written.contains(&name) {
                fs::remove_file(entry.path())?;
            }
        }
        fs::write(directory.join("scores.csv"), csv)?;
    }
    Ok(())
}

/// Align by atom index to the first pose, then export all input atoms unchanged.
pub fn write_conformers(
    directory: &Path,
    input: &UnboundLigand,
    poses: &mut [Vec<Point>],
) -> Result<()> {
    chemistry::align_conformers(poses)?;
    fs::create_dir_all(directory)?;
    for (i, pose) in poses.iter().enumerate() {
        chemistry::write_pose(
            input.ligand.nodes(),
            pose,
            &directory.join(format!("{i}.sdf")),
        )?;
    }
    Ok(())
}
