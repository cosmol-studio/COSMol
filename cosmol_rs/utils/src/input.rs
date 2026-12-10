//! Prepare docking jobs on CPU; shared structures are loaded only once per batch.
use crate::{PreparedBatch, PreparedComplex, chemistry, mean, paths::existing};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::Path,
    sync::Arc,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct DockingTask {
    pub complex_name: Option<String>,
    pub protein_path: String,
    pub ligand_description: String,
    pub pocket_description: Option<String>,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum PocketMode {
    #[default]
    Blind,
    Reference,
    LigandCenter,
}

pub fn read_tasks(path: &Path) -> Result<Vec<DockingTask>> {
    csv::Reader::from_path(path)?
        .deserialize()
        .collect::<std::result::Result<_, _>>()
        .map_err(Into::into)
}

pub fn validate_batch(complexes: &[PreparedComplex]) -> Result<()> {
    ensure!(!complexes.is_empty(), "no complexes supplied");
    let mut names = HashSet::new();
    for complex in complexes {
        complex.validate()?;
        ensure!(
            names.insert(&complex.name),
            "duplicate complex name {}",
            complex.name
        );
    }
    Ok(())
}

pub fn read_prepared(path: &Path) -> Result<Vec<PreparedComplex>> {
    let complexes = PreparedBatch::read(path)?.into_complexes()?;
    validate_batch(&complexes)?;
    Ok(complexes)
}

pub fn prepare_tasks(
    root: &Path,
    tasks: &[DockingTask],
    pocket: PocketMode,
) -> Result<Vec<PreparedComplex>> {
    let mut proteins = HashMap::new();
    let mut ligands = HashMap::new();
    let mut complexes = Vec::with_capacity(tasks.len());
    for (i, task) in tasks.iter().enumerate() {
        let protein_path = existing(root, &task.protein_path)?;
        let description = chemistry::LigandDescription::resolve(root, &task.ligand_description)?;
        ensure!(
            !matches!(pocket, PocketMode::LigandCenter) || description.has_reference_coordinates(),
            "ligand-center pockets require ligand coordinates (SDF/MOL2); use a reference pocket for SMILES"
        );
        let protein = if let Some(protein) = proteins.get(&protein_path) {
            Arc::clone(protein)
        } else {
            let protein = Arc::new(chemistry::protein(&protein_path)?);
            proteins.insert(protein_path, Arc::clone(&protein));
            protein
        };
        let ligand = if let Some(ligand) = ligands.get(&description) {
            Arc::clone(ligand)
        } else {
            let ligand = Arc::new(description.read()?);
            ligands.insert(description, Arc::clone(&ligand));
            ligand
        };
        let name = task
            .complex_name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("complex_{i}"));
        let pocket_center = match pocket {
            PocketMode::Blind => None,
            PocketMode::LigandCenter => Some(mean(&ligand.graph.positions)),
            PocketMode::Reference => Some(chemistry::pocket_center(&existing(
                root,
                task.pocket_description
                    .as_deref()
                    .context("missing pocket_description")?,
            )?)?),
        };
        complexes.push(PreparedComplex {
            version: 1,
            name,
            ligand,
            protein,
            pocket_center,
        });
    }
    validate_batch(&complexes)?;
    Ok(complexes)
}
