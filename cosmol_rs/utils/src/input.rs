//! Prepare docking jobs on CPU; shared structures are loaded only once per batch.
use crate::{
    Point, PreparedBatch, PreparedDocking, PreparedLigand, PreparedProtein, chemistry, mean,
    paths::existing,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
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

pub fn validate_batch(complexes: &[PreparedDocking]) -> Result<()> {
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

pub fn read_prepared(path: &Path) -> Result<Vec<PreparedDocking>> {
    let complexes = PreparedBatch::read(path)?.into_complexes()?;
    validate_batch(&complexes)?;
    Ok(complexes)
}

fn reference_center(root: &Path, description: &str) -> Result<Point> {
    let description = description.trim();
    if description.starts_with('[') {
        let center: Point = serde_json::from_str(description)
            .context("pocket_description must contain three finite numbers [x,y,z]")?;
        ensure!(
            center.iter().all(|x| x.is_finite()),
            "pocket_description coordinates must be finite"
        );
        return Ok(center);
    }
    ensure!(!description.is_empty(), "missing pocket_description");
    chemistry::pocket_center(&existing(root, description)?)
}

// Only tasks referencing the same molecule share this cell. The manifest does
// not retain a global cache of graphs after their last task has been consumed.
type Shared<T> = Arc<OnceLock<Result<Arc<T>, String>>>;

fn load_once<T>(cell: &Shared<T>, load: impl FnOnce() -> Result<T>) -> Result<Arc<T>> {
    cell.get_or_init(|| load().map(Arc::new).map_err(|err| format!("{err:#}")))
        .clone()
        .map_err(anyhow::Error::msg)
}

pub struct SampleTask {
    pub seed: Option<u64>,
    pub name: String,
    protein_path: PathBuf,
    ligand_input: chemistry::LigandDescription,
    protein: Shared<PreparedProtein>,
    ligand: Shared<PreparedLigand>,
    pocket: PocketMode,
    reference: Option<(PathBuf, String)>,
}

impl SampleTask {
    pub fn prepare(self) -> Result<PreparedDocking> {
        let protein = load_once(&self.protein, || {
            let raw = chemistry::protein(&self.protein_path)?;
            match self.pocket {
                PocketMode::Blind => PreparedProtein::new(raw),
                _ => PreparedProtein::without_backbone_edges(raw),
            }
        })
        .with_context(|| format!("{}: protein {}", self.name, self.protein_path.display()))?;
        let ligand = load_once(&self.ligand, || {
            PreparedLigand::new(self.ligand_input.read()?)
        })
        .with_context(|| format!("{}: ligand", self.name))?;
        let pocket_center = match self.pocket {
            PocketMode::Blind => None,
            PocketMode::LigandCenter => Some(mean(&ligand.nodes().graph.positions)),
            PocketMode::Reference => {
                let (root, description) = self.reference.context("missing pocket_description")?;
                Some(reference_center(&root, &description)?)
            }
        };
        let sample = PreparedDocking {
            seed: self.seed,
            name: self.name,
            protein,
            ligand,
            pocket_center,
        };
        sample.validate()?;
        Ok(sample)
    }
}

/// Validate the manifest and identify shared resources without reading structures.
pub fn plan_tasks(
    root: &Path,
    tasks: &[DockingTask],
    pocket: PocketMode,
) -> Result<Vec<SampleTask>> {
    ensure!(!tasks.is_empty(), "no complexes supplied");
    let mut names = HashSet::new();
    let mut proteins = HashMap::new();
    let mut ligands = HashMap::new();
    let mut plan = Vec::with_capacity(tasks.len());
    for (i, task) in tasks.iter().enumerate() {
        let name = task
            .complex_name
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("complex_{i}"));
        PreparedDocking::validate_name(&name)?;
        ensure!(names.insert(name.clone()), "duplicate complex name {name}");
        let protein_path = existing(root, &task.protein_path)?;
        let ligand_input = chemistry::LigandDescription::resolve(root, &task.ligand_description)?;
        ensure!(
            !matches!(pocket, PocketMode::LigandCenter) || ligand_input.has_reference_coordinates(),
            "ligand-center pockets require ligand coordinates (SDF/MOL2); use a reference pocket for SMILES"
        );
        plan.push(SampleTask {
            seed: None,
            name,
            protein: Arc::clone(proteins.entry(protein_path.clone()).or_default()),
            ligand: Arc::clone(ligands.entry(ligand_input.clone()).or_default()),
            protein_path,
            ligand_input,
            pocket,
            reference: task
                .pocket_description
                .clone()
                .map(|s| (root.to_owned(), s)),
        });
    }
    Ok(plan)
}

pub fn prepare_tasks(
    root: &Path,
    tasks: &[DockingTask],
    pocket: PocketMode,
) -> Result<Vec<PreparedDocking>> {
    plan_tasks(root, tasks, pocket)?
        .into_iter()
        .map(SampleTask::prepare)
        .collect()
}
