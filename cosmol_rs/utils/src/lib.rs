//! CPU-only chemical preprocessing and serializable molecular inputs.
#![doc = include_str!("../README.md")]
pub mod chemistry;
#[cfg(feature = "validation")]
pub mod docking_graph;
pub mod graph;
pub mod input;
pub mod output;
pub mod paths;
pub mod prepared;
pub mod prior;
pub mod screening;

pub use input::{DockingTask, PocketMode, prepare_tasks};
pub use output::{DockResult, Pose};
pub use prepared::{LigandFeatures, PreparedDocking, PreparedLigand, PreparedProtein};

use serde::{Deserialize, Serialize};
use std::sync::Arc;
pub type Point = [f32; 3];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bond {
    pub src: u32,
    pub dst: u32,
    pub kind: i32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AtomGraph {
    pub elements: Vec<i32>,
    pub positions: Vec<Point>,
    pub bonds: Vec<Bond>,
    pub chirality: Vec<i32>,
    /// Center and three ordered neighbors, -1 denotes a removed explicit H.
    pub centers: Vec<(u32, [i32; 3])>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ligand {
    pub graph: AtomGraph,
    pub sdf_template: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Protein {
    pub graph: AtomGraph,
    pub backbone_positions: Vec<Point>,
    pub backbone_atom_types: Vec<i32>,
    pub backbone_residue_types: Vec<i32>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComplexRef {
    pub name: String,
    pub ligand: usize,
    pub protein: usize,
    pub pocket_center: Option<Point>,
}
const BATCH_VERSION: u32 = 2;
const BATCH_HEADER: &[u8] = b"COSMOL\x02";

/// Deduplicated wire representation: shared receptors are serialized once.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedBatch {
    pub version: u32,
    pub ligands: Vec<Arc<PreparedLigand>>,
    pub proteins: Vec<Arc<PreparedProtein>>,
    pub complexes: Vec<ComplexRef>,
}
impl PreparedBatch {
    /// JSON for inspection, compact versioned binary for transport by default.
    pub fn write(&self, path: &std::path::Path) -> anyhow::Result<()> {
        use std::io::Write;
        let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
        if path.extension().is_some_and(|e| e == "json") {
            serde_json::to_writer(&mut file, self)?;
        } else {
            file.write_all(BATCH_HEADER)?;
            file.write_all(&postcard::to_stdvec(self)?)?;
        }
        file.flush()?;
        Ok(())
    }
    pub fn read(path: &std::path::Path) -> anyhow::Result<Self> {
        let data = std::fs::read(path)?;
        if let Some(payload) = data.strip_prefix(BATCH_HEADER) {
            Ok(postcard::from_bytes(payload)?)
        } else {
            anyhow::ensure!(
                !data.starts_with(b"COSMOL"),
                "unsupported .csm format; regenerate with cosmol prepare"
            );
            Ok(serde_json::from_slice(&data)?)
        }
    }
    pub fn new(complexes: &[PreparedDocking]) -> Self {
        let mut b = Self {
            version: BATCH_VERSION,
            ligands: vec![],
            proteins: vec![],
            complexes: vec![],
        };
        let mut lm = std::collections::HashMap::new();
        let mut pm = std::collections::HashMap::new();
        for c in complexes {
            let l = *lm
                .entry(Arc::as_ptr(&c.ligand) as usize)
                .or_insert_with(|| {
                    b.ligands.push(Arc::clone(&c.ligand));
                    b.ligands.len() - 1
                });
            let p = *pm
                .entry(Arc::as_ptr(&c.protein) as usize)
                .or_insert_with(|| {
                    b.proteins.push(Arc::clone(&c.protein));
                    b.proteins.len() - 1
                });
            b.complexes.push(ComplexRef {
                name: c.name.clone(),
                ligand: l,
                protein: p,
                pocket_center: c.pocket_center,
            });
        }
        b
    }
    pub fn into_complexes(self) -> anyhow::Result<Vec<PreparedDocking>> {
        anyhow::ensure!(
            self.version == BATCH_VERSION,
            "unsupported batch schema version"
        );
        let mut out = Vec::new();
        for c in self.complexes {
            let v = PreparedDocking {
                seed: None,
                name: c.name,
                ligand: Arc::clone(
                    self.ligands
                        .get(c.ligand)
                        .ok_or_else(|| anyhow::anyhow!("invalid ligand reference"))?,
                ),
                protein: Arc::clone(
                    self.proteins
                        .get(c.protein)
                        .ok_or_else(|| anyhow::anyhow!("invalid protein reference"))?,
                ),
                pocket_center: c.pocket_center,
            };
            v.validate()?;
            out.push(v);
        }
        Ok(out)
    }
}
impl PreparedDocking {
    pub(crate) fn validate_name(name: &str) -> anyhow::Result<()> {
        anyhow::ensure!(
            !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\']),
            "invalid complex name"
        );
        Ok(())
    }
    pub fn validate(&self) -> anyhow::Result<()> {
        Self::validate_name(&self.name)?;
        anyhow::ensure!(
            self.pocket_center
                .is_none_or(|p| p.iter().all(|v| v.is_finite())),
            "invalid backbone or pocket coordinates"
        );
        Ok(())
    }
}
impl AtomGraph {
    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        let n = self.elements.len();
        anyhow::ensure!(
            n > 0 && self.positions.len() == n && self.chirality.len() == n,
            "inconsistent atom graph arrays"
        );
        anyhow::ensure!(
            self.elements.iter().all(|&z| (0..119).contains(&z))
                && self.chirality.iter().all(|&c| c == 0 || c == 1)
                && self.positions.iter().flatten().all(|v| v.is_finite()),
            "invalid atomic numbers or coordinates"
        );
        for b in &self.bonds {
            anyhow::ensure!(
                (b.src as usize) < n && (b.dst as usize) < n && (0..22).contains(&b.kind),
                "invalid chemical bond"
            );
        }
        for &(c, ns) in &self.centers {
            anyhow::ensure!(
                (c as usize) < n && ns.iter().all(|&i| i >= -1 && i < n as i32),
                "invalid stereo indices"
            );
        }
        Ok(())
    }
}
impl Protein {
    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        self.graph.validate()?;

        anyhow::ensure!(
            self.backbone_positions
                .iter()
                .flatten()
                .all(|v| v.is_finite()),
            "invalid backbone or pocket coordinates"
        );
        anyhow::ensure!(
            self.backbone_positions.len() == self.backbone_atom_types.len()
                && self.backbone_positions.len() == self.backbone_residue_types.len(),
            "inconsistent backbone arrays"
        );
        anyhow::ensure!(
            self.backbone_atom_types.iter().all(|&t| t == 3 || t == 4)
                && self
                    .backbone_residue_types
                    .iter()
                    .all(|&r| (0..25).contains(&r)),
            "invalid backbone features"
        );
        Ok(())
    }
}
pub fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
pub fn mean(points: &[Point]) -> Point {
    let mut sum = [0.0; 3];
    for p in points {
        for k in 0..3 {
            sum[k] += p[k];
        }
    }
    for x in &mut sum {
        *x /= points.len().max(1) as f32;
    }
    sum
}

/// CPU-only explicit-H input and mapping into the docking heavy-atom order.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnboundLigand {
    pub ligand: Arc<PreparedLigand>,
    pub heavy_indices: Vec<usize>,
}
pub mod conformer_archive;
