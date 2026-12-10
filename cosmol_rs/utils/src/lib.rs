//! CPU-only chemical preprocessing and serializable molecular inputs.
#![doc = include_str!("../README.md")]
pub mod chemistry;
pub mod docking_graph;
pub mod graph;
pub mod input;
pub mod output;
pub mod paths;
pub mod prior;
pub mod screening;

pub use input::{DockingTask, PocketMode, prepare_tasks};
pub use output::{DockResult, Pose};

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
pub struct PreparedComplex {
    pub version: u32,
    pub name: String,
    pub ligand: Arc<Ligand>,
    pub protein: Arc<Protein>,
    pub pocket_center: Option<Point>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComplexRef {
    pub name: String,
    pub ligand: usize,
    pub protein: usize,
    pub pocket_center: Option<Point>,
}
/// Deduplicated wire representation: shared receptors are serialized once.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PreparedBatch {
    pub version: u32,
    pub ligands: Vec<Arc<Ligand>>,
    pub proteins: Vec<Arc<Protein>>,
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
            file.write_all(b"COSMOL\x01")?;
            file.write_all(&postcard::to_stdvec(self)?)?;
        }
        file.flush()?;
        Ok(())
    }
    pub fn read(path: &std::path::Path) -> anyhow::Result<Self> {
        let data = std::fs::read(path)?;
        if let Some(payload) = data.strip_prefix(b"COSMOL\x01") {
            Ok(postcard::from_bytes(payload)?)
        } else {
            Ok(serde_json::from_slice(&data)?)
        }
    }
    pub fn new(complexes: &[PreparedComplex]) -> Self {
        let mut b = Self {
            version: 1,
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
    pub fn into_complexes(self) -> anyhow::Result<Vec<PreparedComplex>> {
        anyhow::ensure!(self.version == 1, "unsupported batch schema version");
        let mut out = Vec::new();
        for c in self.complexes {
            let v = PreparedComplex {
                version: 1,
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
impl PreparedComplex {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.name.is_empty()
                && self.name != "."
                && self.name != ".."
                && !self.name.contains(['/', '\\']),
            "invalid complex name"
        );
        anyhow::ensure!(self.version == 1, "unsupported input schema");
        for g in [&self.ligand.graph, &self.protein.graph] {
            let n = g.elements.len();
            anyhow::ensure!(
                n > 0 && g.positions.len() == n && g.chirality.len() == n,
                "inconsistent atom graph arrays"
            );
            anyhow::ensure!(
                g.elements.iter().all(|&z| (0..119).contains(&z))
                    && g.chirality.iter().all(|&c| c == 0 || c == 1)
                    && g.positions.iter().flatten().all(|v| v.is_finite()),
                "invalid atomic numbers or coordinates"
            );
            for b in &g.bonds {
                anyhow::ensure!(
                    (b.src as usize) < n && (b.dst as usize) < n && (0..22).contains(&b.kind),
                    "invalid chemical bond"
                );
            }
            for &(c, ns) in &g.centers {
                anyhow::ensure!(
                    (c as usize) < n && ns.iter().all(|&i| i >= -1 && i < n as i32),
                    "invalid stereo indices"
                );
            }
        }
        let p = &self.protein;
        anyhow::ensure!(
            p.backbone_positions.iter().flatten().all(|v| v.is_finite())
                && self
                    .pocket_center
                    .is_none_or(|p| p.iter().all(|v| v.is_finite())),
            "invalid backbone or pocket coordinates"
        );
        anyhow::ensure!(
            p.backbone_positions.len() == p.backbone_atom_types.len()
                && p.backbone_positions.len() == p.backbone_residue_types.len(),
            "inconsistent backbone arrays"
        );
        anyhow::ensure!(
            p.backbone_atom_types.iter().all(|&t| t == 3 || t == 4)
                && p.backbone_residue_types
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
    pub ligand: Arc<Ligand>,
    pub heavy_indices: Vec<usize>,
}
pub mod conformer_archive;
