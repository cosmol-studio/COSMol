//! Independently reusable protein and ligand inputs for staged docking.
//! All coordinates and harmonic transforms keep their original FP32 values.
use crate::{
    AtomGraph, Bond, Ligand, Point, Protein,
    graph::{self, Graph},
    prior::HarmonicPrior,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::sync::{Arc, OnceLock};

// Check the envelope before decoding the layout-dependent Postcard payload.
pub const VERSION: u8 = 1;

/// Signals that the original structure must be prepared again.
#[derive(Debug)]
pub struct UnsupportedVersion(pub u8);

impl std::fmt::Display for UnsupportedVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "unsupported prepared input version {} (expected {VERSION}); regenerate from source",
            self.0
        )
    }
}
impl std::error::Error for UnsupportedVersion {}

const PROTEIN: u8 = 1;
const LIGAND: u8 = 2;

fn encode(kind: u8, value: &impl Serialize) -> Result<Vec<u8>> {
    let mut bytes = b"CSIN".to_vec();
    bytes.extend([VERSION, kind]);
    Ok(postcard::to_extend(value, bytes)?)
}

fn decode<T: DeserializeOwned>(bytes: &[u8], kind: u8) -> Result<T> {
    ensure!(
        bytes.starts_with(b"CSIN") && bytes.len() >= 6,
        "invalid prepared input header"
    );
    if bytes[4] != VERSION {
        return Err(UnsupportedVersion(bytes[4]).into());
    }
    ensure!(bytes[5] == kind, "wrong prepared input kind");
    let (value, rest) = postcard::take_from_bytes(&bytes[6..])?;
    ensure!(rest.is_empty(), "trailing bytes in prepared input");
    Ok(value)
}

/// Incoming neighbors sorted by source within each destination row.
#[derive(Debug, Serialize, Deserialize)]
pub struct Csr {
    pub ptr: Vec<i32>,
    pub src: Vec<i32>,
}

impl Csr {
    fn validate(&self, nodes: usize) -> Result<()> {
        ensure!(
            self.ptr.len() == nodes + 1
                && self.ptr.first() == Some(&0)
                && self.ptr.last() == Some(&i32::try_from(self.src.len())?)
                && self.ptr.windows(2).all(|w| w[0] <= w[1]),
            "invalid CSR offsets"
        );
        ensure!(
            self.src.iter().all(|&s| (s as usize) < nodes),
            "invalid CSR neighbor"
        );
        for row in self.ptr.windows(2) {
            let ids = &self.src[row[0] as usize..row[1] as usize];
            ensure!(
                ids.windows(2).all(|w| w[0] < w[1]),
                "unordered or duplicate CSR neighbors"
            );
        }
        Ok(())
    }
    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.ptr.windows(2).enumerate().flat_map(|(dst, w)| {
            self.src[w[0] as usize..w[1] as usize]
                .iter()
                .map(move |&s| (s as usize, dst))
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct BondCsr {
    pub rows: Csr,
    pub kinds: Vec<i32>,
}

impl BondCsr {
    // Move bonds out of the node payload. Keep only one copy on the wire.
    fn take(g: &mut AtomGraph) -> Result<Self> {
        let mut edges = std::mem::take(&mut g.bonds);
        edges.sort_unstable_by_key(|b| (b.dst, b.src, b.kind));
        let mut ptr = vec![0i32; g.elements.len() + 1];
        let mut src = Vec::with_capacity(edges.len());
        let mut kinds = Vec::with_capacity(edges.len());
        i32::try_from(edges.len())?;
        for b in edges {
            ptr[b.dst as usize + 1] += 1;
            src.push(i32::try_from(b.src)?);
            kinds.push(b.kind);
        }
        for i in 1..ptr.len() {
            ptr[i] += ptr[i - 1];
        }
        let bonds = Self {
            rows: Csr { ptr, src },
            kinds,
        };
        bonds.validate(g)?;
        Ok(bonds)
    }
    fn validate(&self, g: &AtomGraph) -> Result<()> {
        ensure!(g.bonds.is_empty(), "duplicate bond representation");
        self.rows.validate(g.elements.len())?;
        ensure!(
            self.kinds.len() == self.rows.src.len()
                && self.kinds.iter().all(|k| (0..22).contains(k)),
            "invalid bond kinds"
        );
        Ok(())
    }

    pub fn edges(&self) -> impl Iterator<Item = Bond> + '_ {
        self.rows
            .pairs()
            .zip(&self.kinds)
            .map(|((src, dst), &kind)| Bond {
                src: src as u32,
                dst: dst as u32,
                kind,
            })
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ProteinData {
    nodes: Protein,
    bonds: BondCsr,
    backbone: Option<Csr>,
}

/// Static protein features and chemical CSR. The optional 8 Å backbone CSR
/// contains only indices; edge vectors are recovered from FP32 coordinates.
#[derive(Debug, Serialize, Deserialize)]
#[serde(try_from = "ProteinData")]
pub struct PreparedProtein(ProteinData);

impl TryFrom<ProteinData> for PreparedProtein {
    type Error = anyhow::Error;
    fn try_from(data: ProteinData) -> Result<Self> {
        data.nodes.validate()?;
        data.bonds.validate(&data.nodes.graph)?;
        if let Some(rows) = &data.backbone {
            rows.validate(data.nodes.backbone_positions.len())?;
            ensure!(
                rows.ptr.windows(2).all(|w| w[1] - w[0] <= 64) && rows.pairs().all(|(s, d)| s != d),
                "invalid backbone neighbors"
            );
        }
        Ok(Self(data))
    }
}

impl PreparedProtein {
    pub fn new(protein: Protein) -> Result<Self> {
        let mut input = Self::without_backbone_edges(protein)?;
        let g = graph::backbone(&input.0.nodes, 8.);
        input.0.backbone = Some(Csr {
            ptr: g.indptr,
            src: g.src,
        });
        Ok(input)
    }
    /// Omit the adjacency. Blind docking recreates it using the original CPU builder.
    pub fn without_backbone_edges(mut protein: Protein) -> Result<Self> {
        protein.validate()?;
        let bonds = BondCsr::take(&mut protein.graph)?;
        Ok(Self(ProteinData {
            nodes: protein,
            bonds,
            backbone: None,
        }))
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode(PROTEIN, &self.0)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        decode(bytes, PROTEIN)
    }
    pub fn nodes(&self) -> &Protein {
        &self.0.nodes
    }
    pub fn bonds(&self) -> &BondCsr {
        &self.0.bonds
    }
    pub fn backbone_edges(&self) -> Option<&Csr> {
        self.0.backbone.as_ref()
    }

    pub fn backbone_graph(&self) -> Graph {
        let p = &self.0.nodes;
        let Some(rows) = &self.0.backbone else {
            return graph::backbone(p, 8.);
        };
        let mut g = graph::backbone_nodes(p);
        g.indptr = rows.ptr.clone();
        g.src = rows.src.clone();
        g.kinds = vec![0; g.src.len()];
        g.edge_chiral = vec![0; g.src.len()];
        g.dst.reserve(g.src.len());
        g.vectors.reserve(g.src.len());
        for (s, d) in rows.pairs() {
            g.dst.push(d as i32);
            g.vectors.push(crate::sub(g.positions[s], g.positions[d]));
        }
        g
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LigandData {
    nodes: Ligand,
    bonds: BondCsr,
}

// Borrow the matrix for encoding, own it after decoding.
#[derive(Debug, Serialize, Deserialize)]
enum Prior<T> {
    Deferred,
    Computed(T),
}

/// Compact ligand topology and optional harmonic prior. Encoding or decoding
/// this type never constructs the dense bond matrix or stereo lookup table.
#[derive(Debug, Deserialize)]
#[serde(try_from = "(LigandData, Prior<Vec<f32>>)")]
pub struct LigandFeatures {
    data: LigandData,
    prior: OnceLock<HarmonicPrior>,
}

impl Serialize for LigandFeatures {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let prior = match self.prior.get() {
            Some(p) => Prior::Computed(p.matrix()),
            None => Prior::Deferred,
        };
        (&self.data, prior).serialize(serializer)
    }
}

impl TryFrom<(LigandData, Prior<Vec<f32>>)> for LigandFeatures {
    type Error = anyhow::Error;
    fn try_from((data, stage): (LigandData, Prior<Vec<f32>>)) -> Result<Self> {
        data.nodes.graph.validate()?;
        data.bonds.validate(&data.nodes.graph)?;
        let prior = match stage {
            Prior::Deferred => OnceLock::new(),
            Prior::Computed(values) => OnceLock::from(HarmonicPrior::from_matrix(
                data.nodes.graph.elements.len(),
                values,
            )?),
        };
        Ok(Self { data, prior })
    }
}

impl LigandFeatures {
    /// Compute the harmonic prior now and include it in the encoded ligand.
    pub fn new(ligand: Ligand) -> Result<Self> {
        let input = Self::deferred(ligand)?;
        input.prior();
        Ok(input)
    }
    /// Compute the prior on first use and share it across subsequent jobs.
    pub fn deferred(mut ligand: Ligand) -> Result<Self> {
        ligand.graph.validate()?;
        let bonds = BondCsr::take(&mut ligand.graph)?;
        Ok(Self {
            data: LigandData {
                nodes: ligand,
                bonds,
            },
            prior: OnceLock::new(),
        })
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode(LIGAND, self)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        decode(bytes, LIGAND)
    }
    pub fn nodes(&self) -> &Ligand {
        &self.data.nodes
    }
    pub fn bonds(&self) -> &BondCsr {
        &self.data.bonds
    }
    pub fn has_prior(&self) -> bool {
        self.prior.get().is_some()
    }
    pub fn prior(&self) -> &HarmonicPrior {
        self.prior.get_or_init(|| {
            HarmonicPrior::from_edges(
                self.data.nodes.graph.elements.len(),
                self.data.bonds.rows.pairs(),
            )
        })
    }

    /// Consume the compact features, preserving any previously computed prior.
    pub fn prepare(self) -> Result<PreparedLigand> {
        let n = self.nodes().graph.elements.len();
        ensure!(
            n <= 1000,
            "GPU graph construction supports up to 1000 ligand atoms"
        );
        let mut bond_matrix = vec![-1; n * n];
        for edge in self.bonds().edges() {
            bond_matrix[edge.dst as usize * n + edge.src as usize] = edge.kind;
        }
        let mut center_neighbors = vec![-99; n * 3];
        for &(i, neighbors) in &self.nodes().graph.centers {
            let start = i as usize * 3;
            center_neighbors[start..start + 3].copy_from_slice(&neighbors);
        }
        Ok(PreparedLigand {
            features: self,
            bond_matrix,
            center_neighbors,
        })
    }
}

/// Inference-ready ligand. The two derived arrays are local to the compute
/// process. Its serialized representation is identical to [`LigandFeatures`].
#[derive(Debug)]
pub struct PreparedLigand {
    features: LigandFeatures,
    bond_matrix: Vec<i32>,
    center_neighbors: Vec<i32>,
}

impl Serialize for PreparedLigand {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        self.features.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PreparedLigand {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        LigandFeatures::deserialize(deserializer)?
            .prepare()
            .map_err(serde::de::Error::custom)
    }
}

impl PreparedLigand {
    pub fn new(ligand: Ligand) -> Result<Self> {
        // Check the device size limit before computing the harmonic prior.
        let input = Self::deferred(ligand)?;
        input.prior();
        Ok(input)
    }

    pub fn deferred(ligand: Ligand) -> Result<Self> {
        LigandFeatures::deferred(ligand)?.prepare()
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        self.features.to_bytes()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        LigandFeatures::from_bytes(bytes)?.prepare()
    }

    pub fn nodes(&self) -> &Ligand {
        self.features.nodes()
    }

    pub fn bonds(&self) -> &BondCsr {
        self.features.bonds()
    }

    pub fn has_prior(&self) -> bool {
        self.features.has_prior()
    }

    pub fn prior(&self) -> &HarmonicPrior {
        self.features.prior()
    }

    pub fn bond_matrix(&self) -> &[i32] {
        &self.bond_matrix
    }
    pub fn center_neighbors(&self) -> &[i32] {
        &self.center_neighbors
    }
}

/// Pair reusable inputs at execution time, independently of their serialization.
#[derive(Clone, Debug)]
pub struct PreparedDocking {
    /// Run-specific seed for this task. Prepared files store chemistry only.
    pub seed: Option<u64>,
    pub name: String,
    pub protein: Arc<PreparedProtein>,
    pub ligand: Arc<PreparedLigand>,
    pub pocket_center: Option<Point>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_csr_before_using_row_offsets() {
        let valid = Csr {
            ptr: vec![0, 0, 2],
            src: vec![0, 1],
        };
        valid.validate(2).unwrap();
        for ptr in [vec![0, 2], vec![0, -1, 2], vec![0, 3, 2], vec![0, 0, 1]] {
            assert!(
                Csr {
                    ptr,
                    src: valid.src.clone()
                }
                .validate(2)
                .is_err()
            );
        }
        for src in [vec![0, 0], vec![1, 0], vec![0, 2], vec![-1, 0]] {
            assert!(
                Csr {
                    ptr: valid.ptr.clone(),
                    src
                }
                .validate(2)
                .is_err()
            );
        }
    }

    #[test]
    fn uses_supplied_matrix_without_recomputing() -> Result<()> {
        let l = LigandFeatures::deferred(crate::chemistry::ligand_smiles("CCO")?)?;
        let packed = |v: Vec<f32>| encode(LIGAND, &(&l.data, Prior::Computed(v)));
        assert!(PreparedLigand::from_bytes(&packed(vec![0.; 8])?).is_err());
        assert!(PreparedLigand::from_bytes(&packed(vec![f32::NAN; 9])?).is_err());
        let supplied = PreparedLigand::from_bytes(&packed(vec![0.; 9])?)?;
        assert_eq!(supplied.prior().matrix(), &[0.; 9]);
        assert_ne!(supplied.prior().matrix(), l.prior().matrix());
        Ok(())
    }
}
