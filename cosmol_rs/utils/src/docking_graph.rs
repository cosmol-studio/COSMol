//! Build destination-sorted CSR directly; chemical adjacency is indexed once.
use crate::{
    graph::{Graph, SpatialIndex},
    *,
};

pub struct DockingGraphBuilder<'a> {
    ligand: &'a AtomGraph,
    protein: &'a AtomGraph,
    protein_rows: Vec<Vec<(usize, i32)>>,
    ligand_bonds: Vec<i32>,
    centers: Vec<Option<[i32; 3]>>,
}
impl<'a> DockingGraphBuilder<'a> {
    pub fn new(ligand: &'a AtomGraph, protein: &'a AtomGraph) -> Self {
        let n = ligand.elements.len();
        let mut ligand_bonds = vec![-1; n * n];
        for b in &ligand.bonds {
            let slot = &mut ligand_bonds[b.dst as usize * n + b.src as usize];
            if *slot < 0 || b.kind < *slot {
                *slot = b.kind;
            }
        }
        let mut protein_rows = vec![vec![]; protein.elements.len()];
        for b in &protein.bonds {
            protein_rows[b.dst as usize].push((b.src as usize, b.kind));
        }
        for row in &mut protein_rows {
            row.sort_unstable();
            row.dedup_by_key(|v| v.0);
        }
        let mut centers = vec![None; n];
        for &(c, ns) in &ligand.centers {
            centers[c as usize] = Some(ns);
        }
        Self {
            ligand,
            protein,
            protein_rows,
            ligand_bonds,
            centers,
        }
    }
    pub fn build(
        &self,
        index: &SpatialIndex,
        positions: &[Point],
        cutoff: f32,
        cap: usize,
    ) -> Graph {
        let l = positions.len();
        let p = self.protein;
        let neighbors: Vec<_> = positions
            .iter()
            .map(|&v| index.query(v, cutoff, cap))
            .collect();
        let mut selected = vec![false; p.elements.len()];
        for row in &neighbors {
            for &j in row {
                selected[j] = true;
            }
        }
        let ids: Vec<_> = selected
            .iter()
            .enumerate()
            .filter_map(|(j, &keep)| keep.then_some(j))
            .collect();
        let mut map = vec![usize::MAX; selected.len()];
        for (i, &j) in ids.iter().enumerate() {
            map[j] = l + i;
        }
        let mut incoming = vec![false; ids.len() * l];
        for (i, row) in neighbors.iter().enumerate() {
            for &j in row {
                incoming[(map[j] - l) * l + i] = true;
            }
        }
        let e = neighbors.iter().map(Vec::len).sum::<usize>() * 2 + l * l + ids.len() * 4;
        let mut g = Graph {
            elements: self.ligand.elements.clone(),
            positions: positions.to_vec(),
            chirality: self.ligand.chirality.clone(),
            ligand_mask: vec![1; l],
            ligand_indices: (0..l as i32).collect(),
            src: Vec::with_capacity(e),
            dst: Vec::with_capacity(e),
            kinds: Vec::with_capacity(e),
            edge_chiral: Vec::with_capacity(e),
            vectors: Vec::with_capacity(e),
            indptr: Vec::with_capacity(l + ids.len() + 1),
            ..Default::default()
        };
        for &j in &ids {
            g.elements.push(p.elements[j]);
            g.positions.push(p.positions[j]);
            g.chirality.push(0);
            g.ligand_mask.push(0);
        }
        g.indptr.push(0);
        let append = |g: &mut Graph, s: usize, d: usize, kind: i32| {
            g.src.push(s as i32);
            g.dst.push(d as i32);
            g.kinds.push(kind);
            g.vectors.push(sub(g.positions[s], g.positions[d]));
            g.edge_chiral.push(if d < l {
                self.centers[d]
                    .and_then(|ns| ns.iter().position(|&j| j == s as i32))
                    .map_or(0, |v| v as i32 + 1)
            } else {
                0
            });
        };
        for d in 0..l {
            let mut degree = 0;
            for s in 0..l {
                let delta = sub(positions[s], positions[d]);
                let radius = s != d && dot(delta, delta) < cutoff * cutoff && degree < 999;
                if radius {
                    degree += 1;
                }
                let chemical = self.ligand_bonds[d * l + s];
                if chemical >= 0 {
                    append(&mut g, s, d, chemical);
                } else if radius {
                    append(&mut g, s, d, 22);
                }
            }
            for &j in &neighbors[d] {
                append(&mut g, map[j], d, 22);
            }
            g.indptr.push(g.src.len() as i32);
        }
        for (i, &j) in ids.iter().enumerate() {
            let d = l + i;
            for s in 0..l {
                if incoming[i * l + s] {
                    append(&mut g, s, d, 22);
                }
            }
            for &(s, kind) in &self.protein_rows[j] {
                if map[s] != usize::MAX {
                    append(&mut g, map[s], d, kind);
                }
            }
            g.indptr.push(g.src.len() as i32);
        }
        g
    }
}
