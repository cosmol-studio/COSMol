use crate::*;
use std::collections::HashMap;

/// Flat CSR graph: no tensor backend, Python objects, or nested edge allocations.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Graph {
    pub elements: Vec<i32>,
    pub positions: Vec<Point>,
    pub chirality: Vec<i32>,
    pub ligand_mask: Vec<i32>,
    pub src: Vec<i32>,
    pub dst: Vec<i32>,
    pub kinds: Vec<i32>,
    pub edge_chiral: Vec<i32>,
    pub vectors: Vec<Point>,
    pub indptr: Vec<i32>,
    pub batch: Vec<i32>,
    pub ligand_indices: Vec<i32>,
    pub node_ptr: Vec<usize>,
    pub ligand_ptr: Vec<usize>,
}
impl Graph {
    pub fn finish(&mut self, mut edges: Vec<(usize, usize, i32)>, centers: &[(usize, [i32; 3])]) {
        edges.sort_unstable_by_key(|&(s, d, k)| (d, s, k));
        edges.dedup_by_key(|e| (e.1, e.0));
        self.indptr = vec![0; self.elements.len() + 1];
        let stereo: HashMap<_, _> = centers.iter().copied().collect();
        for (s, d, k) in edges {
            self.src.push(s as i32);
            self.dst.push(d as i32);
            self.kinds.push(k);
            self.vectors.push(sub(self.positions[s], self.positions[d]));
            self.indptr[d + 1] += 1;
            self.edge_chiral.push(
                stereo
                    .get(&d)
                    .and_then(|n| n.iter().position(|&v| v == s as i32))
                    .map_or(0, |i| i as i32 + 1),
            );
        }
        for i in 1..self.indptr.len() {
            self.indptr[i] += self.indptr[i - 1];
        }
    }
    pub fn batch(graphs: &[Graph]) -> Self {
        let n = graphs.iter().map(|g| g.elements.len()).sum();
        let e = graphs.iter().map(|g| g.src.len()).sum();
        let l = graphs.iter().map(|g| g.ligand_indices.len()).sum();
        let mut out = Self {
            elements: Vec::with_capacity(n),
            positions: Vec::with_capacity(n),
            chirality: Vec::with_capacity(n),
            ligand_mask: Vec::with_capacity(n),
            src: Vec::with_capacity(e),
            dst: Vec::with_capacity(e),
            kinds: Vec::with_capacity(e),
            edge_chiral: Vec::with_capacity(e),
            vectors: Vec::with_capacity(e),
            indptr: Vec::with_capacity(n + 1),
            batch: Vec::with_capacity(n),
            ligand_indices: Vec::with_capacity(l),
            node_ptr: Vec::with_capacity(graphs.len() + 1),
            ligand_ptr: Vec::with_capacity(graphs.len() + 1),
        };
        out.node_ptr.push(0);
        out.ligand_ptr.push(0);
        out.indptr.push(0);
        for (b, g) in graphs.iter().enumerate() {
            let offset = out.elements.len() as i32;
            let eoffset = out.src.len() as i32;
            out.elements.extend_from_slice(&g.elements);
            out.positions.extend_from_slice(&g.positions);
            out.chirality.extend_from_slice(&g.chirality);
            out.ligand_mask.extend_from_slice(&g.ligand_mask);
            out.src.extend(g.src.iter().map(|v| v + offset));
            out.dst.extend(g.dst.iter().map(|v| v + offset));
            out.kinds.extend_from_slice(&g.kinds);
            out.edge_chiral.extend_from_slice(&g.edge_chiral);
            out.vectors.extend_from_slice(&g.vectors);
            out.indptr
                .extend(g.indptr.iter().skip(1).map(|v| v + eoffset));
            out.ligand_indices
                .extend(g.ligand_indices.iter().map(|v| v + offset));
            out.batch
                .extend(std::iter::repeat_n(b as i32, g.elements.len()));
            out.node_ptr.push(out.elements.len());
            out.ligand_ptr.push(out.ligand_indices.len());
        }
        out
    }
}
pub struct SpatialIndex<'a> {
    positions: &'a [Point],
    cells: HashMap<(i32, i32, i32), Vec<usize>>,
    candidates: HashMap<(i32, i32, i32), Vec<usize>>,
    width: f32,
}
impl<'a> SpatialIndex<'a> {
    pub fn new(positions: &'a [Point], width: f32) -> Self {
        let mut s = Self {
            positions,
            cells: HashMap::new(),
            candidates: HashMap::new(),
            width,
        };
        for (i, &p) in positions.iter().enumerate() {
            s.cells.entry(s.key(p)).or_default().push(i);
            let (x, y, z) = s.key(p);
            for a in x - 1..=x + 1 {
                for b in y - 1..=y + 1 {
                    for c in z - 1..=z + 1 {
                        s.candidates.entry((a, b, c)).or_default().push(i);
                    }
                }
            }
        }
        s
    }
    fn key(&self, p: Point) -> (i32, i32, i32) {
        (
            (p[0] / self.width).floor() as i32,
            (p[1] / self.width).floor() as i32,
            (p[2] / self.width).floor() as i32,
        )
    }
    pub fn query(&self, p: Point, r: f32, limit: usize) -> Vec<usize> {
        let (x, y, z) = self.key(p);
        if r <= self.width {
            return self
                .candidates
                .get(&(x, y, z))
                .into_iter()
                .flatten()
                .filter_map(|&i| {
                    let d = sub(self.positions[i], p);
                    (dot(d, d) < r * r).then_some(i)
                })
                .take(limit)
                .collect();
        }
        let n = (r / self.width).ceil() as i32;
        let r2 = r * r;
        let mut found = Vec::new();
        for a in x - n..=x + n {
            for b in y - n..=y + n {
                for c in z - n..=z + n {
                    if let Some(ids) = self.cells.get(&(a, b, c)) {
                        for &i in ids {
                            let d = sub(self.positions[i], p);
                            if dot(d, d) < r2 {
                                found.push(i);
                            }
                        }
                    }
                }
            }
        }
        found.sort_unstable();
        found.truncate(limit);
        found
    }
}
#[cfg(feature = "validation")]
pub fn docking(
    ligand: &AtomGraph,
    protein: &AtomGraph,
    index: &SpatialIndex,
    positions: &[Point],
    cutoff: f32,
) -> Graph {
    docking_with_limit(ligand, protein, index, positions, cutoff, 9999)
}
#[cfg(feature = "validation")]
pub fn docking_with_limit(
    ligand: &AtomGraph,
    protein: &AtomGraph,
    index: &SpatialIndex,
    positions: &[Point],
    cutoff: f32,
    max_num_neighbors: usize,
) -> Graph {
    let n = positions.len();
    let mut selected = vec![false; protein.elements.len()];
    let mut pairs = Vec::new();
    for (i, &p) in positions.iter().enumerate() {
        for j in index.query(p, cutoff, max_num_neighbors) {
            selected[j] = true;
            pairs.push((i, j));
        }
    }
    let mut g = Graph {
        elements: ligand.elements.clone(),
        positions: positions.to_vec(),
        chirality: ligand.chirality.clone(),
        ligand_mask: vec![1; n],
        ligand_indices: (0..n as i32).collect(),
        ..Default::default()
    };
    let mut map = vec![usize::MAX; selected.len()];
    for (j, &keep) in selected.iter().enumerate() {
        if keep {
            map[j] = g.elements.len();
            g.elements.push(protein.elements[j]);
            g.positions.push(protein.positions[j]);
            g.chirality.push(0);
            g.ligand_mask.push(0);
        }
    }
    let mut edges = Vec::with_capacity(pairs.len() * 2 + n * n + protein.bonds.len());
    for b in &ligand.bonds {
        edges.push((b.src as usize, b.dst as usize, b.kind));
    }
    for b in &protein.bonds {
        let s = map[b.src as usize];
        let d = map[b.dst as usize];
        if s != usize::MAX && d != usize::MAX {
            edges.push((s, d, b.kind));
        }
    }
    for (i, j) in pairs {
        edges.push((i, map[j], 22));
        edges.push((map[j], i, 22));
    }
    for i in 0..n {
        let mut degree = 0;
        for j in 0..n {
            let d = sub(positions[i], positions[j]);
            if i != j && dot(d, d) < cutoff * cutoff {
                edges.push((j, i, 22));
                degree += 1;
                if degree == 999 {
                    break;
                }
            }
        }
    }
    let centers: Vec<_> = ligand
        .centers
        .iter()
        .map(|&(c, ns)| (c as usize, ns))
        .collect();
    g.finish(edges, &centers);
    g
}
pub fn backbone(protein: &Protein, cutoff: f32) -> Graph {
    let pos = &protein.backbone_positions;
    let index = SpatialIndex::new(pos, cutoff);
    let mut edges = Vec::new();
    for (i, &p) in pos.iter().enumerate() {
        let mut neighbors = index.query(p, cutoff, usize::MAX);
        neighbors.retain(|&j| j != i);
        neighbors.truncate(64);
        for j in neighbors {
            edges.push((j, i, 0));
        }
    }
    let mut g = backbone_nodes(protein);
    g.finish(edges, &[]);
    g
}

pub(crate) fn backbone_nodes(protein: &Protein) -> Graph {
    Graph {
        elements: protein.backbone_atom_types.clone(),
        positions: protein.backbone_positions.clone(),
        chirality: protein.backbone_residue_types.clone(),
        ligand_mask: vec![0; protein.backbone_positions.len()],
        ligand_indices: protein
            .backbone_atom_types
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == 4).then_some(i as i32))
            .collect(),
        ..Default::default()
    }
}
pub fn rank_centers(
    protein: &AtomGraph,
    index: &SpatialIndex,
    centers: &[Point],
    cutoff: f32,
) -> Graph {
    let mut g = Graph::default();
    let mut pairs = Vec::new();
    for (c, &p) in centers.iter().enumerate() {
        for a in index.query(p, cutoff, 1024) {
            pairs.push((g.elements.len(), c));
            g.elements.push(protein.elements[a]);
            g.positions.push(protein.positions[a]);
        }
    }
    let n = g.elements.len();
    g.elements.extend(std::iter::repeat_n(119, centers.len()));
    g.positions.extend_from_slice(centers);
    g.ligand_indices = (n..g.elements.len()).map(|v| v as i32).collect();
    g.chirality = vec![0; g.elements.len()];
    g.ligand_mask = vec![0; g.elements.len()];
    let mut edges = Vec::with_capacity(pairs.len() * 2);
    for (a, c) in pairs {
        edges.push((a, n + c, 0));
        edges.push((n + c, a, 0));
    }
    g.finish(edges, &[]);
    g
}

/// Full explicit-H ligand graph used by the free conformation task.
#[cfg(feature = "validation")]
pub fn conformation(atoms: &AtomGraph, positions: &[Point], radius: f32) -> Graph {
    let n = atoms.elements.len();
    let mut graph = Graph {
        elements: atoms.elements.clone(),
        positions: positions.to_vec(),
        chirality: atoms.chirality.clone(),
        ligand_mask: vec![1; n],
        batch: vec![0; n],
        ligand_indices: (0..n as i32).collect(),
        node_ptr: vec![0, n],
        ligand_ptr: vec![0, n],
        ..Default::default()
    };
    let spatial = SpatialIndex::new(positions, radius);
    let mut edges: Vec<_> = atoms
        .bonds
        .iter()
        .filter(|b| b.kind != 4)
        .map(|b| (b.src as usize, b.dst as usize, b.kind))
        .collect();
    for (dst, &p) in positions.iter().enumerate() {
        edges.extend(
            spatial
                .query(p, radius, usize::MAX)
                .into_iter()
                .filter(|&s| s != dst)
                .take(999)
                .map(|src| (src, dst, 22)),
        );
    }
    graph.finish(
        edges,
        &atoms
            .centers
            .iter()
            .map(|&(c, n)| (c as usize, n))
            .collect::<Vec<_>>(),
    );
    graph
}
