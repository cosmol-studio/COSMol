use crate::*;
use nalgebra::{DMatrix, SymmetricEigen};
use rand::Rng;
use rand_distr::StandardNormal;

#[derive(Debug)]
pub struct HarmonicPrior {
    transform: DMatrix<f32>,
}
impl HarmonicPrior {
    pub fn new(graph: &AtomGraph) -> Self {
        Self::from_edges(
            graph.elements.len(),
            graph.bonds.iter().map(|b| (b.src as usize, b.dst as usize)),
        )
    }
    pub(crate) fn from_edges(n: usize, edges: impl Iterator<Item = (usize, usize)>) -> Self {
        let mut lap = DMatrix::<f32>::zeros(n, n);
        for (s, d) in edges {
            lap[(s, s)] += 1.0;
            lap[(s, d)] -= 1.0;
        }
        let eig = SymmetricEigen::new(lap);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let mut transform = DMatrix::zeros(n, n);
        for (k, &i) in order.iter().enumerate() {
            let scale = if k == 0 || eig.eigenvalues[i] <= 1e-8 {
                0.0
            } else {
                eig.eigenvalues[i].sqrt().recip()
            };
            for j in 0..n {
                transform[(j, k)] = eig.eigenvectors[(j, i)] * scale;
            }
        }
        Self { transform }
    }
    pub(crate) fn matrix(&self) -> &[f32] {
        self.transform.as_slice()
    }

    pub(crate) fn from_matrix(n: usize, values: Vec<f32>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            n.checked_mul(n) == Some(values.len()) && values.iter().all(|x| x.is_finite()),
            "invalid harmonic prior matrix"
        );
        Ok(Self {
            transform: DMatrix::from_vec(n, n, values),
        })
    }

    /// Free conformers use the unconditioned harmonic prior in conformer_utils.py.
    pub fn sample_unconditioned(&self, rng: &mut impl Rng) -> Vec<Point> {
        let n = self.transform.nrows();
        let noise = DMatrix::from_fn(n, 3, |_, _| rng.sample::<f32, _>(StandardNormal));
        let sample = &self.transform * noise;
        (0..n)
            .map(|i| [sample[(i, 0)], sample[(i, 1)], sample[(i, 2)]])
            .collect()
    }
    pub fn sample(&self, graph: &AtomGraph, rng: &mut impl Rng) -> Vec<Point> {
        let n = self.transform.nrows();
        let mut best = vec![];
        let mut best_loss = f32::INFINITY;
        for _ in 0..if graph.centers.is_empty() { 1 } else { 32 } {
            let noise = DMatrix::from_fn(n, 3, |_, _| rng.sample::<f32, _>(StandardNormal));
            let sample = &self.transform * noise;
            let mut p: Vec<_> = (0..n)
                .map(|i| [sample[(i, 0)], sample[(i, 1)], sample[(i, 2)]])
                .collect();
            let normal = chirality_loss(&p, &graph.centers, true, 0.02);
            let center = mean(&p);
            let mut mirrored = p.clone();
            for v in &mut mirrored {
                v[0] = 2.0 * center[0] - v[0];
            }
            let ml = chirality_loss(&mirrored, &graph.centers, true, 0.02);
            let loss = normal.min(ml);
            if ml < normal {
                p = mirrored;
            }
            if loss < best_loss {
                best = p;
                best_loss = loss;
            }
            if loss <= 0.0 {
                break;
            }
        }
        best
    }
}
pub fn chirality_loss(
    pos: &[Point],
    centers: &[(u32, [i32; 3])],
    normalized: bool,
    margin: f32,
) -> f32 {
    let mut sum = 0.0;
    let mut n = 0;
    for &(c, ns) in centers {
        if ns.iter().any(|&i| i < 0 || i as usize >= pos.len()) {
            continue;
        }
        let a = sub(pos[ns[0] as usize], pos[c as usize]);
        let b = sub(pos[ns[1] as usize], pos[c as usize]);
        let d = sub(pos[ns[2] as usize], pos[c as usize]);
        let mut v = dot(a, cross(b, d));
        if normalized {
            v /= (dot(a, a) * dot(b, b) * dot(d, d)).sqrt().max(1e-8);
        }
        sum += (margin - v).max(0.0);
        n += 1;
    }
    if n == 0 { 0.0 } else { sum / n as f32 }
}

/// Match models/utils.py::batch_chirality_loss_no_gt, including Torch's
/// negative indexing for an explicit H mapped to -1 during hydrogen removal.
/// The initialization prior intentionally uses the filtered helper above.
pub fn scoring_chirality_loss(pos: &[Point], centers: &[(u32, [i32; 3])]) -> f32 {
    if centers.is_empty() {
        return 0.0;
    }
    let mut loss = 0.0;
    for &(center, neighbors) in centers {
        let v = neighbors.map(|i| {
            let index = if i < 0 {
                (pos.len() as i32 + i) as usize
            } else {
                i as usize
            };
            let a = sub(pos[index], pos[center as usize]);
            let norm = dot(a, a).sqrt().max(1e-12);
            a.map(|v| v / norm)
        });
        loss += (0.05 - dot(v[0], cross(v[1], v[2])) / 3.0).max(0.0);
    }
    loss / centers.len() as f32
}
