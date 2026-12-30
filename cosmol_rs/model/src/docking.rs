//! Docking and blind-pocket inference.
use crate::{COSMol, Timings, network::try_download};
use anyhow::{Context, Result, ensure};
use burn::tensor::Tensor;
use cosmol_dock_utils::{
    graph::{self, SpatialIndex},
    prior::scoring_chirality_loss,
    *,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const DEFAULT_POCKET_CHUNK_SIZE: usize = 256;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DockingOptions {
    pub num_conformations: usize,
    pub steps: usize,
    pub pose_batch_size: usize,
    pub seed: u64,
    /// Select a chirality-compatible initial conformer before docking.
    #[serde(default)]
    pub correct_prior_chirality: bool,
    /// Downweight final pose scores when the chirality loss exceeds 0.3.
    #[serde(default)]
    pub chirality_penalty: bool,
    pub pocket_chunk_size: usize,
}
impl Default for DockingOptions {
    fn default() -> Self {
        Self {
            num_conformations: 40,
            steps: 50,
            pose_batch_size: 40,
            seed: 42,
            correct_prior_chirality: false,
            chirality_penalty: false,
            pocket_chunk_size: DEFAULT_POCKET_CHUNK_SIZE,
        }
    }
}
pub use cosmol_dock_utils::{DockResult, Pose};
struct State {
    complex: usize,
    conformation: usize,
    positions: Vec<Point>,
}
impl COSMol {
    fn rank_pocket_chunks<F>(
        &self,
        c: &PreparedDocking,
        index: &SpatialIndex,
        centers: &[Point],
        requested: usize,
        timings: &mut Timings,
        mut after_readback: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(std::ops::Range<usize>) -> Result<()>,
    {
        collect_pocket_scores(
            centers.len(),
            self.effective_pocket_chunk_size(requested),
            |range| {
                // The whole graph/forward/readback belongs to the retry scope.
                // All temporary handles and uncommitted scores drop on error.
                let g = graph::rank_centers(
                    &c.protein.nodes().graph,
                    index,
                    &centers[range.clone()],
                    8.0,
                );
                let scores = try_download(self.joint.rank(&g))?;
                after_readback(range)?;
                Ok(scores)
            },
            |error, attempted, limit| {
                self.recover_allocation_for(
                    error,
                    attempted,
                    limit,
                    timings,
                    &self.oom_pocket_limit,
                    "pocket candidate",
                )?;
                timings.pocket_oom_retries += 1;
                Ok(())
            },
        )
    }
    /// Validation-only: exercise the real retry boundary without reserving all
    /// free VRAM on a shared GPU. A callback may fail AFTER a real GPU readback.
    #[cfg(feature = "validation")]
    pub fn validate_pocket_rank_recovery<F>(
        &self,
        c: &PreparedDocking,
        centers: &[Point],
        requested: usize,
        timings: &mut Timings,
        after_readback: F,
    ) -> Result<Vec<f32>>
    where
        F: FnMut(std::ops::Range<usize>) -> Result<()>,
    {
        ensure!(
            requested > 0 && !centers.is_empty() && centers.iter().flatten().all(|v| v.is_finite()),
            "invalid pocket rank validation input"
        );
        let index = SpatialIndex::new(&c.protein.nodes().graph.positions, 8.0);
        self.rank_pocket_chunks(c, &index, centers, requested, timings, after_readback)
    }
    pub fn dock(
        &self,
        batch: &crate::DeviceBatch,
        options: &DockingOptions,
    ) -> Result<(Vec<DockResult>, Timings)> {
        let (states, timings) = self.initial_poses(batch, options)?;
        self.refine_and_rank(batch, options, states, timings)
    }

    #[cfg(feature = "validation")]
    /// Record initial poses in (conformation index, complex index) order.
    pub fn dock_record_initial(
        &self,
        batch: &crate::DeviceBatch,
        options: &DockingOptions,
    ) -> Result<(Vec<DockResult>, Timings, Vec<Vec<Point>>)> {
        let (states, timings) = self.initial_poses(batch, options)?;
        let initial = states.iter().map(|s| s.positions.clone()).collect();
        let (results, timings) = self.refine_and_rank(batch, options, states, timings)?;
        Ok((results, timings, initial))
    }
    #[cfg(feature = "validation")]
    /// Replay the complete inference with shared initial coordinates, isolating
    /// numeric changes from discontinuous pocket-center random sampling.
    pub fn dock_with_initial(
        &self,
        batch: &crate::DeviceBatch,
        options: &DockingOptions,
        initial: &[Vec<Point>],
    ) -> Result<(Vec<DockResult>, Timings)> {
        let (mut states, timings) = self.initial_poses(batch, options)?;
        ensure!(initial.len() == states.len(), "initial pose count mismatch");
        for (s, p) in states.iter_mut().zip(initial) {
            ensure!(
                p.len() == s.positions.len() && p.iter().flatten().all(|v| v.is_finite()),
                "invalid initial pose coordinates"
            );
            s.positions.clone_from(p);
        }

        self.refine_and_rank(batch, options, states, timings)
    }
    fn initial_poses(
        &self,
        batch: &crate::DeviceBatch,
        options: &DockingOptions,
    ) -> Result<(Vec<State>, Timings)> {
        ensure!(
            batch.gpu == self.gpu,
            "docking batch and model must use the same GPU"
        );
        let complexes = batch.samples();
        ensure!(
            !complexes.is_empty()
                && options.num_conformations > 0
                && options.steps > 0
                && options.pose_batch_size > 0
                && options.pocket_chunk_size > 0,
            "positive complex/conformation/step/batch counts required"
        );
        for c in complexes {
            c.validate()?;
        }
        let mut timings = Timings::default();
        let start = Instant::now();
        let mut pockets = Vec::new();
        for c in complexes {
            if let Some(center) = c.pocket_center {
                pockets.push((vec![center], vec![1.0]));
                continue;
            }
            eprintln!(
                "{}: blind pocket prediction ({} backbone nodes)",
                c.name,
                c.protein.nodes().backbone_positions.len()
            );
            let g = c.protein.backbone_graph();
            let vectors: Vec<Point> = try_download(self.joint.pocket(&g))?
                .chunks_exact(3)
                .map(|v| [v[0], v[1], v[2]])
                .collect();
            ensure!(
                vectors.len() == g.ligand_indices.len(),
                "pocket vector count mismatch"
            );
            let centers: Vec<_> = g
                .ligand_indices
                .iter()
                .zip(vectors)
                .map(|(&j, v)| {
                    let p = g.positions[j as usize];
                    [p[0] + v[0], p[1] + v[1], p[2] + v[2]]
                })
                .collect();
            ensure!(!centers.is_empty(), "{}: no CB pocket centers", c.name);
            let scores = self.rank_pocket_chunks(
                c,
                &SpatialIndex::new(&c.protein.nodes().graph.positions, 8.0),
                &centers,
                options.pocket_chunk_size,
                &mut timings,
                |_| Ok(()),
            )?;
            ensure!(
                scores.iter().all(|v| v.is_finite())
                    && centers.iter().flatten().all(|v| v.is_finite()),
                "{}: nonfinite pocket prediction",
                c.name
            );
            eprintln!("{}: {} candidate centers ranked", c.name, centers.len());
            pockets.push((centers, scores));
        }
        timings.pocket_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut batch_rng = StdRng::seed_from_u64(options.seed);
        let mut states = Vec::new();
        for (i, c) in complexes.iter().enumerate() {
            // Screening retains its batch stream. Queued docking tasks carry their own seed.
            let mut task_rng = c.seed.map(StdRng::seed_from_u64);
            let rng = task_rng.as_mut().unwrap_or(&mut batch_rng);
            let prior = c.ligand.prior();
            let (centers, scores) = &pockets[i];
            let mean_score = scores.iter().map(|s| s.max(0.0)).sum::<f32>() / scores.len() as f32;
            let mut weights: Vec<f32> = scores
                .iter()
                .map(|s| {
                    let w = (s.max(0.0) - mean_score) / (1.0 - mean_score + 1e-8);
                    if w.is_finite() { w.max(0.0) } else { 0.0 }
                })
                .collect();
            if weights.iter().sum::<f32>() <= 0.0 {
                weights.fill(1.0);
            }
            let total = weights.iter().sum::<f32>();
            for conformation in 0..options.num_conformations {
                let mut draw = rng.random::<f32>() * total;
                let mut selected = weights.len() - 1;
                for (j, w) in weights.iter().enumerate() {
                    draw -= w;
                    if draw < 0.0 {
                        selected = j;
                        break;
                    }
                }
                let center = centers[selected];
                let shift = [
                    rng.sample::<f32, _>(StandardNormal),
                    rng.sample::<f32, _>(StandardNormal),
                    rng.sample::<f32, _>(StandardNormal),
                ];
                let mut positions = if options.correct_prior_chirality {
                    prior.sample(&c.ligand.nodes().graph, rng)
                } else {
                    prior.sample_unconditioned(rng)
                };
                for p in &mut positions {
                    for k in 0..3 {
                        p[k] += center[k] + shift[k];
                    }
                }
                states.push(State {
                    complex: i,
                    conformation,
                    positions,
                });
            }
        }
        // Interleave complexes so bounded GPU chunks contain different complexes,
        // including when each complex itself requests 40 conformations.
        states.sort_by_key(|s| (s.conformation, s.complex));
        timings.prior_seconds = start.elapsed().as_secs_f64();
        Ok((states, timings))
    }

    fn graph_plan<'a>(
        &self,
        slot: &'a mut Option<crate::gpu_graph::GpuDockingGraph>,
        batch: &crate::DeviceBatch,
        chunk: &[State],
    ) -> Result<&'a mut crate::gpu_graph::GpuDockingGraph> {
        let ids: Vec<_> = chunk.iter().map(|s| s.complex).collect();
        match slot {
            Some(plan) => {
                plan.reconfigure(&ids)?;
                Ok(plan)
            }
            None => Ok(slot.insert(crate::gpu_graph::GpuDockingGraph::new(
                batch.graph().clone(),
                &ids,
                &self.device,
            )?)),
        }
    }

    fn refine_and_rank(
        &self,
        batch: &crate::DeviceBatch,
        options: &DockingOptions,
        mut states: Vec<State>,
        mut timings: Timings,
    ) -> Result<(Vec<DockResult>, Timings)> {
        let complexes = batch.samples();
        let ranker = self.ranker.as_ref().context(
            "docking requires a PoseRanker; this model was loaded for conformer generation only",
        )?;

        let start = Instant::now();
        let mut pose_limit = self.effective_pose_batch_size(options.pose_batch_size);
        let mut gpu_plan: Option<crate::gpu_graph::GpuDockingGraph> = None;
        let schedule: Vec<f32> = (0..=options.steps)
            .map(|i| (i as f32 / options.steps as f32 * std::f32::consts::FRAC_PI_2).cos())
            .rev()
            .collect();
        for step in 0..options.steps {
            let time = schedule[step];
            let dt = schedule[step + 1] - time;
            let tstep = Instant::now();
            let mut offset = 0;
            while offset < states.len() {
                let end = (offset + pose_limit).min(states.len());
                let chunk = &mut states[offset..end];
                // No state is mutated until the entire forward pass and readback
                // succeed. A failed slice can therefore be retried independently.
                let attempt = (|| -> Result<_> {
                    let gt = Instant::now();
                    let plan = self.graph_plan(&mut gpu_plan, batch, chunk)?;
                    let positions = chunk.iter().map(|s| s.positions.as_slice());
                    let graph = if self.precision.is_fp16() {
                        plan.build(positions, 8.0, 9999)?
                    } else {
                        plan.build_fp32(positions, 8.0, 9999)?
                    };
                    let ligand_ptr = plan.ligand_offsets.clone();
                    let nodes = graph.nodes;
                    let edges = graph.src.dims()[0];
                    timings.graph_seconds += gt.elapsed().as_secs_f64();
                    timings.max_batch_nodes = timings.max_batch_nodes.max(nodes);
                    timings.max_batch_edges = timings.max_batch_edges.max(edges);
                    let mt = Instant::now();
                    let n = *ligand_ptr.last().unwrap();
                    let count = chunk.len();
                    let output = self.joint.dock(graph, time);
                    // One readback fence for all small O(ligand atoms) step outputs.
                    let flat = Tensor::cat(
                        vec![
                            output.velocity.reshape([n * 3]),
                            output.axis.reshape([count * 3]),
                            output.theta.reshape([count]),
                            output.shift.reshape([count * 3]),
                        ],
                        0,
                    );
                    let values = try_download(flat)?;
                    ensure!(
                        values.iter().all(|v| v.is_finite()),
                        "nonfinite docking output at step {step}"
                    );
                    timings.model_seconds += mt.elapsed().as_secs_f64();
                    Ok((values, ligand_ptr, n, count))
                })();
                let (values, ligand_ptr, n, count) = match attempt {
                    Ok(v) => v,
                    Err(error) => {
                        // Drop graph handles before reclaiming failed workspaces.
                        gpu_plan = None;
                        self.recover_oom(error, chunk.len(), &mut pose_limit, &mut timings)?;
                        continue;
                    }
                };
                for (j, state) in chunk.iter_mut().enumerate() {
                    let begin = ligand_ptr[j];
                    let end = ligand_ptr[j + 1];
                    let center = mean(&state.positions);
                    let fraction = dt / (0.4 - time).max(0.01) * 1.5;
                    let rotation = if time > 0.4 {
                        identity()
                    } else {
                        let axis = [
                            values[n * 3 + j * 3],
                            values[n * 3 + j * 3 + 1],
                            values[n * 3 + j * 3 + 2],
                        ];
                        rotation_fraction(rodrigues(axis, values[n * 3 + count * 3 + j]), fraction)
                    };
                    let shift_offset = n * 3 + count * 4 + j * 3;
                    let shift = if time > 0.4 {
                        [0.0; 3]
                    } else {
                        [
                            values[shift_offset],
                            values[shift_offset + 1],
                            values[shift_offset + 2],
                        ]
                        .map(|v| v * dt / (0.4 - time).max(0.01) * 3.0 * 10.0)
                    };
                    let vscale = if time < 0.8 {
                        dt / (1.0 - time) * 2.5
                    } else {
                        1.0
                    };
                    for (p, i) in state.positions.iter_mut().zip(begin..end) {
                        let local = [
                            p[0] - center[0] + values[i * 3] * vscale,
                            p[1] - center[1] + values[i * 3 + 1] * vscale,
                            p[2] - center[2] + values[i * 3 + 2] * vscale,
                        ];
                        for k in 0..3 {
                            p[k] = local[0] * rotation[0][k]
                                + local[1] * rotation[1][k]
                                + local[2] * rotation[2][k]
                                + center[k]
                                + shift[k];
                        }
                    }
                }
                offset = end;
            }
            if step % 5 == 0 || step + 1 == options.steps {
                eprintln!(
                    "Dock step {}/{}, t={time:.4}, {:.3}s",
                    step + 1,
                    options.steps,
                    tstep.elapsed().as_secs_f64()
                );
            }
        }
        timings.docking_seconds = start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut all_scores = Vec::with_capacity(states.len());
        let mut offset = 0;
        while offset < states.len() {
            let end = (offset + pose_limit).min(states.len());
            let chunk = &states[offset..end];
            let attempt = (|| -> Result<Vec<f32>> {
                let scores = {
                    let plan = self.graph_plan(&mut gpu_plan, batch, chunk)?;
                    let graph =
                        plan.build_fp32(chunk.iter().map(|s| s.positions.as_slice()), 6.0, 999)?;
                    try_download(ranker.score(graph))?
                };
                ensure!(
                    scores.iter().all(|v| v.is_finite()),
                    "nonfinite pose scores"
                );
                Ok(scores)
            })();
            match attempt {
                Ok(scores) => {
                    all_scores.extend(scores);
                    offset = end;
                }
                Err(error) => {
                    gpu_plan = None;
                    self.recover_oom(error, chunk.len(), &mut pose_limit, &mut timings)?;
                }
            }
        }
        let mut results: Vec<_> = complexes
            .iter()
            .map(|c| DockResult {
                name: c.name.clone(),
                poses: Vec::with_capacity(options.num_conformations),
            })
            .collect();
        for (s, mut score) in states.into_iter().zip(all_scores) {
            if options.chirality_penalty {
                let ligand = &complexes[s.complex].ligand;
                let loss = scoring_chirality_loss(&s.positions, &ligand.nodes().graph.centers);
                score = crate::scoring::apply_chirality_penalty(score, loss);
            }
            results[s.complex].poses.push(Pose {
                conformation_index: s.conformation,
                coordinates: s.positions,
                score,
            });
        }
        for r in &mut results {
            r.poses.sort_by(|a, b| b.score.total_cmp(&a.score));
        }
        timings.scoring_seconds = start.elapsed().as_secs_f64();
        self.device.sync()?;
        Ok((results, timings))
    }
}
/// Commit only fully read, finite chunks. Retry the failed suffix, never a
/// prefix already appended to the result. Recovery must reduce the actual size.
fn collect_pocket_scores<F, R>(
    count: usize,
    mut limit: usize,
    mut evaluate: F,
    mut recover: R,
) -> Result<Vec<f32>>
where
    F: FnMut(std::ops::Range<usize>) -> Result<Vec<f32>>,
    R: FnMut(anyhow::Error, usize, &mut usize) -> Result<()>,
{
    ensure!(limit > 0, "positive pocket chunk size required");
    let mut scores = Vec::with_capacity(count);
    while scores.len() < count {
        let begin = scores.len();
        let end = begin + limit.min(count - begin);
        let attempted = end - begin;
        match evaluate(begin..end) {
            Ok(values) => {
                ensure!(
                    values.len() == attempted && values.iter().all(|v| v.is_finite()),
                    "invalid pocket candidate scores"
                );
                scores.extend(values);
            }
            Err(error) => {
                recover(error, attempted, &mut limit)?;
                ensure!(
                    limit > 0 && limit < attempted,
                    "pocket OOM recovery must reduce the attempted batch"
                );
            }
        }
    }
    Ok(scores)
}
fn identity() -> [[f32; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
}
fn rodrigues(axis: Point, theta: f32) -> [[f32; 3]; 3] {
    let norm = dot(axis, axis).sqrt() + 1e-8;
    let a = axis.map(|v| v / norm);
    let k = [[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]];
    let mut r = identity();
    for i in 0..3 {
        for j in 0..3 {
            let kk = (0..3).map(|l| k[i][l] * k[l][j]).sum::<f32>();
            r[i][j] += theta.sin() * k[i][j] + (1.0 - theta.cos()) * kk;
        }
    }
    r
}
fn rotation_fraction(r: [[f32; 3]; 3], fraction: f32) -> [[f32; 3]; 3] {
    let angle = ((r[0][0] + r[1][1] + r[2][2] - 1.0) * 0.5)
        .clamp(-1.0, 1.0)
        .acos();
    if angle.abs() < 1e-6 {
        return identity();
    }
    let sin = angle.sin();
    let denom = if sin.abs() < 1e-8 { 2.0 } else { 2.0 * sin };
    let a = [
        (r[2][1] - r[1][2]) / denom,
        (r[0][2] - r[2][0]) / denom,
        (r[1][0] - r[0][1]) / denom,
    ];
    rodrigues(a, angle * fraction)
}

#[cfg(test)]
mod oom_tests {
    use super::*;
    use crate::model::is_out_of_memory;
    #[test]
    fn pocket_default_and_timing_accumulation() {
        assert_eq!(DockingOptions::default().pocket_chunk_size, 256);
        let mut total = Timings::default();
        let part = Timings {
            pocket_oom_retries: 2,
            oom_retries: 3,
            ..Timings::default()
        };
        total.accumulate(&part);
        assert_eq!(total.pocket_oom_retries, 2);
        assert_eq!(total.oom_retries, 3);
    }
    #[test]
    fn pocket_retry_preserves_prefix_and_reduces_actual_tail() {
        let mut attempts = vec![];
        let mut reductions = vec![];
        let result = collect_pocket_scores(
            23,
            16,
            |r| {
                attempts.push((r.start, r.end));
                if r.start >= 16 && r.len() > 3 {
                    anyhow::bail!("out of device memory");
                }
                Ok(r.map(|i| i as f32).collect())
            },
            |e, n, limit| {
                assert!(is_out_of_memory(&e));
                *limit = n / 2;
                reductions.push((n, *limit));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(result, (0..23).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(reductions, vec![(7, 3)]);
        assert_eq!(
            attempts,
            vec![(0, 16), (16, 23), (16, 19), (19, 22), (22, 23)]
        );
    }
    #[test]
    fn pocket_fatal_and_invalid_outputs_are_not_retried() {
        let mut calls = 0;
        let error = collect_pocket_scores(
            4,
            4,
            |_| {
                calls += 1;
                anyhow::bail!("CUDA_ERROR_ILLEGAL_ADDRESS");
            },
            |e, _, _| Err(e),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("ILLEGAL_ADDRESS"));
        assert_eq!(calls, 1);
        for v in [vec![0.0], vec![f32::NAN; 4]] {
            assert!(
                collect_pocket_scores(
                    4,
                    4,
                    |_| Ok(v.clone()),
                    |_, _, _| panic!("must not retry invalid scores")
                )
                .is_err()
            );
        }
    }
    #[test]
    fn pocket_retry_terminates_at_one_and_rejects_no_progress() {
        let mut sizes = vec![];
        let error = collect_pocket_scores(
            8,
            8,
            |r| {
                sizes.push(r.len());
                anyhow::bail!("out of device memory");
            },
            |e, n, l| {
                if n == 1 {
                    return Err(e);
                }
                *l = n / 2;
                Ok(())
            },
        )
        .unwrap_err();
        assert!(is_out_of_memory(&error));
        assert_eq!(sizes, vec![8, 4, 2, 1]);
        assert!(
            collect_pocket_scores(
                8,
                8,
                |_| anyhow::bail!("out of device memory"),
                |_, _, _| Ok(())
            )
            .is_err()
        );
    }
    #[test]
    fn only_allocation_errors_are_retryable() {
        for reason in [
            "out of device memory allocating 1024 bytes",
            "CUDA_ERROR_OUT_OF_MEMORY",
            "can't allocate buffer of size: 123",
        ] {
            assert!(is_out_of_memory(
                &anyhow::anyhow!(reason).context("GPU graph counts")
            ));
        }
        for reason in [
            "illegal address",
            "CUDA device poisoned: out of device memory",
            "compilation failed",
            "invalid input",
            "launch failed",
        ] {
            assert!(!is_out_of_memory(&anyhow::anyhow!(reason)));
        }
    }
}
