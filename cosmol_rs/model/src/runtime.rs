//! Autoregressive docking orchestration.
use crate::network::{JointModel, PoseRanker, try_download};
use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, Tensor};
use cosmol_dock_utils::{
    graph::{self, Graph, SpatialIndex},
    prior::{HarmonicPrior, scoring_chirality_loss},
    *,
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{path::Path, time::Instant};

pub const DEFAULT_POCKET_CHUNK_SIZE: usize = 256;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Options {
    pub num_conformations: usize,
    pub steps: usize,
    pub pose_batch_size: usize,
    pub seed: u64,
    pub pocket_chunk_size: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            num_conformations: 40,
            steps: 50,
            pose_batch_size: 40,
            seed: 42,
            pocket_chunk_size: DEFAULT_POCKET_CHUNK_SIZE,
        }
    }
}
pub use cosmol_dock_utils::{DockResult, Pose};
#[derive(Debug, Serialize, Deserialize, Default)]
pub struct Timings {
    #[serde(default)]
    pub pocket_oom_retries: usize,
    #[serde(default)]
    pub oom_retries: usize,
    #[serde(default)]
    pub oom_recovery_seconds: f64,
    #[serde(default)]
    pub conformation_seconds: f64,
    #[serde(default)]
    pub conformation_oom_retries: usize,
    pub cuda_graph_replays: usize,
    pub cuda_graph_captures: usize,
    pub pocket_seconds: f64,
    pub prior_seconds: f64,
    pub docking_seconds: f64,
    pub scoring_seconds: f64,
    pub graph_seconds: f64,
    pub model_seconds: f64,
    pub max_batch_nodes: usize,
    pub max_batch_edges: usize,
}
impl Timings {
    pub fn accumulate(&mut self, t: &Self) {
        self.pocket_oom_retries += t.pocket_oom_retries;
        self.conformation_seconds += t.conformation_seconds;
        self.conformation_oom_retries += t.conformation_oom_retries;
        self.oom_retries += t.oom_retries;
        self.oom_recovery_seconds += t.oom_recovery_seconds;
        self.cuda_graph_replays += t.cuda_graph_replays;
        self.cuda_graph_captures += t.cuda_graph_captures;
        self.pocket_seconds += t.pocket_seconds;
        self.prior_seconds += t.prior_seconds;
        self.docking_seconds += t.docking_seconds;
        self.scoring_seconds += t.scoring_seconds;
        self.graph_seconds += t.graph_seconds;
        self.model_seconds += t.model_seconds;
        self.max_batch_nodes = self.max_batch_nodes.max(t.max_batch_nodes);
        self.max_batch_edges = self.max_batch_edges.max(t.max_batch_edges);
    }
}
/// Independent scoring precision; docking/pocket precision is unchanged.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RankerPrecision {
    Fp16,
    Fp32,
    Fp32Strict,
}
impl std::str::FromStr for RankerPrecision {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "fp16" => Ok(Self::Fp16),
            "fp32" => Ok(Self::Fp32),
            "fp32-strict" => Ok(Self::Fp32Strict),
            _ => anyhow::bail!("score precision must be fp16, fp32 or fp32-strict"),
        }
    }
}
pub struct Runtime {
    pocket_reference: Option<JointModel>,
    pocket_half: Option<JointModel>,
    pocket_precision: std::sync::atomic::AtomicU8,
    pub(crate) joint: JointModel,
    ranker: Option<PoseRanker>,
    pub(crate) device: Device,
    replays: std::sync::Mutex<Vec<crate::replay::DockReplay>>,
    use_replay: bool,
    pub(crate) gpu: usize,
    pub(crate) pure: bool,
    graph_mode: std::sync::atomic::AtomicU8,
    oom_pose_limit: std::sync::atomic::AtomicUsize,
    oom_pocket_limit: std::sync::atomic::AtomicUsize,
    pub(crate) conf_pose_limit: std::sync::atomic::AtomicUsize,
}
struct State {
    complex: usize,
    conformation: usize,
    positions: Vec<Point>,
}
impl Runtime {
    /// Configure before inference. Both strict stages share one original-weight
    /// FP32 model; docking precision and the final pose ranker stay unchanged.
    pub fn configure_pocket_precision(
        &mut self,
        checkpoint: &Path,
        precision: crate::pocket_precision::PocketPrecisions,
    ) -> Result<()> {
        use crate::pocket_precision::PocketPrecision;
        let fp32 = if precision.needs_fp32() {
            Some(JointModel::load_strict_pocket(checkpoint, &self.device)?)
        } else {
            None
        };
        let needs_half =
            precision.predict == PocketPrecision::Fp16 || precision.score == PocketPrecision::Fp16;
        let half = if needs_half && !self.joint.is_pure_fp16() {
            Some(JointModel::load_mode(checkpoint, &self.device, true, true)?)
        } else {
            None
        };
        self.device
            .sync()
            .context("pocket precision weight upload")?;
        self.pocket_reference = fp32;
        self.pocket_half = half;
        self.pocket_precision
            .store(precision.bits(), std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    pub fn pocket_protocol(&self) -> serde_json::Value {
        let bits = self
            .pocket_precision
            .load(std::sync::atomic::Ordering::Relaxed);
        let base = if self.pocket_half.is_some() || self.joint.is_pure_fp16() {
            "fp16"
        } else {
            "inherited-joint"
        };
        serde_json::json!({"predict":if bits & 1 != 0 { "fp32-strict" } else { base }, "score":if bits & 2 != 0 { "fp32-strict" } else { base }})
    }
    #[cfg(feature = "validation")]
    pub fn prepare_pocket_precision_benchmark(&mut self, checkpoint: &Path) -> Result<()> {
        self.pocket_reference = Some(JointModel::load_strict_pocket(checkpoint, &self.device)?);
        self.device.sync().context("FP32 pocket weight upload")
    }
    /// Diagnostic-only; change between completed requests. Bit 0: predictor;
    /// bit 1: candidate ranker. Docking and final pose ranker never change.
    #[cfg(feature = "validation")]
    pub fn set_benchmark_pocket_precision(&self, mode: u8) {
        assert!(mode < 4 && (mode == 0 || self.pocket_reference.is_some()));
        self.pocket_precision
            .store(mode, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(feature = "validation")]
    pub fn benchmark_pocket_forward(&self, graph: &Graph, predictor: bool) -> Tensor<2> {
        if predictor {
            self.pocket_model(true).pocket(graph)
        } else {
            self.pocket_model(false).rank(graph)
        }
    }
    /// Raw, undecoded ranker values for fixed-graph regression comparisons.
    #[cfg(feature = "validation")]
    pub fn benchmark_ranker_raw(&self, graph: &Graph) -> Tensor<2> {
        self.ranker
            .as_ref()
            .expect("ranker not loaded")
            .raw_score(graph)
    }
    fn pocket_model(&self, predictor: bool) -> &JointModel {
        if self
            .pocket_precision
            .load(std::sync::atomic::Ordering::Relaxed)
            & (if predictor { 1 } else { 2 })
            != 0
        {
            return self
                .pocket_reference
                .as_ref()
                .expect("prepare FP32 pocket model first");
        }
        self.pocket_half.as_ref().unwrap_or(&self.joint)
    }

    /// Load only the scoring model; preserve Joint weights, precision and GPU graph.
    /// Full precision requires the original FP32 .ckpt, not an FP16 Burnpack.
    pub fn configure_ranker_precision(
        &mut self,
        checkpoint: &Path,
        precision: RankerPrecision,
    ) -> Result<()> {
        let half = matches!(precision, RankerPrecision::Fp16);
        ensure!(
            half || checkpoint.extension().is_some_and(|v| v == "ckpt"),
            "FP32 scoring requires an original .ckpt checkpoint"
        );
        let mut model = PoseRanker::load_mode_with_encoding(
            checkpoint,
            &self.device,
            half,
            half,
            self.ranker
                .as_ref()
                .context("ranker not loaded")?
                .target_encoding,
        )?;
        model.strict_fp32 = matches!(precision, RankerPrecision::Fp32Strict);
        self.device
            .sync()
            .context("ranker precision weight upload")?;
        self.ranker = Some(model);
        Ok(())
    }
    /// Configure from the same model output config used by official inference.
    pub fn set_ranker_target_encoding(&mut self, encoding: crate::scoring::TargetEncoding) {
        self.ranker
            .as_mut()
            .expect("ranker not loaded")
            .target_encoding = encoding;
    }
    pub fn scoring_protocol(&self) -> serde_json::Value {
        let Some(ranker) = self.ranker.as_ref() else {
            return serde_json::Value::Null;
        };
        let mut protocol = ranker.target_encoding.protocol();
        protocol["precision"] = serde_json::json!(if ranker.strict_fp32 {
            "fp32-strict"
        } else if ranker.uses_half_storage() {
            "fp16"
        } else if ranker.half {
            "mixed"
        } else {
            "fp32-default"
        });
        protocol
    }
    pub fn load(joint: &Path, score: &Path, gpu: usize, half: bool) -> Result<Self> {
        Self::load_precision(joint, score, gpu, half, false)
    }
    pub fn load_precision(
        joint: &Path,
        score: &Path,
        gpu: usize,
        half: bool,
        pure: bool,
    ) -> Result<Self> {
        Self::load_precision_with_ranker(joint, score, gpu, half, pure, None)
    }
    /// Load each model once, with independent docking and scoring precision.
    /// None preserves the legacy API's inherited scoring precision.
    pub fn load_precision_with_ranker(
        joint: &Path,
        score: &Path,
        gpu: usize,
        half: bool,
        pure: bool,
        score_precision: Option<RankerPrecision>,
    ) -> Result<Self> {
        Self::load_models(joint, Some(score), gpu, half, pure, score_precision)
    }
    /// Standalone free conformers use the Joint model and its conformation head.
    /// No PoseRanker checkpoint or extra pocket model is read.
    pub fn load_conformations(joint: &Path, gpu: usize, half: bool, pure: bool) -> Result<Self> {
        let mut runtime = Self::load_models(joint, None, gpu, half, pure, None)?;
        runtime.use_replay = false;
        runtime.enable_conformations(joint, half)?;
        Ok(runtime)
    }
    fn load_models(
        joint: &Path,
        score: Option<&Path>,
        gpu: usize,
        half: bool,
        pure: bool,
        score_precision: Option<RankerPrecision>,
    ) -> Result<Self> {
        let startup = Instant::now();
        let startup_profile = std::env::var_os("COSMOL_STARTUP_PROFILE").is_some();
        crate::initialize();
        if startup_profile {
            eprintln!("Startup config: {:.6}s", startup.elapsed().as_secs_f64());
        }
        let init = Instant::now();
        let device = Device::cuda(gpu);
        let client = cubecl::Device::Cuda(cubecl::device::CudaDevice::new(gpu)).client();
        if startup_profile {
            eprintln!("Startup CUDA client: {:.6}s", init.elapsed().as_secs_f64());
        }
        eprintln!(
            "CUDA plan: compiler={}, shared/block={} KiB, edge tile={}, async copy supported={}, selected={}",
            if cfg!(feature = "cuda-cpp") {
                "NVRTC"
            } else {
                "LLVM"
            },
            client.properties().hardware.max_shared_memory_size / 1024,
            crate::fused::edge_tile_rows(&client),
            client.properties().features.copy_async,
            crate::fused::packed::pipeline_for(&client)
        );
        eprintln!(
            "Fusion={}, MMA K={}, dense edge rows={}, edge variant={}",
            crate::fused::mode().as_str(),
            crate::fused::native::tile_k(&client),
            crate::fused::tiled::configured_rows(&client),
            crate::fused::tiled::configured_variant()
        );
        let t = Instant::now();
        let joint = JointModel::load_mode(joint, &device, half, pure)?;
        if startup_profile {
            eprintln!("Startup joint weights: {:.6}s", t.elapsed().as_secs_f64());
        }
        let score_start = Instant::now();
        let ranker = score
            .map(|score| -> Result<PoseRanker> {
                Ok(match score_precision {
                    Some(RankerPrecision::Fp32 | RankerPrecision::Fp32Strict) => {
                        ensure!(
                            score.extension().is_some_and(|v| v == "ckpt"),
                            "FP32 scoring requires an original .ckpt checkpoint"
                        );
                        PoseRanker::load_fp32(
                            score,
                            &device,
                            Default::default(),
                            matches!(score_precision, Some(RankerPrecision::Fp32Strict)),
                        )?
                    }
                    Some(RankerPrecision::Fp16) => {
                        PoseRanker::load_mode(score, &device, true, true)?
                    }
                    None => PoseRanker::load_mode(score, &device, half, pure)?,
                })
            })
            .transpose()?;
        if startup_profile && ranker.is_some() {
            eprintln!(
                "Startup ranker weights: {:.6}s",
                score_start.elapsed().as_secs_f64()
            );
        }
        let sync_start = Instant::now();
        device.sync().context("GPU weight upload failed")?;
        if startup_profile {
            eprintln!(
                "Startup upload sync: {:.6}s",
                sync_start.elapsed().as_secs_f64()
            );
        }
        eprintln!(
            "Models loaded once in {:.3}s on GPU {gpu}",
            t.elapsed().as_secs_f64()
        );
        Ok(Self {
            pocket_reference: None,
            pocket_half: None,
            pocket_precision: std::sync::atomic::AtomicU8::new(0),
            joint,
            ranker,
            gpu,
            pure,
            graph_mode: std::sync::atomic::AtomicU8::new(0),
            oom_pose_limit: std::sync::atomic::AtomicUsize::new(usize::MAX),
            oom_pocket_limit: std::sync::atomic::AtomicUsize::new(usize::MAX),
            conf_pose_limit: std::sync::atomic::AtomicUsize::new(usize::MAX),
            device,
            replays: std::sync::Mutex::new(vec![]),
            use_replay: pure && std::env::var("COSMOL_DOCK_REPLAY").as_deref() == Ok("1"),
        })
    }
    pub fn enable_conformations(&mut self, checkpoint: &Path, half: bool) -> Result<()> {
        self.joint.enable_conformations(checkpoint, half)?;
        self.device.sync().context("conformation weight upload")
    }
    /// Total device capacity; this does not subtract other processes' allocations.
    pub fn total_device_memory(&self) -> Option<u64> {
        cubecl::Device::Cuda(cubecl::device::CudaDevice::new(self.gpu))
            .client()
            .properties()
            .memory
            .max_memory()
    }
    /// Allocator reservations and high-water marks for the device. This is a
    /// snapshot, not an additional inference or a driver memory reset.
    pub fn memory_report(&self) -> cubecl::MemoryReport {
        cubecl::Device::Cuda(cubecl::device::CudaDevice::new(self.gpu))
            .client()
            .memory_report(cubecl::MemoryScope::Device)
    }
    /// Learned ceiling persists across requests handled by this resident model.
    pub fn effective_pose_batch_size(&self, requested: usize) -> usize {
        requested.min(
            self.oom_pose_limit
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }
    /// Independent learned ceiling for blind-pocket candidate scoring.
    pub fn effective_pocket_chunk_size(&self, requested: usize) -> usize {
        requested.min(
            self.oom_pocket_limit
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }
    pub fn learned_pocket_chunk_limit(&self) -> Option<usize> {
        let n = self
            .oom_pocket_limit
            .load(std::sync::atomic::Ordering::Relaxed);
        (n < usize::MAX).then_some(n)
    }
    /// Release unused allocator pages, keeping model weights and the CUDA context.
    pub fn memory_cleanup(&self) -> Result<()> {
        cubecl::Device::Cuda(cubecl::device::CudaDevice::new(self.gpu))
            .client()
            .memory_cleanup()
            .context("release unused CUDA allocations")
    }
    fn recover_oom(
        &self,
        error: anyhow::Error,
        attempted: usize,
        limit: &mut usize,
        timings: &mut Timings,
    ) -> Result<()> {
        self.recover_allocation(error, attempted, limit, timings, &self.oom_pose_limit)
    }
    pub(crate) fn recover_allocation(
        &self,
        error: anyhow::Error,
        attempted: usize,
        limit: &mut usize,
        timings: &mut Timings,
        ceiling: &std::sync::atomic::AtomicUsize,
    ) -> Result<()> {
        self.recover_allocation_for(error, attempted, limit, timings, ceiling, "pose")
    }
    fn recover_allocation_for(
        &self,
        error: anyhow::Error,
        attempted: usize,
        limit: &mut usize,
        timings: &mut Timings,
        ceiling: &std::sync::atomic::AtomicUsize,
        unit: &str,
    ) -> Result<()> {
        // CubeCL's asynchronous allocation path can lose the original OOM
        // when a later resource lookup reports an uninitialized allocation.
        // Retry this specific allocation failure too, bounded by batch size 1.
        // All other invalid handles and device faults remain fatal.
        let reason = format!("{error:#}");
        if is_device_fault(&reason.to_ascii_lowercase()) {
            return Err(error);
        }
        let uninitialized_allocation = reason.contains("Memory location was never initialized");
        if !is_out_of_memory(&error) && !uninitialized_allocation {
            return Err(error);
        }
        // Captured graphs own persistent workspaces; drop them before reclaiming.
        self.replays
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA graph cache poisoned"))?
            .clear();
        let start = Instant::now();
        self.memory_cleanup().context("CUDA OOM cleanup failed")?;
        ensure!(
            attempted > 1,
            "out of device memory even with one {unit}; free device memory or use a smaller model: {error:#}"
        );
        *limit = (attempted / 2).max(1);
        ceiling.fetch_min(*limit, std::sync::atomic::Ordering::Relaxed);
        timings.oom_retries += 1;
        timings.oom_recovery_seconds += start.elapsed().as_secs_f64();
        eprintln!(
            "CUDA OOM: {unit} batch {attempted} -> {}; retrying unfinished items ({error:#})",
            *limit
        );
        Ok(())
    }
    fn rank_pocket_chunks<F>(
        &self,
        c: &PreparedComplex,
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
                let g = graph::rank_centers(&c.protein.graph, index, &centers[range.clone()], 8.0);
                let scores = try_download(self.pocket_model(false).rank(&g))?;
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
        c: &PreparedComplex,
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
        let index = SpatialIndex::new(&c.protein.graph.positions, 8.0);
        self.rank_pocket_chunks(c, &index, centers, requested, timings, after_readback)
    }
    /// GPU graph construction is enabled by default for pure FP16. Set
    /// COSMOL_GPU_GRAPH=0 to compare against the CPU implementation.
    pub fn gpu_graph_enabled(&self) -> bool {
        self.pure
            && !self.use_replay
            && match self.graph_mode.load(std::sync::atomic::Ordering::Relaxed) {
                1 => false,
                2 => true,
                _ => std::env::var("COSMOL_GPU_GRAPH").as_deref() != Ok("0"),
            }
    }
    #[cfg(feature = "validation")]
    pub fn set_benchmark_gpu_graph(&self, enabled: bool) {
        self.graph_mode.store(
            if enabled { 2 } else { 1 },
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    pub fn infer(
        &self,
        complexes: &[PreparedComplex],
        options: &Options,
    ) -> Result<(Vec<DockResult>, Timings)> {
        self.infer_impl(complexes, options, None, None)
    }
    /// Record initial poses in (conformation index, complex index) order.
    pub fn infer_record_initial(
        &self,
        complexes: &[PreparedComplex],
        options: &Options,
    ) -> Result<(Vec<DockResult>, Timings, Vec<Vec<Point>>)> {
        let mut initial = vec![];
        let (r, t) = self.infer_impl(complexes, options, None, Some(&mut initial))?;
        Ok((r, t, initial))
    }
    /// Replay the complete inference with shared initial coordinates, isolating
    /// numeric changes from discontinuous pocket-center random sampling.
    pub fn infer_with_initial(
        &self,
        complexes: &[PreparedComplex],
        options: &Options,
        initial: &[Vec<Point>],
    ) -> Result<(Vec<DockResult>, Timings)> {
        self.infer_impl(complexes, options, Some(initial), None)
    }
    fn infer_impl(
        &self,
        complexes: &[PreparedComplex],
        options: &Options,
        initial: Option<&[Vec<Point>]>,
        record: Option<&mut Vec<Vec<Point>>>,
    ) -> Result<(Vec<DockResult>, Timings)> {
        let ranker = self
            .ranker
            .as_ref()
            .context("docking requires a PoseRanker; this runtime only loads conformations")?;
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
        // The GPU path preserves the CPU's 999-neighbor ligand rule for
        // ligands up to 1000 atoms. Larger inputs retain the CPU implementation.
        let gpu_graph = self.gpu_graph_enabled()
            && complexes
                .iter()
                .all(|c| c.ligand.graph.elements.len() <= 1000);
        let mut timings = Timings::default();
        let start = Instant::now();
        let spatial: Vec<_> = complexes
            .iter()
            .map(|c| {
                (!gpu_graph || c.pocket_center.is_none())
                    .then(|| SpatialIndex::new(&c.protein.graph.positions, 8.0))
            })
            .collect();
        let builders: Vec<_> = complexes
            .iter()
            .map(|c| {
                (!gpu_graph).then(|| {
                    docking_graph::DockingGraphBuilder::new(&c.ligand.graph, &c.protein.graph)
                })
            })
            .collect();
        let mut pockets = Vec::new();
        for (i, c) in complexes.iter().enumerate() {
            if let Some(center) = c.pocket_center {
                pockets.push((vec![center], vec![1.0]));
                continue;
            }
            eprintln!(
                "{}: blind pocket prediction ({} backbone nodes)",
                c.name,
                c.protein.backbone_positions.len()
            );
            let g = graph::backbone(&c.protein, 8.0);
            let vectors: Vec<Point> = try_download(self.pocket_model(true).pocket(&g))?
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
                spatial[i].as_ref().unwrap(),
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
        let mut rng = StdRng::seed_from_u64(options.seed);
        let mut states = Vec::new();
        for (i, c) in complexes.iter().enumerate() {
            let prior = HarmonicPrior::new(&c.ligand.graph);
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
                let mut positions = prior.sample(&c.ligand.graph, &mut rng);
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
        if let Some(initial) = initial {
            ensure!(initial.len() == states.len(), "initial pose count mismatch");
            for (s, p) in states.iter_mut().zip(initial) {
                ensure!(
                    p.len() == s.positions.len() && p.iter().flatten().all(|v| v.is_finite()),
                    "invalid initial pose coordinates"
                );
                s.positions.clone_from(p);
            }
        }
        if let Some(record) = record {
            record.extend(states.iter().map(|s| s.positions.clone()));
        }
        timings.prior_seconds = start.elapsed().as_secs_f64();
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
                    let mut uploaded = None;
                    let mut cpu_batch = None;
                    let (ligand_ptr, nodes, edges) = if gpu_graph {
                        let ids: Vec<_> = chunk.iter().map(|s| s.complex).collect();
                        if gpu_plan.is_none() {
                            gpu_plan = Some(crate::gpu_graph::GpuDockingGraph::new(
                                crate::gpu_graph::StaticGraphData::new(complexes, self.gpu)?,
                                &ids,
                                &self.device,
                            )?);
                        }
                        let plan = gpu_plan.as_mut().unwrap();
                        plan.reconfigure(&ids)?;
                        let g =
                            plan.build(chunk.iter().map(|s| s.positions.as_slice()), 8.0, 9999)?;
                        let counts = (plan.ligand_offsets.clone(), g.nodes, g.src.dims()[0]);
                        uploaded = Some(g);
                        counts
                    } else {
                        let gs: Vec<_> = chunk
                            .par_iter()
                            .map(|s| {
                                builders[s.complex].as_ref().unwrap().build(
                                    spatial[s.complex].as_ref().unwrap(),
                                    &s.positions,
                                    8.0,
                                    9999,
                                )
                            })
                            .collect();
                        let batch = Graph::batch(&gs);
                        let counts = (
                            batch.ligand_ptr.clone(),
                            batch.elements.len(),
                            batch.src.len(),
                        );
                        cpu_batch = Some(batch);
                        counts
                    };
                    timings.graph_seconds += gt.elapsed().as_secs_f64();
                    timings.max_batch_nodes = timings.max_batch_nodes.max(nodes);
                    timings.max_batch_edges = timings.max_batch_edges.max(edges);
                    let mt = Instant::now();
                    let n = *ligand_ptr.last().unwrap();
                    let count = chunk.len();
                    let values = if self.use_replay {
                        let batch = cpu_batch.as_ref().unwrap();
                        let mut plans = self
                            .replays
                            .lock()
                            .map_err(|_| anyhow::anyhow!("CUDA graph cache poisoned"))?;
                        let index = if let Some(i) = plans.iter().position(|p| p.fits(&batch)) {
                            i
                        } else {
                            if plans.len() >= 2 {
                                plans.remove(0);
                            }
                            let plan = crate::replay::DockReplay::new(
                                &self.joint,
                                &batch,
                                time,
                                &self.device,
                            )?;
                            eprintln!(
                                "Captured docking CUDA graph: {} nodes, {} edges",
                                plan.nodes, plan.edges
                            );
                            plans.push(plan);
                            timings.cuda_graph_captures += 1;
                            plans.len() - 1
                        };
                        timings.cuda_graph_replays += 1;
                        plans[index].run(&batch, time)?
                    } else {
                        let output = match uploaded {
                            Some(g) => self.joint.dock_gpu(g, time),
                            None => self.joint.dock(cpu_batch.as_ref().unwrap(), time),
                        };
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
                        try_download(flat)?
                    };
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
                let scores = if gpu_graph {
                    let ids: Vec<_> = chunk.iter().map(|s| s.complex).collect();
                    if gpu_plan.is_none() {
                        gpu_plan = Some(crate::gpu_graph::GpuDockingGraph::new(
                            crate::gpu_graph::StaticGraphData::new(complexes, self.gpu)?,
                            &ids,
                            &self.device,
                        )?);
                    }
                    let plan = gpu_plan.as_mut().unwrap();
                    plan.reconfigure(&ids)?;
                    let graph = if ranker.uses_half_storage() {
                        plan.build(chunk.iter().map(|s| s.positions.as_slice()), 6.0, 999)?
                    } else {
                        plan.build_fp32(chunk.iter().map(|s| s.positions.as_slice()), 6.0, 999)?
                    };
                    try_download(ranker.score_uploaded(graph))?
                } else {
                    let graphs: Vec<_> = chunk
                        .par_iter()
                        .map(|s| {
                            builders[s.complex].as_ref().unwrap().build(
                                spatial[s.complex].as_ref().unwrap(),
                                &s.positions,
                                6.0,
                                999,
                            )
                        })
                        .collect();
                    try_download(ranker.score(&Graph::batch(&graphs)))?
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
        for (s, score) in states.into_iter().zip(all_scores) {
            let ligand = &complexes[s.complex].ligand;
            let score = crate::scoring::apply_chirality_penalty(
                score,
                scoring_chirality_loss(&s.positions, &ligand.graph.centers),
            );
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

/// Burn currently preserves CUDA allocation error reasons as text. Only recognized
/// allocation failures are retryable; illegal accesses and poisoned devices are not.
pub fn is_out_of_memory(error: &anyhow::Error) -> bool {
    let text = format!("{error:#}").to_ascii_lowercase();
    if is_device_fault(&text) {
        return false;
    }
    [
        "out of device memory",
        "cuda_error_out_of_memory",
        "out-of-memory error happened during launch",
        "can't allocate buffer of size:",
    ]
    .iter()
    .any(|s| text.contains(s))
}
fn is_device_fault(text: &str) -> bool {
    [
        "poison",
        "illegal",
        "misaligned",
        "device-side assert",
        "launch failed",
    ]
    .iter()
    .any(|s| text.contains(s))
}
#[cfg(test)]
mod oom_tests {
    use super::*;
    #[test]
    fn pocket_default_and_timing_accumulation() {
        assert_eq!(Options::default().pocket_chunk_size, 256);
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
