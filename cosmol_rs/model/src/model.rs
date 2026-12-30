//! COSMol weights and per-device inference state.
use crate::{
    network::{JointModel, PoseRanker},
    scoring::TargetEncoding,
    weights::{NamedTensors, WeightSource, Weights},
};
use anyhow::{Context, Result, bail, ensure};
use burn::tensor::Device;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicUsize,
    time::Instant,
};

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Precision {
    #[default]
    Fp16,
    Fp32,
}

impl Precision {
    pub(crate) fn is_fp16(self) -> bool {
        matches!(self, Self::Fp16)
    }
    pub fn pocket_protocol(self) -> serde_json::Value {
        let mode = if self.is_fp16() {
            "fp16"
        } else {
            "fp32-strict"
        };
        serde_json::json!({"predict": mode, "score": mode})
    }
}
impl std::str::FromStr for Precision {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "fp16" => Ok(Self::Fp16),
            "float32" | "fp32" => Ok(Self::Fp32),
            _ => bail!("precision must be fp16 or fp32"),
        }
    }
}

/// Checkpoint paths and inference settings.
/// Loading never enables GPU compilation. Opt in separately before loading.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub joint: PathBuf,
    /// None loads only Joint and its conformation head.
    pub ranker: Option<PathBuf>,
    pub precision: Precision,
    pub target_encoding: TargetEncoding,
}
fn validate_encoding(encoding: TargetEncoding) -> Result<()> {
    ensure!(
        encoding.target_scale.is_finite()
            && encoding.target_scale > 0.0
            && encoding.target_offset.is_finite(),
        "invalid ranker target encoding"
    );
    Ok(())
}

impl ModelConfig {
    pub fn docking(joint: impl Into<PathBuf>, ranker: impl Into<PathBuf>) -> Self {
        Self {
            ranker: Some(ranker.into()),
            ..Self::conformations(joint)
        }
    }
    pub fn conformations(joint: impl Into<PathBuf>) -> Self {
        Self {
            joint: joint.into(),
            ranker: None,
            precision: Precision::Fp16,
            target_encoding: TargetEncoding::default(),
        }
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.joint.is_file(),
            "missing Joint weights: {}",
            self.joint.display()
        );
        validate_encoding(self.target_encoding)?;
        ensure!(
            self.joint.extension().is_some_and(|ext| ext == "ckpt"),
            "expected Joint .ckpt weights"
        );
        if let Some(ranker) = &self.ranker {
            ensure!(
                ranker.extension().is_some_and(|ext| ext == "ckpt"),
                "FP32 scoring requires an original .ckpt checkpoint"
            );
            ensure!(
                ranker.is_file(),
                "missing ranker weights: {}",
                ranker.display()
            );
        }
        Ok(())
    }
}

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

/// One model per GPU. All tasks share the same Joint weights.
pub struct COSMol {
    pub(crate) joint: JointModel,
    pub(crate) ranker: Option<PoseRanker>,
    pub(crate) device: Device,
    pub(crate) gpu: usize,
    pub(crate) precision: Precision,
    oom_pose_limit: AtomicUsize,
    pub(crate) oom_pocket_limit: AtomicUsize,
    pub(crate) conf_pose_limit: AtomicUsize,
}

impl COSMol {
    /// Load once on the inference thread and reuse across batches.
    pub fn load(config: &ModelConfig, gpu: usize) -> Result<Self> {
        config.validate()?;
        Self::initialize_model(
            WeightSource::Checkpoint(&config.joint),
            config.ranker.as_deref().map(WeightSource::Checkpoint),
            config.precision,
            config.target_encoding,
            gpu,
        )
    }

    /// Load the named tensors from [`crate::weights::prepare_joint`] and
    /// [`crate::weights::prepare_ranker`] without opening files. Pass `None` for a
    /// Joint-only model. The default score encoding is the identity transform.
    pub fn from_weights(
        joint: NamedTensors,
        ranker: impl Into<Option<NamedTensors>>,
        gpu: usize,
    ) -> Result<Self> {
        Self::from_weights_with_encoding(joint, ranker.into(), TargetEncoding::default(), gpu)
    }

    /// Load prepared parameters with an explicit ranker target encoding.
    pub fn from_weights_with_encoding(
        joint: NamedTensors,
        ranker: Option<NamedTensors>,
        encoding: TargetEncoding,
        gpu: usize,
    ) -> Result<Self> {
        validate_encoding(encoding)?;
        let embedding = joint
            .get("model.atom_encoder.atomic_num_emb.weight")
            .context("missing Joint atomic embedding")?;
        let precision = match embedding.dtype() {
            burn::tensor::DType::F16 => Precision::Fp16,
            burn::tensor::DType::F32 => Precision::Fp32,
            other => bail!("unsupported Joint dtype {other:?}"),
        };
        Self::initialize_model(
            WeightSource::Prepared(joint),
            ranker.map(WeightSource::Prepared),
            precision,
            encoding,
            gpu,
        )
    }

    fn initialize_model(
        joint: WeightSource<&Path>,
        ranker: Option<WeightSource<&Path>>,
        precision: Precision,
        encoding: TargetEncoding,
        gpu: usize,
    ) -> Result<Self> {
        ensure!(
            gpu <= u16::MAX as usize,
            "GPU index exceeds device index range"
        );
        crate::initialize();
        let device = Device::cuda(gpu);
        let client = cubecl::Device::Cuda(cubecl::device::CudaDevice::new(gpu)).client();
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
        let joint = JointModel::load(&mut Weights::from_source(
            joint,
            &device,
            precision.is_fp16(),
        )?)?;
        let ranker = ranker
            .map(|source| {
                PoseRanker::load(&mut Weights::from_source(source, &device, false)?, encoding)
            })
            .transpose()?;
        device.sync().context("GPU weight upload failed")?;
        eprintln!(
            "Models loaded once in {:.3}s on GPU {gpu}",
            t.elapsed().as_secs_f64()
        );
        Ok(Self {
            joint,
            ranker,
            gpu,
            precision,
            oom_pose_limit: AtomicUsize::new(usize::MAX),
            oom_pocket_limit: AtomicUsize::new(usize::MAX),
            conf_pose_limit: AtomicUsize::new(usize::MAX),
            device,
        })
    }
    pub fn scoring_protocol_for(&self, options: &crate::DockingOptions) -> serde_json::Value {
        let Some(ranker) = &self.ranker else {
            return serde_json::Value::Null;
        };
        let mut protocol = ranker
            .target_encoding
            .protocol_with_penalty(options.chirality_penalty);
        protocol["precision"] = serde_json::json!("fp32-strict");
        protocol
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
    pub(crate) fn recover_oom(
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
    pub(crate) fn recover_allocation_for(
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
