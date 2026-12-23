//! Burn model parameters and CubeCL inference blocks.
#![doc = include_str!("../README.md")]
pub mod csr;
pub mod docking;
pub mod fused;
pub mod gpu_graph;
pub mod kernels;
mod model;
pub mod network;
pub mod scoring;
pub mod screening;
mod warmup;
pub mod weights;

pub use conformation::ConformerOptions;
pub use docking::DockingOptions;
pub use gpu_graph::{DeviceBatch, DockingBatch};
pub use model::{COSMol, ModelConfig, Precision, Timings};
pub use weights::NamedTensors;

/// Explicit opt-in for prewarming. By default a missing PTX/CUBIN terminates
/// the process with exit code 78 before compiling. Call before initializing GPUs.
pub fn allow_compilation() {
    cubecl::cuda::allow_compilation();
}

/// Enable disk caching before the first GPU is initialized.
pub fn initialize() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
        let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
        config.compilation.cache = true;
        CubeClRuntimeConfig::try_set(config);
    });
}

pub mod conformation;

mod strict_matmul;
