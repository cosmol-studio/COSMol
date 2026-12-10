//! Burn model parameters and CubeCL inference blocks.
#![doc = include_str!("../README.md")]
pub mod csr;
pub mod fused;
pub mod gpu_graph;
pub mod kernels;
pub mod loading;
pub mod network;
#[cfg(feature = "packed-weights")]
mod packed_weights;
pub mod replay;
pub mod runtime;
pub mod scoring;
pub mod screening;
pub mod weights;

pub use conformation::ConformerOptions;
pub use loading::{ModelConfig, Precision};
pub use runtime::{Options as DockingOptions, Runtime, Timings};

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

/// Only the explicit cache-building mode selects writable cache storage.
pub fn build_cache_at(directory: &std::path::Path) {
    initialize();
    cubecl::environment::set_root(directory);
}

pub fn load_cache(path: &std::path::Path) -> anyhow::Result<()> {
    anyhow::ensure!(path.is_file(), "cache is missing: {}", path.display());
    initialize();
    cubecl::environment::load(path);
    Ok(())
}

pub fn export_cache(path: &std::path::Path) -> anyhow::Result<()> {
    cubecl::environment::bundle().save(path, cubecl::bundle::BundleFormat::Sqlite)?;
    Ok(())
}

pub mod conformation;

mod strict_matmul;

pub mod pocket_precision;
