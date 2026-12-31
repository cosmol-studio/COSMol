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

fn writable_cache(dir: &std::path::Path, name: &str) -> std::io::Result<()> {
    use std::fs::{self, File};
    fs::create_dir_all(dir)?;
    // The database also needs to create journal files beside it.
    let probe = dir.join(format!(".write-test-{}", std::process::id()));
    File::create_new(&probe)?;
    fs::remove_file(probe)?;
    let db = dir.join(cubecl::environment::file_name(name));
    if db.try_exists()? {
        File::options().read(true).write(true).open(db)?;
    }
    Ok(())
}

/// Enable a release-specific disk cache before the first GPU is initialized.
pub fn initialize() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
        let mut config = CubeClRuntimeConfig::from_current_dir();
        if config.environment.name == cubecl::environment::DEFAULT {
            config.environment.name = "cosmol".into();
        }
        let mut config = config.override_from_env();
        let version = env!("CARGO_PKG_VERSION");
        let user_cache = || CacheConfig::Global.root().join("cosmol").join(version);
        let mut dir = match &config.environment.path {
            CacheConfig::Target => std::env::current_exe()
                .map(|exe| exe.with_file_name("cache").join(version))
                .unwrap_or_else(|_| user_cache()),
            path => path.root().join(version),
        };
        if let Err(err) = writable_cache(&dir, &config.environment.name) {
            let fallback = user_cache();
            eprintln!(
                "Cannot write GPU cache at {} ({err}). Trying {}",
                dir.display(),
                fallback.display()
            );
            dir = fallback;
            if let Err(err) = writable_cache(&dir, &config.environment.name) {
                eprintln!(
                    "Cannot write GPU cache at {} ({err}). Kernels may recompile on each run.",
                    dir.display()
                );
            }
        }
        config.environment.path = CacheConfig::Directory(dir);
        config.compilation.cache = true;
        CubeClRuntimeConfig::try_set(config);
    });
}

pub mod conformation;

mod strict_matmul;
