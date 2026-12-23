//! Optional full GPU warmup, cached per compatible configuration.
use anyhow::Result;
use cosmol_dock_model::{COSMol, ModelConfig, fused};
use cubecl_environment::persistence::{CacheOption, Namespace, Store, StoreOptions};
use std::time::Instant;

pub fn once(config: &ModelConfig, gpu: usize) -> Result<()> {
    cosmol_dock_model::initialize();
    let context = cudarc::driver::CudaContext::new(gpu)?;
    // Match the CUDA driver version used by the CUBIN cache.
    let mut driver = 0;
    unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver).result()? };
    // Store completion alongside the kernels so clearing the cache also resets warmup.
    let key = format!(
        "{:?}/{:?}/{driver}/{:?}/{:?}/{}",
        buildid::build_id(),
        context.compute_capability()?,
        fused::mode(),
        config.precision,
        config.ranker.is_some()
    );
    let mut ready = Store::<String, bool>::new(
        StoreOptions::new()
            .storage(Namespace::new("cosmol/warmup"))
            .cache(CacheOption::Eager),
    );
    if ready.get(&key) == Some(&true) {
        eprintln!("Reusing cached GPU warmup on GPU {gpu}");
        return Ok(());
    }
    let start = Instant::now();
    eprintln!("Preparing GPU kernels for first use on GPU {gpu}...");
    // Keep adaptive batch limits separate from the real job.
    let model = COSMol::load(config, gpu)?;
    model.warmup()?;
    ready
        .insert(key, true)
        .map_err(|_| anyhow::anyhow!("cannot persist warmup status"))?;
    eprintln!(
        "GPU kernel warmup completed in {:.2}s",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
