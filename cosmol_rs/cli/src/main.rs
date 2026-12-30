use anyhow::{Context, Result, ensure};
use cosmol_dock_model::{COSMol, DockingBatch, DockingOptions, ModelConfig, Precision, Timings};
use cosmol_dock_utils::paths::{existing, expand};
use cosmol_dock_utils::{
    DockingTask as Task, PocketMode, PreparedBatch, PreparedDocking, input, output,
};
use crossbeam_channel::{Receiver, Sender, bounded};
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::HashMap,
    fs,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
mod conformer;

#[derive(Serialize)]
struct Manifest<'a> {
    gpus: &'a [usize],
    threads: usize,
    requested_batch_size: usize,
    batch_size: usize,
    batch_sizes: Vec<usize>,
    batch_gpus: Vec<usize>,
    batch_rows: Vec<Vec<usize>>,
    task_seeds: Vec<u64>,
    implementation: &'static str,
    precision: Precision,
    fusion: &'static str,
    options: &'a DockingOptions,
    weights: [String; 2],
    scoring: serde_json::Value,
    pocket: serde_json::Value,
    preprocess_seconds: f64,
    load_seconds: f64,
    total_seconds: f64,
    timings: Timings,
    complexes: Vec<String>,
}

fn main() -> Result<()> {
    cosmol_dock_model::allow_compilation();
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("--version" | "-V") => {
            println!("cosmol {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("--help" | "-h") | None => {
            println!(
                "Usage: cosmol <dock|screen|conformer|prepare> [options]\nRun cosmol <command> --help for details."
            );
            Ok(())
        }
        Some("screen") => cosmol_rs::screening::run(args),
        Some("conformer") => conformer::run(args.collect()),
        Some("prepare") => dock(args, true),
        Some("dock") => dock(args, false),
        Some(cmd) => anyhow::bail!(
            "Unknown command '{cmd}'. For docking, use cosmol dock [options]. Run cosmol --help for all commands."
        ),
    }
}

fn dock(mut args: impl Iterator<Item = String>, prepare: bool) -> Result<()> {
    let started = Instant::now();
    let mut values = HashMap::new();
    let mut given = false;
    let mut center_ligand = false;
    let mut correct_prior_chirality = false;
    let mut chirality_penalty = false;
    let mut warmup = false;
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" | "-h" => {
                let command = if prepare { "prepare" } else { "dock" };
                println!(
                    "cosmol {command} -c config/dock_config.toml\nDocking: --protein_path PROTEIN.pdb --ligand_description FILE.sdf|FILE.mol2|SMILES --out_dir OUTPUT\nOptions: --gpu 0 | --gpus 0,1\n  --batch_size 1 (complexes per GPU batch) --pose_batch_size 40\n  --num_conformations 40 --steps 50 --seed 42 --threads 8\n  --precision fp16|fp32\n  --fusion fused|unfused --source-root DATA\n  --joint-checkpoint PATH --score-checkpoint PATH\n  --use_pocket --pocket_description REFERENCE.sdf|'[x,y,z]' (angstroms)\n  --use_ligand_center_as_pocket\n  --protein_ligand_csv TASKS.csv --prepared INPUT.csm\nprepare: --output OUTPUT.csm\nGPU kernels compile automatically when needed and are cached."
                );
                if !prepare {
                    println!(
                        "  --correct-prior-chirality  Check mirrored and resampled docking initializations (default: off)."
                    );
                    println!(
                        "  --chirality-penalty  Multiply pose scores by 0.7 when chirality loss exceeds 0.3 (default: off)."
                    );
                    println!(
                        "  --warmup  Run full GPU warmup before inference (default: compile on demand)."
                    );
                }
                return Ok(());
            }
            "--warmup" if !prepare => warmup = true,
            "--correct-prior-chirality" if !prepare => correct_prior_chirality = true,
            "--chirality-penalty" if !prepare => chirality_penalty = true,
            "--use_pocket" => given = true,
            "--use_ligand_center_as_pocket" => center_ligand = true,
            _ => {
                ensure!(
                    matches!(
                        key.as_str(),
                        "-c" | "--config"
                            | "--source-root"
                            | "--joint-checkpoint"
                            | "--score-checkpoint"
                            | "--num_conformations"
                            | "--steps"
                            | "--pose_batch_size"
                            | "--batch_size"
                            | "--threads"
                            | "--seed"
                            | "--pocket_chunk_size"
                            | "--gpu"
                            | "--gpus"
                            | "--precision"
                            | "--fusion"
                            | "--out_dir"
                            | "--prepared"
                            | "--protein_ligand_csv"
                            | "--input_dir"
                            | "--complex_name"
                            | "--protein_path"
                            | "--ligand_description"
                            | "--pocket_description"
                            | "--output"
                    ),
                    "unknown argument {key}"
                );
                let value = args
                    .next()
                    .with_context(|| format!("missing value for {key}"))?;
                values.insert(
                    if key == "-c" {
                        "--config".to_owned()
                    } else {
                        key
                    },
                    value,
                );
            }
        }
    }
    let config = expand(
        values
            .get("--config")
            .map(String::as_str)
            .unwrap_or("config/dock_config.toml"),
    );
    let cfg: toml::Value = toml::from_str(
        &fs::read_to_string(&config).with_context(|| format!("read {}", config.display()))?,
    )?;
    let config_root = config
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new("."));
    let source = if let Some(p) = values.get("--source-root") {
        expand(p)
    } else if let Some(p) = cfg.get("source_root").and_then(|v| v.as_str()) {
        let p = expand(p);
        if p.is_absolute() {
            p
        } else {
            config_root.join(p)
        }
    } else {
        config_root.to_path_buf()
    };
    let number = |key: &str, default: usize| -> Result<usize> {
        Ok(values
            .get(key)
            .map(|s| s.parse())
            .transpose()?
            .unwrap_or(default))
    };
    let opts = DockingOptions {
        correct_prior_chirality,
        chirality_penalty,
        num_conformations: number(
            "--num_conformations",
            cfg.get("num_conformations")
                .and_then(|v| v.as_integer())
                .unwrap_or(40) as usize,
        )?,
        steps: number(
            "--steps",
            cfg.get("docking_joint")
                .and_then(|v| v.get("inference_steps"))
                .and_then(|v| v.as_integer())
                .unwrap_or(50) as usize,
        )?,
        pose_batch_size: number("--pose_batch_size", 40)?,
        seed: number("--seed", 42)? as u64,
        pocket_chunk_size: number(
            "--pocket_chunk_size",
            DockingOptions::default().pocket_chunk_size,
        )?,
    };
    let gpus = cosmol_rs::gpu_ids(
        &cfg,
        values.get("--gpu").map(String::as_str),
        values.get("--gpus").map(String::as_str),
    )?;
    let batch_size = number(
        "--batch_size",
        cfg.get("batch_size")
            .map(|v| {
                v.as_integer()
                    .and_then(|n| usize::try_from(n).ok())
                    .context("invalid batch_size")
            })
            .transpose()?
            .unwrap_or(1),
    )?;
    ensure!(batch_size > 0, "batch_size must be positive");
    let fusion = values
        .get("--fusion")
        .map(String::as_str)
        .or_else(|| cfg.get("fusion").and_then(toml::Value::as_str))
        .unwrap_or("fused");
    if values.contains_key("--fusion") || std::env::var_os("COSMOL_FUSION").is_none() {
        cosmol_dock_model::fused::configure(cosmol_dock_model::fused::Mode::parse(fusion)?)?;
    }
    let precision = cosmol_rs::precision(&cfg, values.get("--precision").map(String::as_str))?;
    let out = expand(
        values
            .get("--out_dir")
            .map(String::as_str)
            .unwrap_or("output/single"),
    );
    let prep_started = Instant::now();
    let inputs = docking_inputs(&values, &source, given, center_ligand)?;
    let threads = number("--threads", 8)?.min(inputs.len());
    ensure!(threads > 0, "--threads must be positive");
    if prepare {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let complexes = pool.install(|| {
            inputs
                .into_par_iter()
                .map(SampleInput::prepare)
                .collect::<Result<Vec<_>>>()
        })?;
        let preprocess_seconds = prep_started.elapsed().as_secs_f64();
        let p = expand(
            values
                .get("--output")
                .map(String::as_str)
                .unwrap_or("prepared.csm"),
        );
        PreparedBatch::new(&complexes).write(&p)?;
        println!(
            "Prepared {} complexes in {preprocess_seconds:.3}s -> {}",
            complexes.len(),
            p.display()
        );
        return Ok(());
    }
    let manifest_seconds = prep_started.elapsed().as_secs_f64();
    let runner = DockingRunner {
        gpus: &gpus,
        warmup,
        batch_size,
        threads,
        opts: &opts,
        out: &out,
    };
    let models = model_config(&cfg, config_root, &source, precision, &values)?;
    runner.run(&models, inputs, manifest_seconds, started)
}

// Command-line input selection; CPU chemistry/deduplication lives in utils.
fn docking_inputs(
    values: &HashMap<String, String>,
    source: &Path,
    given: bool,
    center_ligand: bool,
) -> Result<Vec<SampleInput>> {
    if let Some(path) = values.get("--prepared") {
        return Ok(input::read_prepared(Path::new(path))?
            .into_iter()
            .map(SampleInput::Prepared)
            .collect());
    }
    let tasks = if let Some(csv) = values.get("--protein_ligand_csv") {
        input::read_tasks(&existing(source, csv)?)?
    } else {
        vec![Task {
            complex_name: values.get("--complex_name").cloned(),
            protein_path: values
                .get("--protein_path")
                .context("--protein_path is required")?
                .clone(),
            ligand_description: values
                .get("--ligand_description")
                .context("--ligand_description is required")?
                .clone(),
            pocket_description: values.get("--pocket_description").cloned(),
        }]
    };
    let root = values
        .get("--input_dir")
        .map(|v| expand(v))
        .unwrap_or_else(|| source.to_owned());
    let pocket = if center_ligand {
        PocketMode::LigandCenter
    } else if given {
        PocketMode::Reference
    } else {
        PocketMode::Blind
    };
    Ok(input::plan_tasks(&root, &tasks, pocket)?
        .into_iter()
        .map(SampleInput::Raw)
        .collect())
}

fn model_config(
    cfg: &toml::Value,
    config_root: &Path,
    source: &Path,
    precision: Precision,
    values: &HashMap<String, String>,
) -> Result<ModelConfig> {
    let model_cfg = |section: &str| -> Result<toml::Value> {
        let name = cfg
            .get(section)
            .and_then(|v| v.get("config"))
            .and_then(|v| v.as_str())
            .context("missing model config")?;
        let path = existing(config_root, name).or_else(|_| existing(&source, name))?;
        Ok(toml::from_str(&fs::read_to_string(path)?)?)
    };
    let jc = model_cfg("docking_joint")?;
    let sc = model_cfg("score")?;
    let score_backbone = &sc["model"]["backbone"];
    let score_layers = score_backbone["num_layers"].as_integer().unwrap_or(0);
    let score_span = score_backbone
        .get("deep_residual_span")
        .and_then(|v| v.as_integer())
        .unwrap_or(0);
    ensure!(
        matches!((score_layers, score_span), (3, 0) | (6, 3)),
        "unsupported PoseRanker configuration: expected V5 (3 layers) or V6 (6 layers, residual span 3)"
    );
    for (c, layers, radius) in [(&jc, 8, 8.0), (&sc, score_layers, 6.0)] {
        ensure!(
            c["model"]["input_dim"].as_integer() == Some(128),
            "only hidden dimension 128 supported"
        );
        let b = &c["model"]["backbone"];
        ensure!(
            b["num_layers"].as_integer() == Some(layers)
                && b["radius_cutoff"].as_float() == Some(radius)
                && b["normalization"].as_str() == Some("postDyt"),
            "unsupported backbone configuration"
        );
        ensure!(
            b.get("use_dyt").is_none(),
            "unsupported optional backbone variant"
        );
    }
    let joint = existing(
        &source,
        values
            .get("--joint-checkpoint")
            .map(String::as_str)
            .or_else(|| jc["paths"]["checkpoint"].as_str())
            .context("missing joint checkpoint")?,
    )?;
    let score = existing(
        &source,
        values
            .get("--score-checkpoint")
            .map(String::as_str)
            .or_else(|| sc["paths"]["checkpoint"].as_str())
            .context("missing score checkpoint")?,
    )?;
    Ok(ModelConfig {
        joint,
        ranker: Some(score),
        precision,
        target_encoding: cosmol_dock_model::scoring::TargetEncoding::from_config(&sc)?,
    })
}

struct DockingRunner<'a> {
    gpus: &'a [usize],
    warmup: bool,
    batch_size: usize,
    threads: usize,
    opts: &'a DockingOptions,
    out: &'a Path,
}

// Only the incomplete first wave changes the configured limit.
fn effective_batch_size(total: usize, requested: usize, ranks: usize) -> usize {
    requested.min(total.div_ceil(ranks))
}

enum SampleInput {
    Raw(input::SampleTask),
    Prepared(PreparedDocking),
}

impl SampleInput {
    fn set_seed(&mut self, seed: u64) {
        match self {
            Self::Raw(task) => task.seed = Some(seed),
            Self::Prepared(sample) => sample.seed = Some(seed),
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Raw(task) => &task.name,
            Self::Prepared(sample) => &sample.name,
        }
    }

    fn prepare(self) -> Result<PreparedDocking> {
        match self {
            Self::Raw(task) => task.prepare(),
            Self::Prepared(sample) => Ok(sample),
        }
    }
}

type BatchJob = (usize, DockingBatch);

// Bound in-flight work and collate samples as soon as they are ready.
fn produce_batches(
    inputs: Vec<SampleInput>,
    threads: usize,
    batch_size: usize,
    batches: Sender<BatchJob>,
    batch_rows: &mut Vec<Vec<usize>>,
) -> Result<std::time::Duration> {
    let mut blocked = std::time::Duration::ZERO;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()?;
    let total = inputs.len();
    let window = (threads * 2).min(total);
    let (tx, rx) = bounded(window);
    let mut tasks = inputs.into_iter().enumerate();
    let submit = |(i, task): (usize, SampleInput)| {
        let tx = tx.clone();
        pool.spawn_fifo(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task.prepare()))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("sample preparation panicked")));
            let _ = tx.send((i, result));
        });
    };
    for task in tasks.by_ref().take(window) {
        submit(task);
    }
    let mut samples = Vec::with_capacity(batch_size);
    let mut rows = Vec::with_capacity(batch_size);
    for received in 1..=total {
        let (i, result) = rx.recv()?;
        samples.push(result.with_context(|| format!("preparing input row {}", i + 1))?);
        rows.push(i);
        if let Some(task) = tasks.next() {
            submit(task);
        }
        if samples.len() == batch_size || received == total {
            let batch = DockingBatch::collate(std::mem::take(&mut samples))?;
            let start = Instant::now();
            if batches.send((batch_rows.len(), batch)).is_err() {
                return Ok(blocked);
            }
            blocked += start.elapsed();
            batch_rows.push(std::mem::take(&mut rows));
        }
    }
    Ok(blocked)
}

struct WorkerReport {
    batches: Vec<usize>,
    timings: Timings,
    loaded_seconds: f64,
    scoring: serde_json::Value,
}

impl DockingRunner<'_> {
    fn run(
        &self,
        models: &ModelConfig,
        mut inputs: Vec<SampleInput>,
        manifest_seconds: f64,
        started: Instant,
    ) -> Result<()> {
        let out = self.out;
        let opts = self.opts;
        let n = inputs.len();
        let task_seeds = inputs
            .iter_mut()
            .enumerate()
            .map(|(row, task)| {
                let seed = opts.seed.wrapping_add(row as u64);
                task.set_seed(seed);
                seed
            })
            .collect();
        let mut batch_rows = Vec::new();
        let complexes = inputs.iter().map(|item| item.name().to_owned()).collect();
        let batch_size = effective_batch_size(n, self.batch_size, self.gpus.len());
        let count = n.div_ceil(batch_size);
        let gpus = &self.gpus[..self.gpus.len().min(count)];
        let visible = cudarc::driver::CudaContext::device_count()? as usize;
        for &gpu in gpus {
            ensure!(gpu < visible, "GPU {gpu} unavailable ({visible} visible)");
        }
        fs::create_dir_all(out)?;
        if self.warmup {
            for &gpu in gpus {
                cosmol_rs::warmup::once(models, gpu)?;
            }
        }
        let start_load = Instant::now();
        let cancelled = AtomicBool::new(false);
        let (tx, rx) = bounded::<BatchJob>(gpus.len());
        let run = |gpu: usize, jobs: Receiver<BatchJob>| -> Result<WorkerReport> {
            let model = COSMol::load(models, gpu)?;
            let loaded = start_load.elapsed().as_secs_f64();
            let mut timings = Timings::default();
            let mut completed = Vec::new();
            for (i, batch) in jobs {
                if cancelled.load(Ordering::Relaxed) {
                    break;
                }
                let batch = batch.into_device(gpu);
                let (results, timing) = model
                    .dock(&batch, opts)
                    .with_context(|| format!("docking batch {}", i + 1))?;
                output::write_docking_results(out, batch.samples(), &results)
                    .with_context(|| format!("writing batch {}", i + 1))?;
                timings.accumulate(&timing);
                completed.push(i);
            }
            Ok(WorkerReport {
                batches: completed,
                timings,
                loaded_seconds: loaded,
                scoring: model.scoring_protocol_for(opts),
            })
        };
        let (workers, preprocess_seconds) = std::thread::scope(|scope| -> Result<_> {
            let workers: Vec<_> = gpus
                .iter()
                .map(|&gpu| {
                    let run = &run;
                    let jobs = rx.clone();
                    let cancelled = &cancelled;
                    scope.spawn(move || {
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            run(gpu, jobs)
                        }))
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("docking worker panicked")));
                        if result.is_err() {
                            cancelled.store(true, Ordering::Relaxed);
                        }
                        result.with_context(|| format!("GPU {gpu}"))
                    })
                })
                .collect();
            drop(rx);
            let start = Instant::now();
            let produced = produce_batches(inputs, self.threads, batch_size, tx, &mut batch_rows);
            if produced.is_err() {
                cancelled.store(true, Ordering::Relaxed);
            }
            let pipeline_time = start.elapsed();
            let reports = workers
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("GPU worker failed to join"))?
                })
                .collect::<Result<Vec<_>>>()?;
            let preprocess_seconds = manifest_seconds + (pipeline_time - produced?).as_secs_f64();
            Ok((reports, preprocess_seconds))
        })?;
        ensure!(
            workers.iter().map(|w| w.batches.len()).sum::<usize>() == count,
            "incomplete docking run"
        );
        let mut batch_gpus = vec![0; count];
        let mut total = Timings::default();
        let mut load_seconds = 0.0_f64;
        for (&gpu, worker) in gpus.iter().zip(&workers) {
            for &i in &worker.batches {
                batch_gpus[i] = gpu;
            }
            total.accumulate(&worker.timings);
            load_seconds = load_seconds.max(worker.loaded_seconds);
        }
        let report = Manifest {
            gpus,
            batch_size,
            requested_batch_size: self.batch_size,
            threads: self.threads,
            batch_sizes: batch_rows.iter().map(Vec::len).collect(),
            batch_gpus,
            batch_rows,
            task_seeds,
            precision: models.precision,
            implementation: "pure Rust / Burn 0.22.1 / CubeCL CSR",
            fusion: cosmol_dock_model::fused::mode().as_str(),
            options: opts,
            weights: [
                models.joint.display().to_string(),
                models
                    .ranker
                    .as_ref()
                    .context("missing ranker")?
                    .display()
                    .to_string(),
            ],
            scoring: workers[0].scoring.clone(),
            pocket: serde_json::json!({"precision":models.precision.pocket_protocol(),"checkpoint":models.joint}),
            preprocess_seconds,
            load_seconds,
            total_seconds: started.elapsed().as_secs_f64(),
            timings: total,
            complexes,
        };
        serde_json::to_writer_pretty(fs::File::create(out.join("run.json"))?, &report)?;
        println!(
            "Completed {} complexes in {:.3}s; output {}",
            n,
            report.total_seconds,
            out.display()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::effective_batch_size;
    #[test]
    fn short_inputs_use_ceiling_division() {
        for (n, expected) in [
            (1, 1),
            (2, 1),
            (10, 3),
            (31, 8),
            (32, 8),
            (33, 8),
            (9998, 8),
        ] {
            assert_eq!(effective_batch_size(n, 8, 4), expected);
        }
    }
}
