use anyhow::{Context, Result, bail, ensure};
use cosmol_dock_model::{
    ModelConfig, Precision,
    pocket_precision::PocketPrecisions,
    runtime::{Options, Runtime, Timings},
};
use cosmol_dock_utils::paths::{existing, expand};
use cosmol_dock_utils::{
    DockingTask as Task, PocketMode, PreparedBatch, PreparedComplex, input, output,
};
use serde::Serialize;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};
mod conformer;

#[derive(Serialize)]
struct Manifest<'a> {
    compilation_allowed: bool,
    implementation: &'static str,
    precision: &'static str,
    fusion: &'static str,
    options: &'a Options,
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
    let started = Instant::now();
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|s| s == "--version" || s == "-V") {
        println!("cosmol_rs {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if args.peek().is_some_and(|s| s == "screen") {
        args.next();
        return cosmol_rs::screening::run(args);
    }
    if args.peek().is_some_and(|s| s == "conformer") {
        args.next();
        return conformer::run(args.collect());
    }
    let prepare = if args.peek().is_some_and(|s| s == "prepare") {
        args.next();
        true
    } else {
        if args.peek().is_some_and(|s| s == "dock") {
            args.next();
        }
        false
    };
    let mut values = HashMap::new();
    let mut given = false;
    let mut center_ligand = false;
    let mut allow_compile = true;
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" | "-h" => {
                println!(
                    "cosmol_rs [dock|screen|conformer|prepare] -c config/dock_config.toml\nDocking: --protein_path PROTEIN.pdb --ligand_description FILE.sdf|FILE.mol2|SMILES --out_dir OUTPUT\nOptions: --gpu 0 --num_conformations 40 --steps 50 --seed 42 --threads 8\n  --precision fp16|float16|float32 --score-precision fp16|fp32|fp32-strict\n  --fusion fused|unfused --source-root DATA\n  --joint-checkpoint PATH --score-checkpoint PATH\n  --use_pocket --pocket_description REFERENCE.sdf --use_ligand_center_as_pocket\n  --protein_ligand_csv TASKS.csv --prepared INPUT.csm\nprepare: --output OUTPUT.csm\nGPU kernels compile automatically when needed and are cached.\nRun screen --help or conformer --help for their options."
                );
                println!("conformer: standalone free conformers; run cosmol_rs conformer --help");
                return Ok(());
            }
            "--use_pocket" => given = true,
            "--use_ligand_center_as_pocket" => center_ligand = true,
            "--allow-compile" => allow_compile = true,
            _ => {
                ensure!(
                    matches!(
                        key.as_str(),
                        "-c" | "--config"
                            | "--source-root"
                            | "--joint-checkpoint"
                            | "--score-checkpoint"
                            | "--score-precision"
                            | "--pocket-precision"
                            | "--pocket-predict-precision"
                            | "--pocket-score-precision"
                            | "--threads"
                            | "--num_conformations"
                            | "--steps"
                            | "--pose_batch_size"
                            | "--batch_size"
                            | "--seed"
                            | "--pocket_chunk_size"
                            | "--gpu"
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
    if allow_compile {
        cosmol_dock_model::allow_compilation();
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
    rayon::ThreadPoolBuilder::new()
        .num_threads(number("--threads", 8)?)
        .build_global()?;
    let opts = Options {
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
        pocket_chunk_size: number("--pocket_chunk_size", Options::default().pocket_chunk_size)?,
    };
    let gpu = number(
        "--gpu",
        cfg.get("device")
            .and_then(|v| v.get("gpus"))
            .and_then(|v| v.as_array())
            .and_then(|v| v.first())
            .and_then(|v| v.as_integer())
            .unwrap_or(1) as usize,
    )?;
    let fusion = values
        .get("--fusion")
        .map(String::as_str)
        .or_else(|| cfg.get("fusion").and_then(toml::Value::as_str))
        .unwrap_or("fused");
    if values.contains_key("--fusion") || std::env::var_os("COSMOL_FUSION").is_none() {
        cosmol_dock_model::fused::configure(cosmol_dock_model::fused::Mode::parse(fusion)?)?;
    }
    let (half, pure) = match values
        .get("--precision")
        .map(String::as_str)
        .or_else(|| cfg.get("precision").and_then(|v| v.as_str()))
        .unwrap_or("fp16")
    {
        "float16" => (true, false),
        "fp16" | "pure-float16" => (true, true),
        "float32" => (false, false),
        v => bail!("unsupported precision {v}"),
    };
    let out = expand(
        values
            .get("--out_dir")
            .map(String::as_str)
            .unwrap_or("output/single"),
    );
    let job = Job {
        values: &values,
        opts: &opts,
        out: &out,
        pure,
        half,
        allow_compile,
    };
    let prep_started = Instant::now();
    let complexes = prepare_complexes(&values, &source, given, center_ligand)?;
    let preprocess_seconds = prep_started.elapsed().as_secs_f64();
    if prepare {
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
    let loaded = load_models(&cfg, config_root, &source, gpu, half, pure, &values)?;
    job.run(
        &loaded,
        &complexes,
        preprocess_seconds,
        loaded.load_seconds,
        started,
    )
}

// Command-line input selection; CPU chemistry/deduplication lives in utils.
fn prepare_complexes(
    values: &HashMap<String, String>,
    source: &Path,
    given: bool,
    center_ligand: bool,
) -> Result<Vec<PreparedComplex>> {
    if let Some(path) = values.get("--prepared") {
        return input::read_prepared(Path::new(path));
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
    input::prepare_tasks(&root, &tasks, pocket)
}

struct LoadedModel {
    runtime: Runtime,
    pocket_checkpoint: PathBuf,
    weights: [PathBuf; 2],
    load_seconds: f64,
}

fn load_models(
    cfg: &toml::Value,
    config_root: &Path,
    source: &Path,
    gpu: usize,
    half: bool,
    pure: bool,
    values: &HashMap<String, String>,
) -> Result<LoadedModel> {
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
            b.get("use_dyt").is_none()
                && b.get("without_vec_attn").and_then(|v| v.as_bool()) != Some(true)
                && b.get("wo_cross").and_then(|v| v.as_bool()) != Some(true),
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
    let pocket_precision = PocketPrecisions::from_config(
        cfg,
        values.get("--pocket-precision").map(String::as_str),
        values.get("--pocket-predict-precision").map(String::as_str),
        values.get("--pocket-score-precision").map(String::as_str),
    )?;
    let pocket_checkpoint = if pocket_precision.needs_fp32() {
        joint.with_extension("ckpt")
    } else {
        joint.clone()
    };
    ensure!(
        pocket_checkpoint.is_file(),
        "missing original Joint checkpoint for strict FP32 pockets: {}; supply --joint-checkpoint with the original .ckpt",
        pocket_checkpoint.display()
    );
    let load = Instant::now();
    // Optional probe for measuring CUDA initialization separately from weight loading.
    let _startup_context = if std::env::var_os("COSMOL_STARTUP_PROFILE").is_some() {
        let context = cudarc::driver::CudaContext::new(gpu)?;
        eprintln!(
            "Startup CUDA driver/context: {:.6}s",
            load.elapsed().as_secs_f64()
        );
        Some(context)
    } else {
        None
    };
    let score_precision = values
        .get("--score-precision")
        .map(String::as_str)
        .or_else(|| {
            cfg.get("score")
                .and_then(|s| s.get("precision"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("fp32-strict")
        .parse()?;
    let models = ModelConfig {
        joint: joint.clone(),
        ranker: Some(score.clone()),
        precision: if pure {
            Precision::Fp16
        } else if half {
            Precision::MixedFp16
        } else {
            Precision::Fp32
        },
        ranker_precision: score_precision,
        target_encoding: cosmol_dock_model::scoring::TargetEncoding::from_config(&sc)?,
        pocket_precision,
        pocket_checkpoint: Some(pocket_checkpoint.clone()),
    };
    cosmol_rs::warmup::once(&models, gpu);
    let runtime = models.load(gpu)?;
    let load_seconds = load.elapsed().as_secs_f64();
    Ok(LoadedModel {
        pocket_checkpoint,
        runtime,
        weights: [joint, score],
        load_seconds,
    })
}

struct Job<'a> {
    values: &'a HashMap<String, String>,
    opts: &'a Options,
    out: &'a Path,
    pure: bool,
    half: bool,
    allow_compile: bool,
}

impl Job<'_> {
    fn run(
        &self,
        loaded: &LoadedModel,
        complexes: &[PreparedComplex],
        preprocess_seconds: f64,
        load_seconds: f64,
        started: Instant,
    ) -> Result<()> {
        let runtime = &loaded.runtime;
        let [joint, score] = &loaded.weights;
        let out = self.out;
        let opts = self.opts;
        let pure = self.pure;
        let half = self.half;
        let allow_compile = self.allow_compile;
        fs::create_dir_all(&out)?;
        let batch_size = self
            .values
            .get("--batch_size")
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(complexes.len());
        ensure!(batch_size > 0, "batch_size must be positive");
        let mut total = Timings::default();
        for chunk in complexes.chunks(batch_size) {
            let (results, timing) = runtime.infer(chunk, &opts)?;
            total.accumulate(&timing);
            output::write_docking_results(out, chunk, &results)?;
        }
        let report = Manifest {
            compilation_allowed: allow_compile,
            precision: if pure {
                "fp16"
            } else if half {
                "mixed-fp16"
            } else {
                "fp32"
            },
            implementation: "pure Rust / Burn 0.22.1 / CubeCL CSR",
            fusion: cosmol_dock_model::fused::mode().as_str(),
            options: &opts,
            weights: [joint.display().to_string(), score.display().to_string()],
            scoring: loaded.runtime.scoring_protocol(),
            pocket: serde_json::json!({"precision":loaded.runtime.pocket_protocol(),"checkpoint":loaded.pocket_checkpoint}),
            preprocess_seconds,
            load_seconds,
            total_seconds: started.elapsed().as_secs_f64(),
            timings: total,
            complexes: complexes.iter().map(|c| c.name.clone()).collect(),
        };
        serde_json::to_writer_pretty(fs::File::create(out.join("run.json"))?, &report)?;
        println!(
            "Completed {} complexes in {:.3}s; output {}",
            complexes.len(),
            report.total_seconds,
            out.display()
        );
        Ok(())
    }
}
