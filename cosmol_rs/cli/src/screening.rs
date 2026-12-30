//! Command-line adapter; screening execution belongs to cosmol-dock-model.
use anyhow::{Context, Result, ensure};
use cosmol_dock_model::{
    DockingOptions, ModelConfig, conformation::ConformerOptions, screening::ScreeningConfig,
};
use cosmol_dock_utils::{paths::expand, screening::ScoreAggregation};
use serde_json::json;
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

fn existing(root: &Path, path: &str) -> Result<PathBuf> {
    cosmol_dock_utils::paths::existing(root, path)?
        .canonicalize()
        .map_err(Into::into)
}
fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<(ScreeningConfig, bool)>> {
    let mut vals = HashMap::new();
    let mut unbound_support = false;
    let mut correct_prior_chirality = false;
    let mut chirality_penalty = false;
    let mut warmup = false;
    while let Some(k) = args.next() {
        if matches!(k.as_str(), "-h" | "--help") {
            println!(
                "cosmol screen -c config/dock_config.toml --data-root DATA --input-format dekois|dudez --out_dir OUTPUT [--target TARGET]\nOptions: --gpu 0 | --gpus 0,1 --num_confs 40 --ligand_batch_size 32 --pose_batch_size N (default: memory-bounded, up to 640) --steps 50 --max-ligands N --seed 42 --threads 8 --precision fp16|fp32 --source-root PATH --fusion fused|unfused\nWeights: Joint and PoseRanker load .ckpt files by default (FP16 docking, strict FP32 scoring). --joint-checkpoint PATH --score-checkpoint PATH override the config.\nGPU kernels compile automatically when needed and are cached.\nModels remain resident across targets. Batch checkpoints resume completed batches. --unbound-support [--unbound-num-confs 20 --unbound-scale 2.0 --unbound-atom-budget 128000] saves compatible NPZ ensembles with shared model weights."
            );
            println!(
                "  --warmup  Run full GPU warmup before inference (default: compile on demand)."
            );
            println!(
                "  --correct-prior-chirality  Check mirrored and resampled docking initializations (default: off)."
            );
            println!(
                "  --chirality-penalty  Multiply pose scores by 0.7 when chirality loss exceeds 0.3 (default: off)."
            );
            return Ok(None);
        }
        if k == "--correct-prior-chirality" {
            correct_prior_chirality = true;
            continue;
        }
        if k == "--chirality-penalty" {
            chirality_penalty = true;
            continue;
        }
        if k == "--warmup" {
            warmup = true;
            continue;
        }
        if k == "--unbound-support" || k == "--unbound_support" {
            ensure!(!unbound_support, "duplicate --unbound-support");
            unbound_support = true;
            continue;
        }
        let k = match k.as_str() {
            "-c" => "--config",
            "--dekois_root" => "--data-root",
            "--input_format" => "--input-format",
            "--out-dir" => "--out_dir",
            "--ligand-batch-size" => "--ligand_batch_size",
            "--pose-batch-size" => "--pose_batch_size",
            "--num-confs" => "--num_confs",
            _ => &k,
        }
        .to_string();
        ensure!(
            [
                "--config",
                "--data-root",
                "--input-format",
                "--out_dir",
                "--target",
                "--max-ligands",
                "--seed",
                "--threads",
                "--gpu",
                "--gpus",
                "--num_confs",
                "--ligand_batch_size",
                "--pose_batch_size",
                "--steps",
                "--precision",
                "--fusion",
                "--source-root",
                "--joint-checkpoint",
                "--score-checkpoint",
                "--unbound-num-confs",
                "--unbound-scale",
                "--unbound-atom-budget"
            ]
            .contains(&k.as_str()),
            "unknown argument {k}"
        );
        let v = args
            .next()
            .with_context(|| format!("missing value for {k}"))?;
        ensure!(!vals.contains_key(&k), "duplicate argument {k}");
        vals.insert(k, v);
    }
    let get = |k: &str| vals.get(k).map(String::as_str);
    let path = expand(get("--config").context("-c/--config is required")?);
    let cfg: toml::Value = toml::from_str(&fs::read_to_string(&path)?)?;
    if get("--fusion").is_some() || std::env::var_os("COSMOL_FUSION").is_none() {
        let mode = get("--fusion")
            .or_else(|| cfg.get("fusion").and_then(toml::Value::as_str))
            .unwrap_or("fused");
        cosmol_dock_model::fused::configure(cosmol_dock_model::fused::Mode::parse(mode)?)?;
    }
    let config_root = path
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new("."));
    let source = if let Some(p) = get("--source-root") {
        expand(p)
    } else if let Some(s) = cfg.get("source_root").and_then(|v| v.as_str()) {
        let p = expand(s);
        if p.is_absolute() {
            p
        } else {
            config_root.join(p)
        }
    } else {
        config_root.to_path_buf()
    };
    let section = cfg
        .get("docking_joint")
        .or_else(|| cfg.get("docking"))
        .context("missing [docking_joint]")?;
    let load_model = |value: &toml::Value| -> Result<toml::Value> {
        let name = value
            .get("config")
            .and_then(|v| v.as_str())
            .context("missing model config path")?;
        let path = existing(config_root, name).or_else(|_| existing(&source, name))?;
        Ok(toml::from_str(&fs::read_to_string(path)?)?)
    };
    let jc = load_model(section)?;
    let sc = load_model(cfg.get("score").context("missing [score]")?)?;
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
    for (v, layers, radius) in [(&jc, 8, 8.0), (&sc, score_layers, 6.0)] {
        let b = &v["model"]["backbone"];
        ensure!(
            v["model"]["input_dim"].as_integer() == Some(128)
                && b["num_layers"].as_integer() == Some(layers)
                && b["radius_cutoff"].as_float() == Some(radius)
                && b["normalization"].as_str() == Some("postDyt"),
            "unsupported model configuration"
        );
        ensure!(b.get("use_dyt").is_none(), "unsupported backbone variant");
    }
    let joint = existing(
        &source,
        get("--joint-checkpoint")
            .or_else(|| jc["paths"]["checkpoint"].as_str())
            .context("missing joint checkpoint")?,
    )?;
    let ranker = existing(
        &source,
        get("--score-checkpoint")
            .or_else(|| sc["paths"]["checkpoint"].as_str())
            .context("missing ranker checkpoint")?,
    )?;
    let number = |k: &str, d: usize| -> Result<usize> {
        Ok(get(k)
            .map(str::parse)
            .transpose()
            .with_context(|| format!("invalid {k}"))?
            .unwrap_or(d))
    };
    let mut options = DockingOptions::default();
    options.correct_prior_chirality = correct_prior_chirality;
    options.chirality_penalty = chirality_penalty;
    options.num_conformations = number("--num_confs", 40)?;
    options.steps = number(
        "--steps",
        section
            .get("inference_steps")
            .and_then(|v| v.as_integer())
            .unwrap_or(50)
            .try_into()?,
    )?;
    options.pose_batch_size = number("--pose_batch_size", 640)?;
    let free_options = ConformerOptions {
        num_conformations: number("--unbound-num-confs", 20)?,
        steps: 50,
        temperature: get("--unbound-scale").unwrap_or("2.0").parse()?,
        atom_budget: number("--unbound-atom-budget", 128000)?,
        seed: 0,
    };
    ensure!(
        free_options.num_conformations > 0
            && free_options.atom_budget > 0
            && free_options.temperature.is_finite()
            && free_options.temperature > 0.0,
        "invalid unbound conformer options"
    );
    ensure!(
        !unbound_support || options.num_conformations >= 5,
        "--unbound-support requires at least 5 docking poses"
    );
    if unbound_support {
        ensure!(
            jc["model"]["backbone"]["conf_num_layers"].as_integer() == Some(8)
                && jc["dataset"]["conf"]["radius_cutoff"].as_float() == Some(8.0)
                && jc["model"]["output"]["conf"]["name"].as_str()
                    == Some("Conformation_generation"),
            "unsupported conformation model configuration"
        );
    }
    let unbound = unbound_support.then_some(free_options);
    let auto_pose = get("--pose_batch_size").is_none();
    options.seed = get("--seed").unwrap_or("42").parse()?;
    let ligand_batch = number("--ligand_batch_size", 32)?;
    let threads = number("--threads", 8)?;
    let max = get("--max-ligands").map(str::parse::<usize>).transpose()?;
    ensure!(
        options.num_conformations > 0
            && options.steps > 0
            && options.pose_batch_size > 0
            && ligand_batch > 0
            && threads > 0
            && max != Some(0),
        "counts, threads and batch sizes must be positive"
    );
    ensure!(
        cfg.get("device")
            .and_then(|v| v.get("use_cpu"))
            .and_then(|v| v.as_bool())
            != Some(true),
        "screening requires CUDA"
    );
    let gpus = crate::gpu_ids(&cfg, get("--gpu"), get("--gpus"))?;
    let precision = crate::precision(&cfg, get("--precision"))?;
    let format = get("--input-format").unwrap_or("dekois").parse()?;
    let root = expand(get("--data-root").context("--data-root is required")?);
    ensure!(root.is_dir(), "missing dataset root {}", root.display());
    let out = expand(get("--out_dir").context("--out_dir is required")?);
    let aggregation: ScoreAggregation = cfg
        .get("score")
        .and_then(|s| s.get("aggregation"))
        .and_then(|v| v.as_str())
        .map(str::parse)
        .transpose()?
        .unwrap_or_default();
    let target_encoding = cosmol_dock_model::scoring::TargetEncoding::from_config(&sc)?;
    let metadata = json!({"docking": {"config": jc}, "ranker": {"config": sc}});
    let models = ModelConfig {
        precision,
        target_encoding,
        ..ModelConfig::docking(joint, ranker)
    };
    Ok(Some((
        ScreeningConfig {
            unbound,
            root,
            out,
            format,
            target: get("--target").map(str::to_string),
            max,
            options,
            ligand_batch,
            gpus,
            threads,
            models,
            auto_pose,
            metadata,
            aggregation,
        },
        warmup,
    )))
}
pub fn run(args: impl Iterator<Item = String>) -> Result<()> {
    if let Some((config, warmup)) = parse(args)? {
        if warmup {
            for &gpu in &config.gpus {
                crate::warmup::once(&config.models, gpu)?;
            }
        }
        cosmol_dock_model::screening::run(config)?;
    }
    Ok(())
}
