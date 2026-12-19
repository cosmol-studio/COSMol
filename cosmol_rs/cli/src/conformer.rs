//! Standalone, receptor-free conformation generation. Shares the screening engine.
use super::{existing, expand};
use anyhow::{Context, Result, bail, ensure};
use cosmol_dock_model::{conformation::ConformerOptions, runtime::Timings};
use cosmol_dock_utils::{chemistry, output};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    time::Instant,
};

const HELP: &str = "cosmol_rs conformer -c config/dock_config.toml \
  --ligand_description 'CCO' --out_dir output/conformers
Inputs: --ligand_description SMILES|FILE.sdf|FILE.mol2, or --ligand_csv FILE.csv
CSV columns: ligand_name (optional), ligand_description (required)
Options: --num_conformations 40 --steps 50 --flow_temperature 1.0
  --batch_size 32 --atom_budget 128000 --seed 42 --threads 8 --gpu 0
  --precision fp16|float16|float32 --fusion fused|unfused
  --source-root PATH --joint-checkpoint PATH --no-add-hydrogens
Hydrogens are added by default. --no-add-hydrogens uses input atoms as supplied,
skipping both hydrogen removal and addition.
Output: 0.sdf, 1.sdf, ... aligned to the first conformer;
  CSV inputs have one subdirectory per ligand. run.json records the run.
Conformer generation requires only Joint and produces no docking scores.
GPU kernels compile automatically when needed and are cached.";

fn options(values: &HashMap<String, String>) -> Result<ConformerOptions> {
    let defaults = ConformerOptions::standalone();
    let options = ConformerOptions {
        num_conformations: number(values, "--num_conformations", defaults.num_conformations)?,
        steps: number(values, "--steps", defaults.steps)?,
        temperature: values
            .get("--flow_temperature")
            .map(String::as_str)
            .unwrap_or("1.0")
            .parse()?,
        atom_budget: number(values, "--atom_budget", 128000)?,
        seed: values
            .get("--seed")
            .map(String::as_str)
            .unwrap_or("42")
            .parse()?,
    };
    ensure!(
        options.num_conformations > 0
            && options.steps > 0
            && options.atom_budget > 0
            && options.temperature.is_finite()
            && options.temperature > 0.0,
        "counts and flow_temperature must be positive and finite"
    );
    Ok(options)
}

fn number(values: &HashMap<String, String>, key: &str, default: usize) -> Result<usize> {
    Ok(values
        .get(key)
        .map(|s| s.parse())
        .transpose()
        .with_context(|| format!("invalid {key}"))?
        .unwrap_or(default))
}

fn records(values: &HashMap<String, String>, source: &Path) -> Result<Vec<(String, String)>> {
    ensure!(
        values.contains_key("--ligand_csv") != values.contains_key("--ligand_description"),
        "supply exactly one of --ligand_description and --ligand_csv"
    );
    let records = if let Some(csv) = values.get("--ligand_csv") {
        #[derive(Deserialize)]
        struct Row {
            ligand_name: Option<String>,
            ligand_description: String,
        }
        let mut records = vec![];
        for (i, row) in csv::Reader::from_path(existing(source, csv)?)?
            .deserialize::<Row>()
            .enumerate()
        {
            let row = row.with_context(|| format!("read ligand CSV row {}", i + 1))?;
            let name = row
                .ligand_name
                .filter(|v| !v.trim().is_empty())
                .unwrap_or_else(|| format!("ligand_{}", i + 1));
            records.push((
                name.trim().to_owned(),
                row.ligand_description.trim().to_owned(),
            ));
        }
        records
    } else {
        vec![(
            "ligand".to_owned(),
            values["--ligand_description"].trim().to_owned(),
        )]
    };
    ensure!(!records.is_empty(), "no ligands supplied");
    let mut names = HashSet::new();
    for (name, description) in &records {
        ensure!(
            !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\']),
            "ligand_name must be a directory name: {name}"
        );
        ensure!(names.insert(name), "duplicate ligand_name {name}");
        ensure!(
            !description.is_empty(),
            "empty ligand_description for {name}"
        );
    }
    Ok(records)
}

pub fn run(args: Vec<String>) -> Result<()> {
    let started = Instant::now();
    let mut args = args.into_iter();
    let mut values = HashMap::new();
    let mut allow_compile = true;
    let mut no_add_hydrogens = false;
    while let Some(key) = args.next() {
        match key.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            "--allow-compile" => allow_compile = true,
            "--no-add-hydrogens" => no_add_hydrogens = true,
            _ => {
                ensure!(
                    matches!(
                        key.as_str(),
                        "-c" | "--config"
                            | "--ligand_description"
                            | "--ligand_csv"
                            | "--out_dir"
                            | "--num_conformations"
                            | "--steps"
                            | "--flow_temperature"
                            | "--batch_size"
                            | "--atom_budget"
                            | "--seed"
                            | "--threads"
                            | "--gpu"
                            | "--precision"
                            | "--fusion"
                            | "--source-root"
                            | "--joint-checkpoint"
                    ),
                    "unknown conformer argument {key}"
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
    let options = options(&values)?;
    let batch_size = number(&values, "--batch_size", 32)?;
    let threads = number(&values, "--threads", 8)?;
    ensure!(
        batch_size > 0 && threads > 0,
        "batch_size and threads must be positive"
    );
    let config_path = expand(
        values
            .get("--config")
            .map(String::as_str)
            .unwrap_or("config/dock_config.toml"),
    );
    let cfg: toml::Value = toml::from_str(
        &fs::read_to_string(&config_path)
            .with_context(|| format!("read {}", config_path.display()))?,
    )?;
    let config_root = config_path
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new("."));
    let source = match values.get("--source-root") {
        Some(path) => expand(path),
        None => {
            let path = expand(
                cfg.get("source_root")
                    .and_then(toml::Value::as_str)
                    .unwrap_or("."),
            );
            if path.is_absolute() {
                path
            } else {
                config_root.join(path)
            }
        }
    };
    let records = records(&values, &source)?;
    let model_config = cfg
        .get("docking_joint")
        .and_then(|v| v.get("config"))
        .and_then(toml::Value::as_str)
        .context("missing Joint model config")?;
    let model_path =
        existing(config_root, model_config).or_else(|_| existing(&source, model_config))?;
    let jc: toml::Value = toml::from_str(&fs::read_to_string(model_path)?)?;
    let backbone = &jc["model"]["backbone"];
    ensure!(
        jc["model"]["input_dim"].as_integer() == Some(128)
            && jc["model"]["backbone"]["num_layers"].as_integer() == Some(8)
            && jc["model"]["backbone"]["conf_num_layers"].as_integer() == Some(8)
            && jc["model"]["backbone"]["radius_cutoff"].as_float() == Some(8.0)
            && jc["model"]["backbone"]["normalization"].as_str() == Some("postDyt")
            && jc["dataset"]["conf"]["radius_cutoff"].as_float() == Some(8.0)
            && jc["model"]["output"]["conf"]["name"].as_str() == Some("Conformation_generation"),
        "unsupported conformation model configuration"
    );
    ensure!(
        backbone.get("use_dyt").is_none()
            && backbone
                .get("without_vec_attn")
                .and_then(toml::Value::as_bool)
                != Some(true)
            && backbone.get("wo_cross").and_then(toml::Value::as_bool) != Some(true),
        "unsupported optional backbone variant"
    );
    let joint = existing(
        &source,
        values
            .get("--joint-checkpoint")
            .map(String::as_str)
            .or_else(|| jc["paths"]["checkpoint"].as_str())
            .context("missing Joint checkpoint")?,
    )?;
    let gpu = number(
        &values,
        "--gpu",
        cfg.get("device")
            .and_then(|v| v.get("gpus"))
            .and_then(toml::Value::as_array)
            .and_then(|v| v.first())
            .and_then(toml::Value::as_integer)
            .unwrap_or(1)
            .try_into()?,
    )?;
    let precision = values
        .get("--precision")
        .map(String::as_str)
        .or_else(|| cfg.get("precision").and_then(toml::Value::as_str))
        .unwrap_or("fp16");
    let (half, pure) = match precision {
        "fp16" | "pure-float16" => (true, true),
        "float16" => (true, false),
        "float32" => (false, false),
        _ => bail!("unsupported precision {precision}"),
    };
    let fusion = values
        .get("--fusion")
        .map(String::as_str)
        .or_else(|| cfg.get("fusion").and_then(toml::Value::as_str))
        .unwrap_or("fused");
    if values.contains_key("--fusion") || std::env::var_os("COSMOL_FUSION").is_none() {
        cosmol_dock_model::fused::configure(cosmol_dock_model::fused::Mode::parse(fusion)?)?;
    }
    if allow_compile {
        cosmol_dock_model::allow_compilation();
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let out = expand(
        values
            .get("--out_dir")
            .map(String::as_str)
            .unwrap_or("output/conformers"),
    );
    fs::create_dir_all(&out)?;
    let mut runtime = None;
    let mut timings = Timings::default();
    let mut preprocess_seconds = 0.0;
    let mut load_seconds = 0.0;
    let mut output_seconds = 0.0;
    let mut completed = vec![];
    let mut failures = vec![];
    for (batch, entries) in records.chunks(batch_size).enumerate() {
        let prep = Instant::now();
        let mut inputs = vec![];
        let mut valid = vec![];
        for (name, description) in entries {
            match chemistry::unbound_description(&source, description, no_add_hydrogens) {
                Ok(input) => {
                    inputs.push(input);
                    valid.push((name, description));
                }
                Err(error) => {
                    eprintln!("Failed to prepare {name}: {error:#}");
                    failures.push(
                        json!({"name": name, "input": description, "error": format!("{error:#}")}),
                    );
                }
            }
        }
        preprocess_seconds += prep.elapsed().as_secs_f64();
        if inputs.is_empty() {
            continue;
        }
        if runtime.is_none() {
            let load = Instant::now();
            let mut models = cosmol_dock_model::ModelConfig::conformations(&joint);
            models.precision = if pure {
                cosmol_dock_model::Precision::Fp16
            } else if half {
                cosmol_dock_model::Precision::MixedFp16
            } else {
                cosmol_dock_model::Precision::Fp32
            };
            cosmol_rs::warmup::once(&models, gpu);
            runtime = Some(models.load(gpu)?);
            load_seconds = load.elapsed().as_secs_f64();
        }
        let mut batch_options = options.clone();
        batch_options.seed = options.seed.wrapping_add((batch * batch_size) as u64);
        let (predictions, timing) = runtime
            .as_ref()
            .unwrap()
            .infer_conformations(&inputs, &batch_options)?;
        timings.accumulate(&timing);
        ensure!(
            predictions.len() == inputs.len(),
            "generated ligand count mismatch"
        );
        let write = Instant::now();
        for (((name, description), input), mut poses) in
            valid.into_iter().zip(&inputs).zip(predictions)
        {
            ensure!(
                poses.len() == options.num_conformations,
                "generated conformer count mismatch"
            );
            let directory = if values.contains_key("--ligand_csv") {
                out.join(name)
            } else {
                out.clone()
            };
            output::write_conformers(&directory, input, &mut poses)?;
            completed.push(json!({"name":name,"input":description,"atoms":input.ligand.graph.elements.len(),
                "heavy_atoms":input.heavy_indices.len(),"conformations":poses.len(),"directory":directory}));
            println!(
                "Saved {} conformers -> {}",
                poses.len(),
                directory.display()
            );
        }
        output_seconds += write.elapsed().as_secs_f64();
    }
    let manifest = json!({"task":"conformer","status":if failures.is_empty(){"ok"}else{"failed"},
        "options":options,"batch_size":batch_size,"gpu":gpu,"precision":precision,
        "fusion":cosmol_dock_model::fused::mode().as_str(),"weights":[joint],"compilation_allowed":allow_compile,
        "alignment":"all-atoms-to-first/proper-rotation",
        "no_add_hydrogens":no_add_hydrogens,
        "preprocess_seconds":preprocess_seconds,"load_seconds":load_seconds,"output_seconds":output_seconds,
        "total_seconds":started.elapsed().as_secs_f64(),"timings":{
            "conformation_seconds":timings.conformation_seconds,"graph_seconds":timings.graph_seconds,
            "model_seconds":timings.model_seconds,"oom_retries":timings.conformation_oom_retries},
        "ligands":completed,"failures":failures});
    fs::write(out.join("run.json"), serde_json::to_vec_pretty(&manifest)?)?;
    ensure!(
        failures.is_empty(),
        "{} ligands failed; see run.json",
        failures.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn standalone_defaults_do_not_change_screening_defaults() -> Result<()> {
        let defaults = options(&HashMap::new())?;
        assert_eq!(defaults.num_conformations, 40);
        assert_eq!(defaults.temperature, 1.0);
        assert_eq!(ConformerOptions::default().num_conformations, 20);
        assert_eq!(ConformerOptions::default().temperature, 2.0);
        assert!(
            options(&HashMap::from([(
                "--flow_temperature".into(),
                "NaN".into()
            )]))
            .is_err()
        );
        assert!(options(&HashMap::from([("--num_conformations".into(), "0".into())])).is_err());
        Ok(())
    }
    #[test]
    fn input_modes_are_exclusive() {
        assert!(records(&HashMap::new(), Path::new(".")).is_err());
        assert!(
            records(
                &HashMap::from([
                    ("--ligand_csv".into(), "unused.csv".into()),
                    ("--ligand_description".into(), "CCO".into())
                ]),
                Path::new(".")
            )
            .is_err()
        );
    }
}
