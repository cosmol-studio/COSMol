//! Bounded CPU preparation / GPU inference pipeline for virtual screening.
use crate::ModelConfig;
use crate::conformation::ConformerOptions;
use crate::{COSMol, DockingOptions, Timings};
use anyhow::{Context, Result, ensure};
use cosmol_dock_utils::{
    Point, PreparedDocking, PreparedProtein, chemistry,
    screening::{self, InputFormat, PreparedScreeningRecord as Input, ScoreAggregation},
};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
pub const IMPLEMENTATION: &str = "cosmol-burn-screen-v2";

pub fn aggregation_protocol(aggregation: ScoreAggregation) -> Value {
    match aggregation {
        ScoreAggregation::Max => json!({"name": "max"}),
        ScoreAggregation::TopkMean => json!({"name": "topk_mean", "k": screening::RANKER_TOP_K}),
    }
}
pub fn file_sha256(path: &Path) -> Result<String> {
    let mut f = BufReader::new(File::open(path)?);
    let mut buf = [0u8; 65536];
    let mut hash = Sha256::new();
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn json_hash(value: &impl Serialize) -> Result<String> {
    struct DigestWriter<'a>(&'a mut Sha256);
    impl Write for DigestWriter<'_> {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.update(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut hash = Sha256::new();
    {
        let mut writer = BufWriter::with_capacity(65536, DigestWriter(&mut hash));
        serde_json::to_writer(&mut writer, value)?;
        writer.flush()?;
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn atomic_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let mut f = BufWriter::new(File::create(&tmp)?);
    serde_json::to_writer(&mut f, value)?;
    f.write_all(b"\n")?;
    f.flush()?;
    drop(f);
    fs::rename(tmp, path)?;
    Ok(())
}
#[derive(Clone, Debug)]
pub struct ScreeningConfig {
    pub unbound: Option<ConformerOptions>,
    pub root: PathBuf,
    pub out: PathBuf,
    pub format: InputFormat,
    pub target: Option<String>,
    pub max: Option<usize>,
    pub options: DockingOptions,
    pub ligand_batch: usize,
    pub gpus: Vec<usize>,
    pub threads: usize,
    pub models: ModelConfig,
    pub auto_pose: bool,
    pub metadata: Value,
    pub aggregation: ScoreAggregation,
}
impl ScreeningConfig {
    pub fn inference_options(&self) -> ScreeningOptions {
        ScreeningOptions {
            options: self.options.clone(),
            unbound: self.unbound.clone(),
            auto_pose: self.auto_pose,
            aggregation: self.aggregation,
        }
    }
    /// Default screening: 40 poses, 50 steps, top-15 mean, GPU 0, resumable batches.
    /// Set `unbound` to save the optional free-conformer ensembles as well.
    pub fn new(models: ModelConfig, root: impl Into<PathBuf>, out: impl Into<PathBuf>) -> Self {
        Self {
            models,
            root: root.into(),
            out: out.into(),
            unbound: None,
            format: InputFormat::Dekois,
            target: None,
            max: None,
            options: DockingOptions {
                pose_batch_size: 640,
                ..DockingOptions::default()
            },
            ligand_batch: 32,
            gpus: vec![0],
            threads: 8,
            auto_pose: true,
            metadata: json!({}),
            aggregation: ScoreAggregation::default(),
        }
    }
    pub fn validate(&self) -> Result<()> {
        self.models.validate()?;
        ensure!(
            self.metadata.is_object(),
            "screening metadata must be an object"
        );
        ensure!(self.models.ranker.is_some(), "screening requires a ranker");
        ensure!(
            self.root.is_dir(),
            "missing dataset root {}",
            self.root.display()
        );
        ensure!(
            self.options.num_conformations > 0
                && self.options.steps > 0
                && self.options.pose_batch_size > 0
                && self.ligand_batch > 0
                && self.threads > 0
                && self.max != Some(0),
            "counts, threads and batch sizes must be positive"
        );
        ensure!(
            !self.gpus.is_empty()
                && self.gpus.iter().copied().collect::<HashSet<_>>().len() == self.gpus.len()
                && self.gpus.iter().all(|&g| g <= u16::MAX as usize),
            "GPU IDs must be nonempty, unique and in range"
        );
        if let Some(options) = &self.unbound {
            ensure!(
                self.options.num_conformations >= 5,
                "unbound support requires at least 5 docking poses"
            );
            ensure!(
                options.num_conformations > 0
                    && options.steps > 0
                    && options.atom_budget > 0
                    && options.temperature.is_finite()
                    && options.temperature > 0.0,
                "invalid unbound options"
            );
        }
        Ok(())
    }
    fn refresh_metadata(&mut self) -> Result<()> {
        // Always derive resume identity from the effective library settings.
        // CLI-provided architecture configs remain part of the same identity.
        let metadata = &mut self.metadata;
        metadata["implementation"] = json!(IMPLEMENTATION);
        metadata["scoring"] = self
            .models
            .target_encoding
            .protocol_with_penalty(self.options.chirality_penalty);
        metadata["ranker_aggregation"] = aggregation_protocol(self.aggregation);
        metadata["input_format"] = json!(self.format);
        metadata["unbound_support"] = json!(self.unbound.is_some());
        metadata["options"] = json!(self.options);
        metadata["ligand_batch_size"] = json!(self.ligand_batch);
        metadata["pose_batch_policy"] = json!(if self.auto_pose {
            "auto-memory-v1"
        } else {
            "fixed"
        });
        metadata["precision"] = json!(self.models.precision);
        metadata["fusion"] = json!(crate::fused::mode().as_str());
        metadata["pocket_center_definition"] = json!("reference heavy-atom coordinate mean");
        metadata["docking"]["checkpoint"] = json!(self.models.joint);
        metadata["docking"]["sha256"] = json!(file_sha256(&self.models.joint)?);
        let ranker = self
            .models
            .ranker
            .as_ref()
            .context("screening requires a ranker")?;
        metadata["ranker"]["checkpoint"] = json!(ranker);
        metadata["ranker"]["sha256"] = json!(file_sha256(ranker)?);
        let pocket = &self.models.joint;
        metadata["pocket"] = json!({"precision":self.models.precision.pocket_protocol(),"checkpoint":pocket,"sha256":metadata["docking"]["sha256"]});
        metadata["score_precision"] = json!("fp32-strict");
        if let Some(options) = &self.unbound {
            metadata["unbound_options"] = json!(options);
        } else if let Some(object) = metadata.as_object_mut() {
            object.remove("unbound_options");
        }
        Ok(())
    }
}
pub use cosmol_dock_utils::screening::{ScoreRow, write_results};

/// Options for one batch on a caller-owned COSMol instance.
#[derive(Clone, Debug)]
pub struct ScreeningOptions {
    pub options: DockingOptions,
    pub unbound: Option<ConformerOptions>,
    pub auto_pose: bool,
    pub aggregation: ScoreAggregation,
}
impl Default for ScreeningOptions {
    fn default() -> Self {
        Self {
            options: DockingOptions {
                pose_batch_size: 640,
                ..DockingOptions::default()
            },
            unbound: None,
            auto_pose: true,
            aggregation: ScoreAggregation::default(),
        }
    }
}

/// Does not load models, create threads, set global options, or parse CLI flags.
/// `output` receives NPZ archives only when unbound support is enabled.
pub fn infer_batch(
    model: &COSMol,
    inputs: &[Input],
    protein: &Arc<PreparedProtein>,
    center: Point,
    options: &ScreeningOptions,
    output: &Path,
) -> Result<(Vec<ScoreRow>, Timings)> {
    screening::validate_records(&inputs.iter().map(|i| i.record.clone()).collect::<Vec<_>>())?;
    ensure!(
        options.options.num_conformations > 0
            && options.options.steps > 0
            && options.options.pose_batch_size > 0,
        "counts and batch sizes must be positive"
    );
    if let Some(conf) = &options.unbound {
        ensure!(
            options.options.num_conformations >= 5
                && conf.num_conformations > 0
                && conf.steps > 0
                && conf.atom_budget > 0
                && conf.temperature.is_finite()
                && conf.temperature > 0.0,
            "invalid unbound options"
        );
    }
    let mut timings = Timings::default();
    let rows = infer_group(
        model,
        inputs,
        protein,
        center,
        options,
        &mut timings,
        output,
    )?;
    Ok((rows, timings))
}

#[derive(Debug, Serialize)]
pub struct ScreeningSummary {
    pub report: PathBuf,
    pub inferred: u64,
    pub scored: u64,
    pub failed: usize,
    pub seconds: f64,
    pub targets: Vec<Value>,
}

struct Job {
    id: usize,
    inputs: Vec<Input>,
    protein: Arc<PreparedProtein>,
    center: Point,
    checkpoint: PathBuf,
    log: PathBuf,
}
struct Response {
    id: usize,
    rows: Result<Vec<ScoreRow>>,
}
// Bound transient node/message work and dense GPU hit masks. This is a
// conservative shape estimate, not a claim to know a driver's free memory.
fn recommend_pose_batch(requested: usize, memory: Option<u64>, l: usize, p: usize) -> usize {
    let l = l.max(1) as u64;
    let p = p as u64;
    let protein_nodes = p.min(l.saturating_mul(12).saturating_add(128));
    let edges = l
        .saturating_mul(l)
        .saturating_add(2 * l * p.min(256))
        .saturating_add(8 * protein_nodes);
    let per_pose = edges
        .saturating_mul(2048)
        .saturating_add((l + protein_nodes).saturating_mul(8192))
        .saturating_add(4 * l * p)
        .max(1);
    let limit = ((memory.unwrap_or(16u64 << 30) / 2) / per_pose)
        .max(1)
        .min(requested as u64) as usize;
    [40, 80, 160, 320, 640]
        .into_iter()
        .filter(|&n| n <= limit)
        .next_back()
        .unwrap_or(limit)
}
fn pose_batch(
    model: &COSMol,
    inputs: &[Input],
    protein: &PreparedProtein,
    cfg: &ScreeningOptions,
) -> usize {
    if !cfg.auto_pose {
        return cfg.options.pose_batch_size;
    }
    let largest = inputs
        .iter()
        .filter_map(|r| r.ligand.as_ref())
        .map(|l| l.nodes().graph.elements.len())
        .max()
        .unwrap_or(1);
    recommend_pose_batch(
        cfg.options.pose_batch_size,
        model.total_device_memory().map(|bytes| {
            if model.precision.is_fp16() {
                bytes
            } else {
                bytes / 8
            }
        }),
        largest,
        protein.nodes().graph.elements.len(),
    )
}
fn metadata_matches(old: &Value, expected: &Value) -> Result<bool> {
    // Decode both through the same JSON path, including TOML f64 values.
    let mut expected: Value = serde_json::from_slice(&serde_json::to_vec(expected)?)?;
    let mut old = old.clone();
    // GPU partitioning changes no random initialization or mathematical input.
    // Permit reducing it after an OOM without discarding completed batches.
    for value in [&mut old, &mut expected] {
        if let Some(o) = value.as_object_mut() {
            o.remove("pose_batch_policy");
            // Screening always uses the reference pocket; these blind-pocket
            // stages are skipped, so their precision cannot change its scores.
            o.remove("pocket");
        }
        if let Some(o) = value.get_mut("options").and_then(Value::as_object_mut) {
            o.remove("pose_batch_size");
            // Screening always supplies a pocket center. This otherwise-unused
            // execution default must not invalidate completed batch checkpoints.
            o.remove("pocket_chunk_size");
        }
        if let Some(o) = value
            .get_mut("unbound_options")
            .and_then(Value::as_object_mut)
        {
            o.remove("atom_budget");
        }
    }
    Ok(old == expected)
}
fn infer_group(
    model: &COSMol,
    inputs: &[Input],
    protein: &Arc<PreparedProtein>,
    center: Point,
    cfg: &ScreeningOptions,
    timings: &mut Timings,
    output: &Path,
) -> Result<Vec<ScoreRow>> {
    let mut rows: Vec<_> = inputs
        .iter()
        .filter(|r| r.ligand.is_none())
        .map(|r| {
            ScoreRow::failed(
                &r.record,
                r.error.clone().unwrap_or_else(|| "invalid ligand".into()),
            )
        })
        .collect();
    let complexes: Vec<_> = inputs
        .iter()
        .filter_map(|r| {
            r.ligand.as_ref().map(|ligand| PreparedDocking {
                seed: None,
                name: format!("vs_{}", r.record.source_index),
                ligand: ligand.clone(),
                protein: protein.clone(),
                pocket_center: Some(center),
            })
        })
        .collect();
    let n_complexes = complexes.len();
    if n_complexes == 0 {
        return Ok(rows);
    }
    let mut options = cfg.options.clone();
    options.pose_batch_size = pose_batch(model, inputs, protein, cfg);
    options.seed = options
        .seed
        .checked_add(inputs[0].record.source_index as u64)
        .context("seed overflow")?;
    // A poisoned CUDA context cannot be repaired by retrying tensors in the same
    // process. Preserve finished checkpoints and propagate the original error.
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let batch = crate::DockingBatch::collate(complexes)?.into_device(model.gpu);
        model.dock(&batch, &options)
    }))
    .map_err(|e| {
        anyhow::anyhow!(
            "CUDA worker panicked: {}",
            e.downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| e.downcast_ref::<&str>().copied())
                .unwrap_or("unknown panic")
        )
    })?;
    match result {
        Ok((result, t)) => {
            timings.accumulate(&t);
            ensure!(result.len() == n_complexes, "docking result count mismatch");
            let valid: Vec<_> = inputs.iter().filter(|r| r.ligand.is_some()).collect();
            let mut free_inputs = vec![];
            let free = if let Some(conf) = &cfg.unbound {
                free_inputs = valid
                    .iter()
                    .map(|r| r.unbound.clone().context("missing explicit-H input"))
                    .collect::<Result<Vec<_>>>()?;
                let mut conf = conf.clone();
                // Separate deterministic stream so enabling support cannot change docking.
                conf.seed = options.seed.wrapping_add(0x636f6e666f726d73);
                let (free, t) = model.generate_conformers(&free_inputs, &conf)?;
                timings.accumulate(&t);
                Some(free)
            } else {
                None
            };
            for (i, (r, pred)) in valid.iter().zip(result).enumerate() {
                let mut scores = vec![f32::NAN; options.num_conformations];
                let mut coordinates = if free.is_some() {
                    vec![vec![]; options.num_conformations]
                } else {
                    vec![]
                };
                for p in pred.poses {
                    ensure!(
                        p.conformation_index < scores.len(),
                        "invalid conformation index"
                    );
                    scores[p.conformation_index] = p.score;
                    if free.is_some() {
                        coordinates[p.conformation_index] = p.coordinates;
                    }
                }
                ensure!(
                    scores.iter().all(|s| s.is_finite()),
                    "nonfinite screening scores"
                );
                let conformer_file = if let Some(free) = free.as_ref() {
                    let relative = format!("conformations/{:08}.npz", r.record.source_index);
                    cosmol_dock_utils::conformer_archive::write(
                        &output.join(&relative),
                        cosmol_dock_utils::conformer_archive::Archive {
                            mol_id: &r.record.mol_id,
                            smiles: &r.record.smiles,
                            docking: r.ligand.as_ref().unwrap(),
                            docking_coords: &coordinates,
                            scores: &scores,
                            free: &free_inputs[i],
                            free_coords: &free[i],
                        },
                    )?;
                    relative
                } else {
                    String::new()
                };
                let aggregate = cfg
                    .aggregation
                    .aggregate(&scores)
                    .context("empty or nonfinite screening scores")?;
                rows.push(ScoreRow {
                    mol_id: r.record.mol_id.clone(),
                    smiles: r.record.smiles.clone(),
                    ranker_score: Some(aggregate),
                    ranker_scores: scores,
                    status: "ok".into(),
                    source_index: r.record.source_index,
                    label: r.record.label,
                    original_id: r.record.original_id.clone(),
                    conformer_file,
                });
            }
        }
        Err(error) if crate::model::is_out_of_memory(&error) => {
            return Err(error).context("GPU memory exhausted after pose-batch backoff");
        }
        Err(error) if inputs.len() > 1 => {
            let mid = inputs.len() / 2;
            rows = infer_group(model, &inputs[..mid], protein, center, cfg, timings, output)?;
            rows.extend(infer_group(
                model,
                &inputs[mid..],
                protein,
                center,
                cfg,
                timings,
                output,
            )?);
            eprintln!("Isolated failed batch: {error:#}");
        }
        Err(error) => rows.push(ScoreRow::failed(&inputs[0].record, format!("{error:#}"))),
    }
    rows.sort_by_key(|r| r.source_index);
    Ok(rows)
}
struct Workers {
    tx: Option<SyncSender<Job>>,
    rx: Receiver<Response>,
    joins: Vec<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
}
fn execute_job(
    job: &Job,
    gpu: usize,
    model: &mut Option<COSMol>,
    cfg: &ScreeningConfig,
) -> Result<Vec<ScoreRow>> {
    let start = Instant::now();
    let mut timings = Timings::default();
    if job.inputs.iter().any(|v| v.ligand.is_some()) && model.is_none() {
        *model = Some(COSMol::load(&cfg.models, gpu)?);
    }
    let rows = if let Some(model) = model.as_ref() {
        infer_group(
            model,
            &job.inputs,
            &job.protein,
            job.center,
            &cfg.inference_options(),
            &mut timings,
            &job.log,
        )?
    } else {
        job.inputs
            .iter()
            .map(|r| ScoreRow::failed(&r.record, r.error.clone().unwrap()))
            .collect()
    };
    atomic_json(&job.checkpoint, &rows)?;
    let mut log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(job.log.join(format!("batches_cuda_{gpu}.jsonl")))?;
    serde_json::to_writer(
        &mut log,
        &json!({"batch_id":job.id,"gpu":gpu,"batch_size":job.inputs.len(),"ok":rows.iter().filter(|r|r.status=="ok").count(),"seconds":start.elapsed().as_secs_f64(),"timings":timings,"pose_batch_limit":model.as_ref().map(|model|pose_batch(model,&job.inputs,&job.protein,&cfg.inference_options())),"effective_pose_batch_limit":model.as_ref().map(|model|model.effective_pose_batch_size(pose_batch(model,&job.inputs,&job.protein,&cfg.inference_options()))),"conformer_pose_limit":model.as_ref().and_then(COSMol::learned_conformer_pose_limit),"pocket_chunk_limit":model.as_ref().and_then(COSMol::learned_pocket_chunk_limit),"memory_report":model.as_ref().map(COSMol::memory_report)}),
    )?;
    log.write_all(b"\n")?;
    Ok(rows)
}
fn worker(
    gpu: usize,
    rx: Arc<Mutex<Receiver<Job>>>,
    results: mpsc::Sender<Response>,
    cfg: Arc<ScreeningConfig>,
    cancel: Arc<AtomicBool>,
) {
    let mut model = None;
    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let message = rx.lock().unwrap().recv();
        let Ok(job) = message else {
            break;
        };
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            execute_job(&job, gpu, &mut model, &cfg)
        }))
        .map_err(|p| {
            anyhow::anyhow!(
                "GPU {gpu} worker panicked: {}",
                p.downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| p.downcast_ref::<&str>().copied())
                    .unwrap_or("unknown panic")
            )
        })
        .and_then(|v| v);
        let fatal = result.is_err();
        if fatal {
            cancel.store(true, Ordering::Relaxed);
        }
        let _ = results.send(Response {
            id: job.id,
            rows: result,
        });
        if fatal {
            break;
        }
    }
}
impl Workers {
    fn new(cfg: Arc<ScreeningConfig>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<Job>((cfg.gpus.len() * 2).max(1));
        let rx = Arc::new(Mutex::new(rx));
        let (results, received) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut joins = vec![];
        for &gpu in &cfg.gpus {
            let rx = rx.clone();
            let results = results.clone();
            let cfg = cfg.clone();
            let cancel = cancel.clone();
            joins.push(thread::spawn(move || worker(gpu, rx, results, cfg, cancel)));
        }
        drop(rx);
        drop(results);
        Self {
            tx: Some(tx),
            rx: received,
            joins,
            cancel,
        }
    }
}
impl Drop for Workers {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.tx.take();
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
    }
}
fn process_target(path: &Path, cfg: &ScreeningConfig, pool: &Workers) -> Result<usize> {
    let started = Instant::now();
    let mut target = screening::load_target(path, cfg.format)?;
    if let Some(n) = cfg.max {
        target.records.truncate(n);
    }
    screening::validate_records(&target.records)?;
    let dir = cfg.out.join(&target.name);
    fs::create_dir_all(&dir)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".screening.lock"))?;
    lock.try_lock()
        .context("target output is in use by another process")?;
    let mut metadata = cfg.metadata.clone();
    metadata["protein_sha256"] = json!(file_sha256(&target.protein_path)?);
    metadata["reference_sha256"] = json!(file_sha256(&target.reference_path)?);
    metadata["pocket_center"] = json!(target.center);
    metadata["ligands_sha256"] = json!(json_hash(&target.records)?);
    metadata["num_ligands"] = json!(target.records.len());
    let manifest = dir.join("run.json");
    if manifest.exists() {
        let old: Value = serde_json::from_reader(File::open(&manifest)?)?;
        ensure!(
            metadata_matches(&old, &metadata)?,
            "run settings, scoring protocol or inputs changed; choose a new --out_dir: {}",
            dir.display()
        );
    } else {
        ensure!(
            !dir.join("scores.csv").exists() && !dir.join("batches").exists(),
            "existing scores/checkpoints have no run.json; choose a new --out_dir"
        );
        atomic_json(&manifest, &metadata)?;
    }
    let checkpoint_dir = dir.join("batches");
    fs::create_dir_all(&checkpoint_dir)?;
    let mut all_rows = Vec::with_capacity(target.records.len());
    let mut missing = vec![];
    for (id, records) in target.records.chunks(cfg.ligand_batch).enumerate() {
        let p = checkpoint_dir.join(format!("{id:08}.json"));
        if p.exists() {
            let rows: Vec<ScoreRow> = serde_json::from_reader(File::open(&p)?)?;
            if rows.len() == records.len()
                && rows.iter().zip(records).all(|(a, b)| {
                    a.matches_with_aggregation(b, cfg.options.num_conformations, cfg.aggregation)
                        && (cfg.unbound.is_none()
                            || (a.conformer_file
                                == format!("conformations/{:08}.npz", b.source_index)
                                && cosmol_dock_utils::conformer_archive::complete(
                                    &dir.join(&a.conformer_file),
                                )))
                })
            {
                all_rows.extend(rows);
                continue;
            }
        }
        missing.push((id, records, p));
    }
    let reused = all_rows.len();
    if missing.is_empty() {
        write_results(&dir.join("scores.csv"), &all_rows)?;
        atomic_json(
            &dir.join("last_run.json"),
            &json!({"target":target.name,"records":target.records.len(),"reused":reused,"inferred":0,"scored":0,"failed":0,"seconds":started.elapsed().as_secs_f64()}),
        )?;
        println!(
            "[SKIP] {} already complete: {} ligands",
            target.name,
            all_rows.len()
        );
        return Ok(0);
    }
    let protein = Arc::new(PreparedProtein::without_backbone_edges(
        chemistry::protein(&target.protein_path)?,
    )?);
    let total_jobs = missing.len();
    let mut sent = 0;
    for (id, records, checkpoint) in missing {
        if pool.cancel.load(Ordering::Relaxed) {
            break;
        }
        let inputs = screening::prepare_records(records, cfg.unbound.is_some());
        let job = Job {
            id,
            inputs,
            protein: protein.clone(),
            center: target.center,
            checkpoint,
            log: dir.clone(),
        };
        if pool.tx.as_ref().unwrap().send(job).is_err() {
            break;
        }
        sent += 1;
    }
    let mut failure = None;
    for _ in 0..sent {
        let response = pool
            .rx
            .recv()
            .context("GPU workers exited before completing target")?;
        match response.rows {
            Ok(rows) => {
                println!(
                    "{} batch {} complete ({}/{} rows)",
                    target.name,
                    response.id,
                    all_rows.len() + rows.len(),
                    target.records.len()
                );
                all_rows.extend(rows);
            }
            Err(error) => {
                failure = Some(error);
                break;
            }
        }
    }
    if let Some(e) = failure {
        return Err(e).context("screening worker failed; completed batches remain checkpointed");
    }
    ensure!(
        sent == total_jobs && !pool.cancel.load(Ordering::Relaxed),
        "screening workers stopped; completed batches remain checkpointed"
    );
    ensure!(
        all_rows.len() == target.records.len(),
        "screening result count mismatch"
    );
    let failed = all_rows.iter().filter(|r| r.status != "ok").count();
    write_results(&dir.join("scores.csv"), &all_rows)?;
    let seconds = started.elapsed().as_secs_f64();
    atomic_json(
        &dir.join("last_run.json"),
        &json!({"target":target.name,"records":target.records.len(),"reused":reused,"inferred":target.records.len()-reused,"scored":target.records.len()-reused-failed,"failed":failed,"seconds":seconds,"new_ligands_per_second":(target.records.len()-reused-failed)as f64/seconds}),
    )?;
    println!(
        "Saved {} ({} failed)",
        dir.join("scores.csv").display(),
        failed
    );
    Ok(failed)
}
pub fn run(mut cfg: ScreeningConfig) -> Result<ScreeningSummary> {
    cfg.validate()?;
    cfg.refresh_metadata()?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build()?;
    pool.install(|| run_inner(cfg))
}

fn run_inner(cfg: ScreeningConfig) -> Result<ScreeningSummary> {
    let started = Instant::now();
    let targets = screening::discover_targets(&cfg.root, cfg.format, cfg.target.as_deref())?;
    let cfg = Arc::new(cfg);
    let pool = Workers::new(cfg.clone());
    let mut failed = 0usize;
    let mut completed = vec![];
    let result = (|| -> Result<()> {
        for path in targets {
            failed += process_target(&path, &cfg, &pool)
                .with_context(|| format!("target {}", path.display()))?;
            let name = path.file_name().context("target name")?;
            completed.push(serde_json::from_reader::<_, Value>(File::open(
                cfg.out.join(name).join("last_run.json"),
            )?)?);
        }
        ensure!(
            failed == 0,
            "{failed} ligands failed; details retained in scores.csv"
        );
        Ok(())
    })();
    drop(pool);
    let seconds = started.elapsed().as_secs_f64();
    let inferred: u64 = completed
        .iter()
        .map(|v| v["inferred"].as_u64().unwrap_or(0))
        .sum();
    let scored: u64 = completed
        .iter()
        .map(|v| v["scored"].as_u64().unwrap_or(0))
        .sum();
    let report_dir = cfg.out.join("runs");
    fs::create_dir_all(&report_dir)?;
    // Independent invocations may screen different targets under one output
    // root. A unique report avoids a shared summary/temp-file collision.
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let report = report_dir.join(format!("{stamp}-{}.json", std::process::id()));
    atomic_json(
        &report,
        &json!({"implementation":IMPLEMENTATION,"scoring":cfg.metadata["scoring"],"ranker_aggregation":aggregation_protocol(cfg.aggregation),"pocket":cfg.metadata.get("pocket"),"status":if result.is_ok(){"ok"}else{"failed"},"error":result.as_ref().err().map(|e|format!("{e:#}")),"seconds":seconds,"new_ligands_per_second":scored as f64/seconds,"inferred":inferred,"scored":scored,"failed":failed,"gpus":cfg.gpus,"options":cfg.options,"ligand_batch_size":cfg.ligand_batch,"targets":completed}),
    )?;
    println!("Run summary: {}", report.display());
    result?;
    Ok(ScreeningSummary {
        report,
        inferred,
        scored,
        failed,
        seconds,
        targets: completed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adaptive_batch_and_metadata_roundtrip() -> Result<()> {
        let a = recommend_pose_batch(640, Some(80u64 << 30), 38, 5519);
        let t = recommend_pose_batch(640, Some(16u64 << 30), 38, 5519);
        assert_eq!(a, 640);
        assert!(t < a && t > 0);
        assert!(recommend_pose_batch(640, Some(16u64 << 30), 1000, 5519) < t);
        assert!(recommend_pose_batch(40, Some(80u64 << 30), 38, 5519) <= 40);
        let value = json!({"number":0.0000035f64,"options":{"steps":50}});
        let disk: Value = serde_json::from_slice(&serde_json::to_vec(&value)?)?;
        assert!(metadata_matches(&disk, &value)?);
        let mut execution_change = value.clone();
        execution_change["options"]["pose_batch_size"] = json!(320);
        execution_change["options"]["pocket_chunk_size"] = json!(256);
        execution_change["pose_batch_policy"] = json!("fixed");
        assert!(metadata_matches(&disk, &execution_change)?);
        let mut uncorrected = value.clone();
        uncorrected["options"]["correct_prior_chirality"] = json!(false);
        let mut corrected = value.clone();
        corrected["options"]["correct_prior_chirality"] = json!(true);
        assert!(!metadata_matches(&uncorrected, &corrected)?);
        assert!(!metadata_matches(&disk, &uncorrected)?);
        let mut penalized = value.clone();
        penalized["options"]["chirality_penalty"] = json!(true);
        let mut unpenalized = value.clone();
        unpenalized["options"]["chirality_penalty"] = json!(false);
        assert!(!metadata_matches(&penalized, &unpenalized)?);
        assert!(!metadata_matches(&disk, &unpenalized)?);
        let mut pocket_change = value.clone();
        pocket_change["pocket"] = json!({"precision":{"predict":"fp32-strict","score":"fp32-strict"},"checkpoint":"Joint_all_v6.2.ckpt","sha256":"unused-for-reference-pocket"});
        assert!(metadata_matches(&disk, &pocket_change)?);

        let changed = json!({"number":0.0000035f64,"options":{"steps":51}});
        assert!(!metadata_matches(&disk, &changed)?);
        let free = json!({"unbound_support":true,"unbound_options":{"num_conformations":20,"temperature":2.0,"atom_budget":128000}});
        let mut other = free.clone();
        other["unbound_options"]["atom_budget"] = json!(1);
        assert!(metadata_matches(&free, &other)?);
        other["unbound_options"]["temperature"] = json!(1.0);
        assert!(!metadata_matches(&free, &other)?);
        let current = json!({"implementation":IMPLEMENTATION,
            "scoring":crate::scoring::TargetEncoding::default().protocol_with_penalty(false),
            "ranker_aggregation":aggregation_protocol(ScoreAggregation::TopkMean)});
        let disk: Value = serde_json::from_slice(&serde_json::to_vec(&current)?)?;
        assert!(metadata_matches(&disk, &current)?);
        // Even an old single-pose cache (where max == mean) must be rejected.
        let old = json!({"implementation":"cosmol-burn-screen-v1"});
        assert!(!metadata_matches(&old, &current)?);
        for pointer in [
            "/scoring/transform/beta",
            "/scoring/chirality_penalty/factor",
            "/ranker_aggregation/k",
        ] {
            let mut changed = current.clone();
            *changed.pointer_mut(pointer).unwrap() = json!(1);
            assert!(!metadata_matches(&changed, &current)?);
        }
        let mut missing_protocol = current.clone();
        missing_protocol.as_object_mut().unwrap().remove("scoring");
        assert!(!metadata_matches(&missing_protocol, &current)?);
        Ok(())
    }
}
