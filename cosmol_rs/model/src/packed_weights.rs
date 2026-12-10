//! Burnpack containing the final host tensor layout, plus CPU-side FP32 scalars.
use anyhow::{Context, Result, ensure};
use burn::tensor::TensorData;
use burn_pack::{Bytes, Reader, Tensor, Writer};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

pub struct PackedWeights {
    pub names: HashSet<String>,
    pub tensors: HashMap<String, TensorData>,
    pub output: Option<PathBuf>,
}

impl PackedWeights {
    pub fn read(path: &Path) -> Result<Self> {
        let reader = match std::env::var("COSMOL_WEIGHT_SOURCE").as_deref() {
            Ok("memory") => Reader::from_bytes(Bytes::from_bytes_vec(std::fs::read(path)?))?,
            #[cfg(feature = "embedded-weights")]
            Ok("embedded") => Reader::from_bytes(embedded(path)?)?,
            #[cfg(not(feature = "embedded-weights"))]
            Ok("embedded") => {
                anyhow::bail!("embedded source requires the embedded-weights feature")
            }
            _ => Reader::from_file(path)?,
        };
        ensure!(
            reader.metadata().get("layout").map(String::as_str) == Some("cosmol-pure-fp16-v1"),
            "unsupported packed weight layout"
        );
        let names = serde_json::from_str(
            reader
                .metadata()
                .get("checkpoint_keys")
                .context("missing checkpoint keys")?,
        )?;
        let tensors = reader
            .into_tensors()?
            .into_iter()
            .map(|t| {
                let (name, dtype, shape, _, bytes) = t.into_parts()?;
                Ok((name, TensorData::from_bytes(bytes, shape, dtype)))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            names,
            tensors,
            output: None,
        })
    }

    pub fn recording(names: HashSet<String>, output: PathBuf) -> Self {
        Self {
            names,
            tensors: HashMap::new(),
            output: Some(output),
        }
    }

    pub fn get(&self, name: &str) -> Result<TensorData> {
        self.tensors
            .get(name)
            .cloned()
            .with_context(|| format!("packed weights missing {name}"))
    }

    pub fn finish(self, pure: bool) -> Result<()> {
        let Some(output) = self.output else {
            return Ok(());
        };
        ensure!(pure, "packed weight export currently requires pure FP16");
        let tensors = self
            .tensors
            .into_iter()
            .map(|(name, data)| {
                let (bytes, shape, dtype) = data.into_parts();
                Tensor::new(name, dtype, shape, None, bytes)
            })
            .collect();
        Writer::new(tensors)
            .overwrite(false)
            .with_metadata("layout", "cosmol-pure-fp16-v1")
            .with_metadata("checkpoint_keys", &serde_json::to_string(&self.names)?)
            .write_to_file(&output)?;
        println!("PREPARED_WEIGHTS {}", output.display());
        Ok(())
    }
}

#[cfg(feature = "embedded-weights")]
fn embedded(path: &Path) -> Result<Bytes> {
    use burn::tensor::AllocationProperty;
    // Match Burnpack's tensor alignment, including when bytes live in .rodata.
    #[repr(align(256))]
    struct Aligned<const N: usize>([u8; N]);
    static JOINT: Aligned<{ include_bytes!(env!("COSMOL_EMBED_JOINT")).len() }> =
        Aligned(*include_bytes!(env!("COSMOL_EMBED_JOINT")));
    static RANKER: Aligned<{ include_bytes!(env!("COSMOL_EMBED_RANKER")).len() }> =
        Aligned(*include_bytes!(env!("COSMOL_EMBED_RANKER")));
    let bytes = match path.file_name().and_then(|s| s.to_str()) {
        Some("Joint_all_v5.bpk") => &JOINT.0[..],
        Some("Pose_ranker_v6.bpk") => &RANKER.0[..],
        _ => anyhow::bail!("no embedded weights for {}", path.display()),
    };
    Ok(Bytes::from_shared(
        bytes::Bytes::from_static(bytes),
        AllocationProperty::Other,
    ))
}
