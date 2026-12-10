//! Model checkpoint loading and inference configuration.
use crate::{
    pocket_precision::PocketPrecisions,
    runtime::{RankerPrecision, Runtime},
    scoring::TargetEncoding,
};
use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Precision {
    #[default]
    Fp16,
    MixedFp16,
    Fp32,
}
impl Precision {
    pub fn flags(self) -> (bool, bool) {
        match self {
            Self::Fp16 => (true, true),
            Self::MixedFp16 => (true, false),
            Self::Fp32 => (false, false),
        }
    }
}
impl std::str::FromStr for Precision {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "fp16" | "pure-float16" => Ok(Self::Fp16),
            "float16" | "mixed-fp16" => Ok(Self::MixedFp16),
            "float32" | "fp32" => Ok(Self::Fp32),
            _ => bail!("precision must be fp16, float16 or float32"),
        }
    }
}

/// Checkpoint paths and inference settings.
/// Loading never enables GPU compilation. Opt in separately before loading.
#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub joint: PathBuf,
    /// None loads only Joint and its conformation head.
    pub ranker: Option<PathBuf>,
    pub precision: Precision,
    pub ranker_precision: RankerPrecision,
    pub target_encoding: TargetEncoding,
    pub pocket_precision: PocketPrecisions,
    /// Defaults to Joint, or its original .ckpt for strict FP32 pocket stages.
    pub pocket_checkpoint: Option<PathBuf>,
}
impl ModelConfig {
    pub fn docking(joint: impl Into<PathBuf>, ranker: impl Into<PathBuf>) -> Self {
        Self {
            ranker: Some(ranker.into()),
            ..Self::conformations(joint)
        }
    }
    pub fn conformations(joint: impl Into<PathBuf>) -> Self {
        Self {
            joint: joint.into(),
            ranker: None,
            precision: Precision::Fp16,
            ranker_precision: RankerPrecision::Fp32Strict,
            target_encoding: TargetEncoding::default(),
            pocket_precision: PocketPrecisions::default(),
            pocket_checkpoint: None,
        }
    }
    pub fn pocket_checkpoint(&self) -> PathBuf {
        self.pocket_checkpoint.clone().unwrap_or_else(|| {
            if self.pocket_precision.needs_fp32() {
                self.joint.with_extension("ckpt")
            } else {
                self.joint.clone()
            }
        })
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.joint.is_file(),
            "missing Joint weights: {}",
            self.joint.display()
        );
        ensure!(
            self.target_encoding.target_scale.is_finite()
                && self.target_encoding.target_scale > 0.0
                && self.target_encoding.target_offset.is_finite(),
            "invalid ranker target encoding"
        );
        if let Some(ranker) = &self.ranker {
            ensure!(
                ranker.is_file(),
                "missing ranker weights: {}",
                ranker.display()
            );
            let pocket = self.pocket_checkpoint();
            ensure!(
                pocket.is_file(),
                "missing pocket weights: {}",
                pocket.display()
            );
        }
        Ok(())
    }
    /// Load once on the thread that will execute inference, then reuse Runtime.
    pub fn load(&self, gpu: usize) -> Result<Runtime> {
        self.validate()?;
        ensure!(
            gpu <= u16::MAX as usize,
            "GPU index exceeds device index range"
        );
        let (half, pure) = self.precision.flags();
        if let Some(ranker) = &self.ranker {
            let mut runtime = Runtime::load_precision_with_ranker(
                &self.joint,
                ranker,
                gpu,
                half,
                pure,
                Some(self.ranker_precision),
            )?;
            runtime.set_ranker_target_encoding(self.target_encoding);
            runtime.configure_pocket_precision(&self.pocket_checkpoint(), self.pocket_precision)?;
            Ok(runtime)
        } else {
            Runtime::load_conformations(&self.joint, gpu, half, pure)
        }
    }
}
