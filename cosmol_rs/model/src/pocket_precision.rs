//! Independent blind-pocket precision controls, shared by CLI and Rust callers.
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PocketPrecision {
    #[default]
    Fp16,
    Fp32Strict,
}
impl std::str::FromStr for PocketPrecision {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "fp16" => Ok(Self::Fp16),
            "fp32" | "fp32-strict" => Ok(Self::Fp32Strict),
            _ => bail!("pocket precision must be fp16 or fp32-strict (fp32 is a strict alias)"),
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PocketPrecisions {
    pub predict: PocketPrecision,
    pub score: PocketPrecision,
}
impl PocketPrecisions {
    /// Per-stage CLI > combined CLI > per-stage config > combined config > FP16.
    pub fn from_config(
        config: &toml::Value,
        combined: Option<&str>,
        predict: Option<&str>,
        score: Option<&str>,
    ) -> Result<Self> {
        let pocket = config.get("pocket");
        let field = |key: &str| -> Result<Option<&str>> {
            pocket
                .and_then(|p| p.get(key))
                .map(|value| {
                    value
                        .as_str()
                        .ok_or_else(|| anyhow::anyhow!("pocket.{key} must be a precision string"))
                })
                .transpose()
        };
        let base = field("precision")?.unwrap_or("fp16").parse()?;
        let mut result = Self {
            predict: field("predict_precision")?
                .map(str::parse)
                .transpose()?
                .unwrap_or(base),
            score: field("score_precision")?
                .map(str::parse)
                .transpose()?
                .unwrap_or(base),
        };
        if let Some(value) = combined {
            let value = value.parse()?;
            result = Self {
                predict: value,
                score: value,
            };
        }
        if let Some(value) = predict {
            result.predict = value.parse()?;
        }
        if let Some(value) = score {
            result.score = value.parse()?;
        }
        Ok(result)
    }
    pub fn needs_fp32(self) -> bool {
        self.predict == PocketPrecision::Fp32Strict || self.score == PocketPrecision::Fp32Strict
    }
    pub(crate) fn bits(self) -> u8 {
        u8::from(self.predict == PocketPrecision::Fp32Strict)
            | (u8::from(self.score == PocketPrecision::Fp32Strict) << 1)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn config_and_cli_precedence() -> Result<()> {
        let config =
            toml::from_str("[pocket]\nprecision='fp16'\npredict_precision='fp32-strict'\n")?;
        assert_eq!(
            PocketPrecisions::from_config(&config, None, None, None)?.bits(),
            1
        );
        assert_eq!(
            PocketPrecisions::from_config(&config, Some("fp16"), None, None)?.bits(),
            0
        );
        assert_eq!(
            PocketPrecisions::from_config(&config, Some("fp32"), Some("fp16"), None)?.bits(),
            2
        );
        assert_eq!(
            PocketPrecisions::from_config(&config, None, None, Some("fp32-strict"))?.bits(),
            3
        );
        assert_eq!(
            PocketPrecisions::from_config(&toml::from_str("")?, None, None, None)?,
            PocketPrecisions::default()
        );
        assert!(PocketPrecisions::from_config(&config, Some("mixed"), None, None).is_err());
        assert!(
            PocketPrecisions::from_config(
                &toml::from_str("[pocket]\nprecision=32")?,
                None,
                None,
                None
            )
            .is_err()
        );
        Ok(())
    }
}
