//! Inference postprocessing shared by V5 and V6. Raw model outputs are separate.
use anyhow::{Result, ensure};
use burn::tensor::{FloatDType, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub const SOFTPLUS_BETA: f32 = 10.0;
pub const CHIRALITY_THRESHOLD: f32 = 0.3;
pub const CHIRALITY_FACTOR: f32 = 0.7;

/// Official supervision encoding: raw = target_scale * target + target_offset.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct TargetEncoding {
    pub target_scale: f32,
    pub target_offset: f32,
}
impl Default for TargetEncoding {
    fn default() -> Self {
        Self {
            target_scale: 1.0,
            target_offset: 0.0,
        }
    }
}
impl TargetEncoding {
    pub fn from_config(config: &toml::Value) -> Result<Self> {
        let output = config.get("model").and_then(|v| v.get("output"));
        let number = |name, default| -> Result<f32> {
            let Some(value) = output.and_then(|v| v.get(name)) else {
                return Ok(default);
            };
            Ok(value
                .as_float()
                .or_else(|| value.as_integer().map(|x| x as f64))
                .ok_or_else(|| anyhow::anyhow!("invalid {name}"))? as f32)
        };
        let value = Self {
            target_scale: number("target_scale", 1.0)?,
            target_offset: number("target_offset", 0.0)?,
        };
        ensure!(
            value.target_scale.is_finite()
                && value.target_scale > 0.0
                && value.target_offset.is_finite(),
            "invalid ranker target encoding"
        );
        Ok(value)
    }
    pub fn decode(self, raw: Tensor<2>) -> Tensor<2> {
        // Official casts the raw head output to FP32 before affine decoding.
        (raw.cast(FloatDType::F32) - self.target_offset) / self.target_scale
    }
    pub fn protocol_with_penalty(self, enabled: bool) -> Value {
        let mut order = Vec::new();
        let mut value = json!({
            "version": 4,
            "model_output": "raw",
            "transform": {"name": "softplus", "beta": SOFTPLUS_BETA},
            "chirality_penalty": {"enabled": enabled, "loss_threshold": CHIRALITY_THRESHOLD, "factor": CHIRALITY_FACTOR}
        });
        if self.target_scale != 1.0 || self.target_offset != 0.0 {
            value["target_encoding"] = json!(self);
            order.push("decode_target");
        }
        order.push("softplus");
        if enabled {
            order.push("chirality_penalty");
        }
        value["order"] = json!(order);
        value
    }
}

/// Stable Softplus(beta=10), applied exactly once before chirality penalties.
pub fn softplus(raw: Tensor<2>) -> Tensor<2> {
    burn::tensor::activation::relu(raw.clone())
        + (-raw.abs() * SOFTPLUS_BETA).exp().log1p() / SOFTPLUS_BETA
}

/// `score` has already passed through Softplus in PoseRanker::score*.
pub fn apply_chirality_penalty(score: f32, loss: f32) -> f32 {
    if loss > CHIRALITY_THRESHOLD {
        score * CHIRALITY_FACTOR
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};
    #[test]
    fn chirality_penalty_is_optional_after_softplus() {
        let default = TargetEncoding::default().protocol_with_penalty(false);
        assert_eq!(default["chirality_penalty"]["enabled"], false);
        assert_eq!(default["order"], json!(["softplus"]));
        let enabled = TargetEncoding::default().protocol_with_penalty(true);
        assert_eq!(enabled["chirality_penalty"]["enabled"], true);
        assert_eq!(enabled["order"], json!(["softplus", "chirality_penalty"]));
        assert_eq!(apply_chirality_penalty(1.0, 0.3), 1.0);
        assert_eq!(apply_chirality_penalty(1.0, 0.31), 0.7);
    }
    #[test]
    fn target_encoding_decodes_half_head_in_float32() -> Result<()> {
        let config: toml::Value =
            toml::from_str("[model.output]\ntarget_scale=100.0\ntarget_offset=-50.0")?;
        let encoding = TargetEncoding::from_config(&config)?;
        let raw = Tensor::<2>::from_data(
            TensorData::new(vec![-100.0f32, -50.0, 0.0, 50.0, 100.0], [5, 1]),
            &Device::flex(),
        )
        .cast(FloatDType::F16);
        let decoded = encoding.decode(raw);
        assert_eq!(decoded.dtype(), burn::tensor::DType::F32);
        assert_eq!(
            crate::network::download(decoded),
            vec![-0.5, 0.0, 0.5, 1.0, 1.5]
        );
        assert_eq!(
            encoding.protocol_with_penalty(false)["order"],
            json!(["decode_target", "softplus"])
        );
        Ok(())
    }
    #[test]
    fn invalid_encoding_is_rejected() -> Result<()> {
        for value in ["0", "-1.0", "nan", "inf", "'100'"] {
            let config = toml::from_str(&format!("[model.output]\ntarget_scale={value}"))?;
            assert!(TargetEncoding::from_config(&config).is_err());
        }
        Ok(())
    }
}
