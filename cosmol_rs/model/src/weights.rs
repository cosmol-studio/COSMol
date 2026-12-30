use anyhow::{Context, Result, ensure};
use burn::tensor::{DType, Device, Tensor, TensorData};
use half::{f16, slice::HalfFloatSliceExt};
use pytorch_reader::PytorchReader;
use std::{
    collections::{HashMap, HashSet},
    path::Path,
};

/// Parameters produced by [`prepare_joint`] or [`prepare_ranker`], including
/// FP32 host coefficients. Preserve names, dtypes, shapes and data together.
/// Grouped projections and matrix layouts differ from the raw checkpoint.
pub type NamedTensors = HashMap<String, TensorData>;

/// A model component can be initialized from a checkpoint or prepared tensors.
/// The latter must match the model precision and the selected interaction layout.
pub(crate) enum WeightSource<C> {
    Checkpoint(C),
    Prepared(NamedTensors),
}

pub(crate) fn host_data(values: Vec<f32>, shape: Vec<usize>, fp16: bool) -> TensorData {
    if fp16 {
        let mut converted = vec![f16::ZERO; values.len()];
        converted.convert_from_f32_slice(&values);
        TensorData::new(converted, shape)
    } else {
        TensorData::new(values, shape)
    }
}

pub struct Weights {
    reader: WeightSource<PytorchReader>,
    used: HashSet<String>,
    pub device: Device,
    pub fp16: bool,
    pub(crate) mma_k: usize,
    output: Option<NamedTensors>,
    pub(crate) prepared_prefix: &'static str,
}

impl Weights {
    pub fn open(path: &Path, device: &Device, fp16: bool) -> Result<Self> {
        Self::from_source(WeightSource::Checkpoint(path), device, fp16)
    }

    pub(crate) fn from_source(
        source: WeightSource<&Path>,
        device: &Device,
        fp16: bool,
    ) -> Result<Self> {
        let reader = match source {
            WeightSource::Checkpoint(path) => {
                WeightSource::Checkpoint(PytorchReader::with_top_level_key(path, "state_dict")?)
            }
            WeightSource::Prepared(data) => WeightSource::Prepared(data),
        };
        let mma_k = if fp16 && crate::fused::enabled() {
            crate::fused::native::device_k(device)
        } else {
            0
        };
        Ok(Self {
            reader,
            used: HashSet::new(),
            device: device.clone(),
            fp16,
            mma_k,
            output: None,
            prepared_prefix: "",
        })
    }

    pub(crate) fn is_prepared(&self) -> bool {
        matches!(self.reader, WeightSource::Prepared(_))
    }

    pub fn values(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let WeightSource::Checkpoint(reader) = &self.reader else {
            let data = self.prepared(name, DType::F32)?;
            return Ok((
                data.as_slice::<f32>()
                    .map_err(|e| anyhow::anyhow!("{name}: {e:?}"))?
                    .to_vec(),
                data.shape().to_vec(),
            ));
        };
        let t = reader
            .get(name)
            .with_context(|| format!("checkpoint missing {name}"))?;
        ensure!(
            t.dtype() == pytorch_reader::DType::F32,
            "{name}: expected f32 checkpoint"
        );
        let shape = t.shape().to_vec();
        let bytes = t.read()?;
        let values = bytes
            .chunks_exact(4)
            .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "{name}: nonfinite weight"
        );
        self.used.insert(name.to_owned());
        Ok((values, shape))
    }

    fn prepared(&mut self, name: &str, dtype: DType) -> Result<TensorData> {
        let WeightSource::Prepared(data) = &mut self.reader else {
            anyhow::bail!("expected prepared weights")
        };
        // Consume the buffer so owned tensors do not need another host copy.
        let name = format!("{}{name}", self.prepared_prefix);
        let t = data
            .remove(&name)
            .with_context(|| format!("missing prepared tensor {name}"))?;
        ensure!(
            t.dtype() == dtype,
            "{name}: expected {dtype:?}, found {:?}",
            t.dtype()
        );
        ensure!(t.shape().iter().all(|&d| d > 0), "{name}: empty tensor");
        self.used.insert(name);
        Ok(t)
    }

    pub(crate) fn upload<const D: usize>(
        &mut self,
        name: &str,
        data: TensorData,
    ) -> Result<Tensor<D>> {
        ensure!(data.shape().len() == D, "{name}: unexpected tensor rank");
        if let Some(output) = &mut self.output {
            ensure!(
                output
                    .insert(format!("{}{name}", self.prepared_prefix), data.clone())
                    .is_none(),
                "duplicate tensor {name}"
            );
        }
        let dtype = data.dtype();
        Ok(Tensor::from_data(data, (&self.device, dtype)))
    }

    pub fn tensor<const D: usize>(&mut self, name: &str) -> Result<Tensor<D>> {
        let data = if self.is_prepared() {
            self.prepared(name, if self.fp16 { DType::F16 } else { DType::F32 })?
        } else {
            let (v, mut shape) = self.values(name)?;
            if shape.is_empty() {
                shape.push(1);
            }
            host_data(v, shape, self.fp16)
        };
        self.upload(name, data)
    }

    pub(crate) fn coefficients(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (v, s) = self.values(name)?;
        ensure!(
            v.iter().all(|x| x.is_finite()),
            "{name}: nonfinite coefficient"
        );
        if let Some(output) = &mut self.output {
            output.insert(
                format!("{}{name}", self.prepared_prefix),
                TensorData::new(v.clone(), [v.len()]),
            );
        }
        Ok((v, s))
    }

    pub fn scalar(&mut self, name: &str) -> Result<f32> {
        let (v, _) = self.coefficients(name)?;
        ensure!(v.len() == 1, "{name}: not scalar");
        Ok(v[0])
    }

    pub fn contains(&self, name: &str) -> bool {
        match &self.reader {
            WeightSource::Checkpoint(reader) => reader.get(name).is_some(),
            WeightSource::Prepared(data) => {
                data.contains_key(&format!("{}{name}", self.prepared_prefix))
            }
        }
    }
    pub fn count(&self) -> (usize, usize) {
        let total = match &self.reader {
            WeightSource::Checkpoint(reader) => reader.tensors().len(),
            WeightSource::Prepared(data) => data.len() + self.used.len(),
        };
        (self.used.len(), total)
    }
}

/// Prepare a Joint checkpoint on a host device (e.g. `Device::flex()` with
/// Burn's `flex` feature). Use K=0 for the unfused layout.
/// K=8 and K=16 select the corresponding FP16 matrix instruction layout.
pub fn prepare_joint(
    path: &Path,
    device: &Device,
    precision: crate::Precision,
    mma_k: usize,
) -> Result<NamedTensors> {
    ensure!(
        matches!(mma_k, 0 | 8 | 16) && (mma_k == 0 || precision.is_fp16()),
        "expected K=0 or FP16 with K=8/16"
    );
    let mut w = Weights::open(path, device, precision.is_fp16())?;
    w.mma_k = mma_k;
    w.output = Some(HashMap::new());
    crate::network::JointModel::load(&mut w)?;
    Ok(w.output.unwrap())
}

/// Prepare the FP32 ranking parameters using the same transforms as checkpoint loading.
pub fn prepare_ranker(path: &Path, device: &Device) -> Result<NamedTensors> {
    let mut w = Weights::open(path, device, false)?;
    w.output = Some(HashMap::new());
    crate::network::PoseRanker::load(&mut w, Default::default())?;
    Ok(w.output.unwrap())
}

#[derive(Clone)]
pub struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
    bias_broadcast: Option<Tensor<2>>,
}
impl Linear {
    pub fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Self::packed(w, &[prefix])
    }
    /// Pack projections sharing an input into one GEMM, once at load time.
    pub fn packed(w: &mut Weights, prefixes: &[&str]) -> Result<Self> {
        ensure!(!prefixes.is_empty(), "empty packed projection");

        // A grouped projection is identified by its first weight and bias.
        let weight_name = format!("{}.weight", prefixes[0]);
        let bias_name = format!("{}.bias", prefixes[0]);
        let (weight, bias) = if w.is_prepared() {
            let weight = w.tensor::<2>(&weight_name)?;
            let bias = w
                .contains(&bias_name)
                .then(|| w.tensor::<1>(&bias_name))
                .transpose()?;
            if let Some(bias) = &bias {
                ensure!(
                    weight.dims()[0] == bias.dims()[0],
                    "invalid bias {bias_name}"
                );
            }
            (weight, bias)
        } else {
            let mut weights = Vec::new();
            let mut biases = Vec::new();
            let mut inputs = 0;
            let mut outputs = 0;
            let mut has_bias = None;
            for prefix in prefixes {
                let (v, s) = w.values(&format!("{prefix}.weight"))?;
                ensure!(
                    s.len() == 2 && (inputs == 0 || inputs == s[1]),
                    "incompatible packed projection {prefix}"
                );
                inputs = s[1];
                outputs += s[0];
                weights.extend(v);
                let bn = format!("{prefix}.bias");
                let present = w.contains(&bn);
                ensure!(
                    has_bias.is_none_or(|b| b == present),
                    "inconsistent packed biases"
                );
                has_bias = Some(present);
                if present {
                    let (b, shape) = w.values(&bn)?;
                    ensure!(shape == [s[0]], "invalid bias {bn}");
                    biases.extend(b);
                }
            }

            let weight = w.upload::<2>(
                &weight_name,
                host_data(weights, vec![outputs, inputs], w.fp16),
            )?;
            let bias = has_bias
                .unwrap_or(false)
                .then(|| w.upload::<1>(&bias_name, host_data(biases, vec![outputs], w.fp16)))
                .transpose()?;
            (weight, bias)
        };
        let weight = weight.transpose();
        let bias_broadcast = bias.as_ref().map(|b| b.clone().unsqueeze());
        Ok(Self {
            weight,
            bias,
            bias_broadcast,
        })
    }
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut x = if self.weight.dtype() == burn::tensor::DType::F16 {
            x.matmul(self.weight.clone())
        } else {
            crate::strict_matmul::matmul(x, self.weight.clone())
        };
        if let Some(b) = &self.bias_broadcast {
            x = x + b.clone();
        }
        x
    }
    pub fn vector(&self, x: Tensor<3>) -> Tensor<3> {
        let [n, c, d] = x.dims();
        self.forward(x.reshape([n * c, d]))
            .reshape([n, c, self.weight.dims()[1]])
    }

    pub(crate) fn matrix(&self) -> Tensor<2> {
        self.weight.clone()
    }
    pub(crate) fn parameters(&self) -> (Tensor<2>, Tensor<1>) {
        (
            self.weight.clone(),
            self.bias.as_ref().expect("fused biased linear").clone(),
        )
    }
}
pub struct Mlp {
    layers: Vec<Linear>,
}
impl Mlp {
    pub(crate) fn parameters(&self) -> Vec<(Tensor<2>, Tensor<1>)> {
        self.layers.iter().map(Linear::parameters).collect()
    }
    pub fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..30 {
            let p = format!("{prefix}.{i}");
            if w.contains(&format!("{p}.weight")) {
                layers.push(Linear::load(w, &p)?);
            }
        }
        ensure!(!layers.is_empty(), "missing MLP {prefix}");
        Ok(Self { layers })
    }
    pub fn forward(&self, mut x: Tensor<2>) -> Tensor<2> {
        for (i, l) in self.layers.iter().enumerate() {
            x = l.forward(x);
            if i + 1 != self.layers.len() {
                x = burn::tensor::activation::silu(x);
            }
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::FloatDType;

    #[test]
    #[ignore = "requires COSMOL_ASSETS with Joint and PoseRanker checkpoints"]
    fn prepared_checkpoints_round_trip_on_cpu() -> Result<()> {
        use crate::{
            Precision,
            network::{JointModel, PoseRanker},
        };
        let root = std::path::PathBuf::from(std::env::var("COSMOL_ASSETS")?).join("ckpt");
        let device = Device::flex();
        for (precision, k) in [
            (Precision::Fp32, 0),
            (Precision::Fp16, 0),
            (Precision::Fp16, 8),
            (Precision::Fp16, 16),
        ] {
            let data = prepare_joint(&root.join("Joint_all_v6.2.ckpt"), &device, precision, k)?;
            assert_eq!(data["model.pocket_atom_type.weight"].dtype(), DType::F32);
            assert_eq!(
                data["model.pocket_ranker_atom_encoder.atomic_num_emb.weight"].dtype(),
                DType::F32
            );
            if precision.is_fp16() {
                assert_eq!(
                    data["pocket.model.representation.rbf.offset"].dtype(),
                    DType::F32
                );
                assert_eq!(data["model.representation.rbf.offset"].dtype(), DType::F16);
            }
            let mut w =
                Weights::from_source(WeightSource::Prepared(data), &device, precision.is_fp16())?;
            w.mma_k = k;
            JointModel::load(&mut w)?;
            let (used, total) = w.count();
            assert_eq!(used, total);
        }
        let data = prepare_ranker(&root.join("Pose_ranker_v6.ckpt"), &device)?;
        let mut w = Weights::from_source(WeightSource::Prepared(data), &device, false)?;
        PoseRanker::load(&mut w, Default::default())?;
        let (used, total) = w.count();
        assert_eq!(used, total);
        Ok(())
    }

    #[test]
    fn prepared_tensor_checks() -> Result<()> {
        let mut w = Weights::from_source(
            WeightSource::Prepared(HashMap::from([
                ("matrix".into(), TensorData::new(vec![1f32, 2.], [1, 2])),
                ("bias".into(), TensorData::new(vec![f16::ZERO], [1])),
                ("bad".into(), TensorData::new(vec![f32::NAN], [1])),
            ])),
            &Device::flex(),
            false,
        )?;
        assert!(w.tensor::<1>("missing").is_err());
        assert!(w.tensor::<1>("bias").is_err());
        assert!(w.tensor::<1>("matrix").is_err());
        assert!(w.scalar("bad").is_err());
        Ok(())
    }

    #[test]
    fn packed_interactions_require_the_requested_layout() -> Result<()> {
        use crate::fused::packed::{DW, load_interaction};
        let data = HashMap::from([
            (
                "layer.interaction.k8".into(),
                TensorData::new(vec![f16::ZERO; DW], [DW]),
            ),
            (
                "layer.interaction.k16".into(),
                TensorData::new(vec![f16::ZERO], [1]),
            ),
        ]);
        let mut w = Weights::from_source(WeightSource::Prepared(data), &Device::flex(), true)?;
        w.mma_k = 16;
        assert!(load_interaction(&mut w, "layer").is_err());
        assert!(load_interaction(&mut w, "other").is_err());
        w.mma_k = 8;
        assert_eq!(load_interaction(&mut w, "layer")?.dims(), [DW]);
        Ok(())
    }

    #[test]
    fn invalid_source_is_rejected_before_gpu_initialization() {
        assert!(crate::COSMol::from_weights(NamedTensors::new(), None, 0).is_err());
        let invalid = crate::scoring::TargetEncoding {
            target_scale: 0.,
            target_offset: 0.,
        };
        assert!(
            crate::COSMol::from_weights_with_encoding(NamedTensors::new(), None, invalid, 0)
                .err()
                .unwrap()
                .to_string()
                .contains("target encoding")
        );
    }

    #[test]
    #[ignore = "requires CUDA; COSMOL_GPU defaults to 1"]
    fn fp16_host_upload_matches_device_cast() {
        crate::allow_compilation();
        crate::initialize();
        let gpu: usize = std::env::var("COSMOL_GPU")
            .unwrap_or("1".into())
            .parse()
            .unwrap();
        let device = Device::cuda(gpu);
        let mut values = vec![
            0.,
            -0.,
            65504.,
            65519.,
            65520.,
            1e-8,
            -1e-8,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        for i in 0u32..65536 {
            let v = f32::from_bits(i.wrapping_mul(1664525).wrapping_add(1013904223));
            if v.is_finite() {
                values.push(v);
            }
        }
        let n = values.len();
        let expected = crate::network::download(
            Tensor::<1>::from_data(TensorData::new(values.clone(), [n]), &device)
                .cast(FloatDType::F16),
        );
        let uploaded =
            Tensor::<1>::from_data(host_data(values, vec![n], true), (&device, DType::F16));
        assert_eq!(uploaded.dtype(), burn::tensor::DType::F16);
        let actual = crate::network::download(uploaded);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
