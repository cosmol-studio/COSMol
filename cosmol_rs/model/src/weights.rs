use anyhow::{Context, Result, ensure};
use burn::tensor::{Device, FloatDType, Tensor, TensorData};
use half::{f16, slice::HalfFloatSliceExt};
use pytorch_reader::{DType, PytorchReader};
use std::{collections::HashSet, path::Path};

/// Convert host weights once and upload their final storage type. This preserves
/// IEEE round-to-nearest FP16 while avoiding staging FP32 weights on the GPU.
pub(crate) fn upload<const D: usize>(
    values: Vec<f32>,
    shape: Vec<usize>,
    device: &Device,
    half: bool,
) -> Tensor<D> {
    static GPU_CAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if half
        && *GPU_CAST.get_or_init(|| std::env::var("COSMOL_GPU_WEIGHT_CAST").as_deref() == Ok("1"))
    {
        return Tensor::<D>::from_data(TensorData::new(values, shape), device)
            .cast(FloatDType::F16);
    }
    if half {
        let mut converted = vec![f16::ZERO; values.len()];
        converted.convert_from_f32_slice(&values);
        Tensor::from_data(
            TensorData::new(converted, shape),
            (device, burn::tensor::DType::F16),
        )
    } else {
        Tensor::from_data(TensorData::new(values, shape), device)
    }
}

pub struct Weights {
    reader: Option<PytorchReader>,
    #[cfg(feature = "packed-weights")]
    packed: Option<crate::packed_weights::PackedWeights>,
    used: HashSet<String>,
    pub device: Device,
    pub half: bool,
    pub pure: bool,
}
impl Weights {
    pub fn open(path: &Path, device: &Device, half: bool) -> Result<Self> {
        #[cfg(feature = "packed-weights")]
        if path.extension().is_some_and(|s| s == "bpk") {
            let mut packed = crate::packed_weights::PackedWeights::read(path)?;
            if std::env::var("COSMOL_WEIGHT_STAGING").as_deref() == Ok("1") {
                device.staging(packed.tensors.values_mut());
            }
            return Ok(Self {
                reader: None,
                packed: Some(packed),
                used: HashSet::new(),
                device: device.clone(),
                half,
                pure: false,
            });
        }
        let reader = PytorchReader::with_top_level_key(path, "state_dict")?;
        #[cfg(feature = "packed-weights")]
        let packed = std::env::var_os("COSMOL_EXPORT_WEIGHTS").map(|directory| {
            let output = std::path::PathBuf::from(directory)
                .join(path.file_name().unwrap())
                .with_extension("bpk");
            crate::packed_weights::PackedWeights::recording(
                reader.keys().into_iter().collect(),
                output,
            )
        });
        Ok(Self {
            reader: Some(reader),
            #[cfg(feature = "packed-weights")]
            packed,
            used: HashSet::new(),
            device: device.clone(),
            half,
            pure: false,
        })
    }
    pub fn values(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (values, shape) = self.raw_values(name)?;
        #[cfg(feature = "packed-weights")]
        if self.reader.is_some() {
            if let Some(packed) = &mut self.packed {
                packed.tensors.insert(
                    name.to_owned(),
                    TensorData::new(values.clone(), shape.clone()),
                );
            }
        }
        Ok((values, shape))
    }
    pub(crate) fn raw_values(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        #[cfg(feature = "packed-weights")]
        if self.reader.is_none() {
            let data = self.packed.as_ref().unwrap().get(name)?;
            let values = data.as_slice::<f32>()?.to_vec();
            self.used.insert(name.to_owned());
            return Ok((values, data.shape().to_vec()));
        }
        let t = self
            .reader
            .as_ref()
            .unwrap()
            .get(name)
            .with_context(|| format!("checkpoint missing {name}"))?;
        ensure!(t.dtype() == DType::F32, "{name}: expected f32 checkpoint");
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
    pub fn tensor<const D: usize>(&mut self, name: &str) -> Result<Tensor<D>> {
        #[cfg(feature = "packed-weights")]
        if self.reader.is_none() {
            self.used.insert(name.to_owned());
            return self.prepared_tensor(name);
        }
        let (v, mut shape) = self.raw_values(name)?;
        if shape.is_empty() {
            shape.push(1);
        }
        ensure!(shape.len() == D, "{name}: unexpected rank {:?}", shape);
        self.named_upload(name, v, shape)
    }
    pub(crate) fn named_upload<const D: usize>(
        &mut self,
        name: &str,
        values: Vec<f32>,
        shape: Vec<usize>,
    ) -> Result<Tensor<D>> {
        #[cfg(not(feature = "packed-weights"))]
        let _ = name;
        #[cfg(feature = "packed-weights")]
        if let Some(packed) = &mut self.packed {
            ensure!(self.pure, "prepared weights require pure FP16");
            let mut converted = vec![f16::ZERO; values.len()];
            converted.convert_from_f32_slice(&values);
            let data = TensorData::new(converted, shape);
            packed.tensors.insert(name.to_owned(), data.clone());
            return Ok(Tensor::from_data(
                data,
                (&self.device, burn::tensor::DType::F16),
            ));
        }
        Ok(upload(values, shape, &self.device, self.pure))
    }
    #[cfg(feature = "packed-weights")]
    pub(crate) fn prepared_tensor<const D: usize>(&self, name: &str) -> Result<Tensor<D>> {
        ensure!(self.pure, "prepared weights require pure FP16");
        let data = self.packed.as_ref().unwrap().get(name)?;
        ensure!(
            data.shape().len() == D && data.dtype() == burn::tensor::DType::F16,
            "invalid prepared tensor {name}"
        );
        Ok(Tensor::from_data(
            data,
            (&self.device, burn::tensor::DType::F16),
        ))
    }
    #[cfg(feature = "packed-weights")]
    pub(crate) fn prepared_prefix(&self, name: &str, len: usize) -> Result<Tensor<1>> {
        let data = self.packed.as_ref().unwrap().get(name)?;
        let values = data.as_slice::<f16>()?;
        ensure!(
            data.shape().len() == 1 && values.len() >= len,
            "invalid packed prefix {name}"
        );
        Ok(Tensor::from_data(
            TensorData::new(values[..len].to_vec(), [len]),
            (&self.device, burn::tensor::DType::F16),
        ))
    }
    pub fn finish(self) -> Result<()> {
        #[cfg(feature = "packed-weights")]
        if let Some(packed) = self.packed {
            packed.finish(self.pure)?;
        }
        Ok(())
    }
    #[cfg(feature = "packed-weights")]
    pub(crate) fn is_prepared(&self) -> bool {
        self.reader.is_none()
    }
    #[cfg(feature = "packed-weights")]
    pub(crate) fn is_recording(&self) -> bool {
        self.packed.as_ref().is_some_and(|p| p.output.is_some())
    }
    /// Export alternative device layouts without uploading unused tensors.
    #[cfg(feature = "packed-weights")]
    pub(crate) fn record_fp16(
        &mut self,
        name: String,
        values: &[f32],
        shape: Vec<usize>,
    ) -> Result<()> {
        ensure!(
            self.pure && self.is_recording(),
            "FP16 export is not active"
        );
        let mut converted = vec![f16::ZERO; values.len()];
        converted.convert_from_f32_slice(values);
        self.packed
            .as_mut()
            .unwrap()
            .tensors
            .insert(name, TensorData::new(converted, shape));
        Ok(())
    }
    pub fn scalar(&mut self, name: &str) -> Result<f32> {
        let (v, _) = self.values(name)?;
        ensure!(v.len() == 1, "{name}: not scalar");
        Ok(v[0])
    }
    pub fn contains(&self, name: &str) -> bool {
        #[cfg(feature = "packed-weights")]
        if self.reader.is_none() {
            return self.packed.as_ref().unwrap().names.contains(name);
        }
        self.reader.as_ref().unwrap().get(name).is_some()
    }
    /// Count logical checkpoint tensors even when a packed block supplies them.
    pub(crate) fn mark_linear_used(&mut self, prefixes: &[&str]) {
        for prefix in prefixes {
            self.used.insert(format!("{prefix}.weight"));
            if self.contains(&format!("{prefix}.bias")) {
                self.used.insert(format!("{prefix}.bias"));
            }
        }
    }
    pub fn count(&self) -> (usize, usize) {
        #[cfg(feature = "packed-weights")]
        if self.reader.is_none() {
            return (self.used.len(), self.packed.as_ref().unwrap().names.len());
        }
        (
            self.used.len(),
            self.reader.as_ref().unwrap().tensors().len(),
        )
    }
}

#[derive(Clone)]
pub struct Linear {
    weight: Tensor<2>,
    bias_half: Option<Tensor<1>>,
    bias_broadcast: Option<Tensor<2>>,
    bias_half_broadcast: Option<Tensor<2>>,
    half: bool,
    pure: bool,
}
impl Linear {
    pub fn load(w: &mut Weights, prefix: &str) -> Result<Self> {
        Self::packed(w, &[prefix])
    }
    /// Pack projections sharing an input into one GEMM, once at load time.
    pub fn packed(w: &mut Weights, prefixes: &[&str]) -> Result<Self> {
        ensure!(!prefixes.is_empty(), "empty packed projection");
        let key = format!("linear:{}", prefixes.join("+"));
        #[cfg(feature = "packed-weights")]
        if w.reader.is_none() {
            w.mark_linear_used(prefixes);
            let weight = w
                .prepared_tensor::<2>(&format!("{key}.weight"))?
                .transpose();
            let bias_half = if w.contains(&format!("{}.bias", prefixes[0])) {
                Some(w.prepared_tensor::<1>(&format!("{key}.bias"))?)
            } else {
                None
            };
            let bias_half_broadcast = bias_half.as_ref().map(|b| b.clone().unsqueeze());
            return Ok(Self {
                weight,
                bias_half,
                bias_broadcast: None,
                bias_half_broadcast,
                half: w.half,
                pure: w.pure,
            });
        }
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        let mut inputs = 0;
        let mut outputs = 0;
        let mut has_bias = None;
        for prefix in prefixes {
            let (v, s) = w.raw_values(&format!("{prefix}.weight"))?;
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
                let (b, shape) = w.raw_values(&bn)?;
                ensure!(shape == [s[0]], "invalid bias {bn}");
                biases.extend(b);
            }
        }
        let mut weight = w
            .named_upload::<2>(&format!("{key}.weight"), weights, vec![outputs, inputs])?
            .transpose();
        if w.half && !w.pure {
            weight = weight.cast(FloatDType::F16);
        }
        let bias: Option<Tensor<1>> = if has_bias == Some(true) {
            Some(w.named_upload(&format!("{key}.bias"), biases, vec![outputs])?)
        } else {
            None
        };
        let bias_half = if w.half {
            bias.as_ref().map(|b| {
                if w.pure {
                    b.clone()
                } else {
                    b.clone().cast(FloatDType::F16)
                }
            })
        } else {
            None
        };
        let bias_broadcast = if w.pure {
            None
        } else {
            bias.as_ref().map(|b| b.clone().unsqueeze())
        };
        let bias_half_broadcast = bias_half.as_ref().map(|b| b.clone().unsqueeze());
        Ok(Self {
            weight,
            bias_half,
            bias_broadcast,
            bias_half_broadcast,
            half: w.half,
            pure: w.pure,
        })
    }
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        if self.pure {
            return self.stored_half(x);
        }
        let mut x = if self.half {
            x.cast(FloatDType::F16)
                .matmul(self.weight.clone())
                .cast(FloatDType::F32)
        } else if crate::strict_matmul::enabled() {
            crate::strict_matmul::matmul(x, self.weight.clone())
        } else {
            x.matmul(self.weight.clone())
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
    fn stored_half(&self, x: Tensor<2>) -> Tensor<2> {
        debug_assert_eq!(x.dtype(), burn::tensor::DType::F16);
        let mut y = x.matmul(self.weight.clone());
        if let Some(b) = &self.bias_half_broadcast {
            y = y + b.clone();
        }
        y
    }
    pub(crate) fn matrix(&self) -> Tensor<2> {
        self.weight.clone()
    }
    pub(crate) fn parameters(&self) -> (Tensor<2>, Tensor<1>) {
        (
            self.weight.clone(),
            self.bias_half
                .as_ref()
                .expect("fused biased linear")
                .clone(),
        )
    }
    pub fn fast(&self, x: Tensor<2>) -> Tensor<2> {
        self.forward(x)
    }
    pub fn vector_fast(&self, x: Tensor<3>) -> Tensor<3> {
        let [n, c, d] = x.dims();
        self.fast(x.reshape([n * c, d]))
            .reshape([n, c, self.weight.dims()[1]])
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
    #[test]
    #[ignore = "requires CUDA; COSMOL_GPU defaults to 1"]
    fn fp16_host_upload_matches_device_cast() {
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
        let uploaded = upload::<1>(values, vec![n], &device, true);
        assert_eq!(uploaded.dtype(), burn::tensor::DType::F16);
        let actual = crate::network::download(uploaded);
        assert_eq!(
            actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }
}
