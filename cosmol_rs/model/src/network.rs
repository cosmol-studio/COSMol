mod fused;
mod unfused;

use crate::{
    kernels,
    weights::{Linear, Mlp, Weights},
};
use anyhow::{Result, ensure};
use burn::tensor::{Device, Int, Tensor, TensorData, activation::silu};
use cosmol_dock_utils::{Point, graph::Graph};
use std::path::Path;

#[derive(Clone)]
pub struct GpuGraph {
    pub x: Tensor<1, Int>,
    pub chirality: Tensor<1, Int>,
    pub ligand_mask: Tensor<1, Int>,
    pub src: Tensor<1, Int>,
    pub dst: Tensor<1, Int>,
    pub types: Tensor<1, Int>,
    pub edge_chiral: Tensor<1, Int>,
    pub vectors: Tensor<2>,
    pub ptr: Tensor<1, Int>,
    pub ligand: Tensor<1, Int>,
    pub ligand_ptr: Tensor<1, Int>,
    pub nodes: usize,
    pub groups: usize,
}
pub fn ints(v: Vec<i32>, device: &Device) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [n]), device)
}
pub fn points(v: &[Point], device: &Device) -> Tensor<2> {
    Tensor::from_data(
        TensorData::new(v.as_flattened().to_vec(), [v.len(), 3]),
        device,
    )
}
impl GpuGraph {
    pub fn upload(g: &Graph, device: &Device) -> Self {
        Self::upload_mode(g, device, false)
    }
    pub fn upload_mode(g: &Graph, device: &Device, pure: bool) -> Self {
        Self {
            x: ints(g.elements.clone(), device),
            chirality: ints(g.chirality.clone(), device),
            ligand_mask: ints(g.ligand_mask.clone(), device),
            src: ints(g.src.clone(), device),
            dst: ints(g.dst.clone(), device),
            types: ints(g.kinds.clone(), device),
            edge_chiral: ints(g.edge_chiral.clone(), device),
            vectors: {
                let t = points(&g.vectors, device);
                if pure {
                    t.cast(burn::tensor::FloatDType::F16)
                } else {
                    t
                }
            },
            ptr: ints(g.indptr.clone(), device),
            ligand: ints(g.ligand_indices.clone(), device),
            ligand_ptr: ints(g.ligand_ptr.iter().map(|&v| v as i32).collect(), device),
            nodes: g.elements.len(),
            groups: g.ligand_ptr.len().saturating_sub(1),
        }
    }
}
fn embed(w: &Tensor<2>, i: Tensor<1, Int>) -> Tensor<2> {
    w.clone().select(0, i)
}
fn norm(x: Tensor<3>) -> Tensor<2> {
    if x.dtype() == burn::tensor::DType::F16 {
        return kernels::vector_norm(x);
    }
    x.powf_scalar(2.0).sum_dim(1).squeeze_dim(1).sqrt()
}
fn cross3(a: Tensor<3>, b: Tensor<3>) -> Tensor<3> {
    let n = a.dims()[0];
    let d = a.dims()[2];
    let axis = |t: &Tensor<3>, i| t.clone().slice([0..n, i..i + 1, 0..d]);
    Tensor::cat(
        vec![
            axis(&a, 1) * axis(&b, 2) - axis(&a, 2) * axis(&b, 1),
            axis(&a, 2) * axis(&b, 0) - axis(&a, 0) * axis(&b, 2),
            axis(&a, 0) * axis(&b, 1) - axis(&a, 1) * axis(&b, 0),
        ],
        1,
    )
}
struct DyT {
    a: f32,
    w: Tensor<1>,
    b: Tensor<1>,
    av: f32,
    wv: Tensor<1>,
}
impl DyT {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        Ok(Self {
            a: w.scalar(&format!("{p}.dyt_scalar.alpha"))?,
            w: w.tensor(&format!("{p}.dyt_scalar.weight"))?,
            b: w.tensor(&format!("{p}.dyt_scalar.bias"))?,
            av: w.scalar(&format!("{p}.dyt_vector.alpha"))?,
            wv: w.tensor(&format!("{p}.dyt_vector.weight"))?,
        })
    }
    fn apply(&self, x: Tensor<2>, v: Tensor<3>) -> (Tensor<2>, Tensor<3>) {
        if x.dtype() == burn::tensor::DType::F16 {
            return kernels::dyt(
                x,
                v,
                self.w.clone(),
                self.b.clone(),
                self.wv.clone(),
                self.a,
                self.av,
            );
        }
        let n = norm(v.clone()).unsqueeze_dim::<3>(1);
        let scale = (n.clone() * self.av).tanh() / (n + 1e-12);
        (
            (x * self.a).tanh() * self.w.clone().unsqueeze() + self.b.clone().unsqueeze(),
            v * scale * self.wv.clone().reshape([1, 1, self.wv.dims()[0]]),
        )
    }
}
enum Layers {
    Fused(Vec<fused::Layer>),
    Unfused(Vec<unfused::Layer>),
}
pub struct Backbone {
    offset: Tensor<1>,
    coeff: f32,
    rbf: Linear,
    layers: Layers,
    cutoff: f32,
    dim: usize,
    deep_residual: Option<DeepResidual>,
}
struct DeepResidual {
    span: usize,
    strengths: Vec<f32>,
}
impl Backbone {
    fn load(w: &mut Weights, layers: usize, cutoff: f32) -> Result<Self> {
        let offset = w.tensor("model.representation.rbf.offset")?;
        let dim = offset.dims()[0];
        let coeff = w.scalar("model.representation.rbf.coeff")?;
        let rbf = Linear::load(w, "model.representation.rbf_liner")?;
        // Select storage and execution together: no unused fallback weights on CUDA.
        let use_fused =
            w.pure && crate::fused::enabled() && crate::fused::native::device_k(&w.device) > 0;
        #[cfg(feature = "packed-weights")]
        if w.is_recording() {
            // A portable export must remain usable by both paths and all MMA layouts.
            for i in 0..layers {
                let p = format!("model.representation.interactions.{i}");
                let _ = crate::fused::packed::load(w, &p)?;
                let _ = unfused::Layer::load(w, &p)?;
            }
        }
        let blocks = if use_fused {
            Layers::Fused(
                (0..layers)
                    .map(|i| {
                        fused::Layer::load(w, &format!("model.representation.interactions.{i}"))
                    })
                    .collect::<Result<_>>()?,
            )
        } else {
            Layers::Unfused(
                (0..layers)
                    .map(|i| {
                        unfused::Layer::load(w, &format!("model.representation.interactions.{i}"))
                    })
                    .collect::<Result<_>>()?,
            )
        };
        let deep_residual = if w.contains("model.representation.deep_residual_strengths") {
            let (strengths, shape) = w.values("model.representation.deep_residual_strengths")?;
            ensure!(
                shape == [strengths.len()] && !strengths.is_empty() && strengths.len() <= layers,
                "invalid deep residual strengths"
            );
            Some(DeepResidual {
                span: layers + 1 - strengths.len(),
                strengths,
            })
        } else {
            None
        };
        Ok(Self {
            offset,
            coeff,
            rbf,
            layers: blocks,
            cutoff,
            dim,
            deep_residual,
        })
    }
    fn forward(
        &self,
        x: Tensor<2>,
        edge: Tensor<2>,
        g: &GpuGraph,
        layers: usize,
    ) -> (Tensor<2>, Tensor<3>) {
        let e = g.vectors.dims()[0];
        let device = x.device();
        if e == 0 {
            let xv = Tensor::<3>::zeros([g.nodes, 3, self.dim], (&device, x.dtype()));
            let cut = Tensor::<1>::zeros([0], (&device, x.dtype()));
            return self.iterate(x, xv, edge, g.vectors.clone(), cut, g, layers);
        }
        let len = g.vectors.clone().powf_scalar(2.0).sum_dim(1).sqrt() + 1e-3;
        let unit = g.vectors.clone() / len.clone();
        let cut = ((len.clone() / self.cutoff * 16.0 - 14.0).tanh() * (-0.5) + 0.5).reshape([e]);
        let gaussian =
            ((len - self.offset.clone().unsqueeze()).powf_scalar(2.0) * self.coeff).exp();
        let edge = edge + self.rbf.forward(gaussian);
        let xv = Tensor::<3>::zeros([g.nodes, 3, self.dim], (&device, x.dtype()));
        self.iterate(x, xv, edge, unit, cut, g, layers)
    }
    fn fused_forward(
        &self,
        g: &GpuGraph,
        layers: usize,
        aw: Tensor<2>,
        bw: Tensor<2>,
        cw: Tensor<2>,
        te: Tensor<2>,
        task: Tensor<2>,
        ew: Tensor<2>,
        ecw: Tensor<2>,
        kind: u32,
    ) -> (Tensor<2>, Tensor<3>) {
        let (rw, rb) = self.rbf.parameters();
        let (x, v, e, u, c) = crate::fused::initialize(
            g.x.clone(),
            g.chirality.clone(),
            g.ligand_mask.clone(),
            g.types.clone(),
            g.edge_chiral.clone(),
            g.vectors.clone(),
            aw,
            bw,
            cw,
            te,
            task,
            ew,
            ecw,
            self.offset.clone(),
            rw,
            rb,
            self.coeff,
            self.cutoff,
            kind,
        );
        self.iterate(x, v, e, u, c, g, layers)
    }
    fn iterate(
        &self,
        x: Tensor<2>,
        xv: Tensor<3>,
        edge: Tensor<2>,
        unit: Tensor<2>,
        cut: Tensor<1>,
        g: &GpuGraph,
        layers: usize,
    ) -> (Tensor<2>, Tensor<3>) {
        match &self.layers {
            Layers::Fused(blocks) => self.iterate_layers(
                blocks,
                fused::Layer::forward,
                x,
                xv,
                edge,
                unit,
                cut,
                g,
                layers,
            ),
            Layers::Unfused(blocks) => self.iterate_layers(
                blocks,
                unfused::Layer::forward,
                x,
                xv,
                edge,
                unit,
                cut,
                g,
                layers,
            ),
        }
    }
    fn iterate_layers<L>(
        &self,
        blocks: &[L],
        forward: fn(
            &L,
            Tensor<2>,
            Tensor<3>,
            Tensor<2>,
            Tensor<2>,
            Tensor<1>,
            &GpuGraph,
        ) -> (Tensor<2>, Tensor<3>),
        mut x: Tensor<2>,
        mut xv: Tensor<3>,
        edge: Tensor<2>,
        unit: Tensor<2>,
        cut: Tensor<1>,
        g: &GpuGraph,
        layers: usize,
    ) -> (Tensor<2>, Tensor<3>) {
        let mut history = self
            .deep_residual
            .as_ref()
            .map(|_| vec![(x.clone(), xv.clone())]);
        for (i, block) in blocks.iter().take(layers).enumerate() {
            (x, xv) = forward(block, x, xv, edge.clone(), unit.clone(), cut.clone(), g);
            if let (Some(deep), Some(history)) = (&self.deep_residual, &mut history) {
                // Official V6 taps each layer BEFORE mixing its incoming skip.
                history.push((x.clone(), xv.clone()));
                if i + 1 >= deep.span {
                    let source = i + 1 - deep.span;
                    let strength = deep.strengths[source];
                    let (skip_x, skip_v) = &history[source];
                    x = x * (1.0 - strength) + skip_x.clone() * strength;
                    xv = xv * (1.0 - strength) + skip_v.clone() * strength;
                }
            }
        }
        (x, xv)
    }
}
struct ConformationHead {
    vector: Linear,
    mlp: Mlp,
    alpha: f32,
    scale: f32,
}
impl ConformationHead {
    fn load(w: &mut Weights) -> Result<Self> {
        Ok(Self {
            vector: Linear::load(w, "model.conf_output.output_layer")?,
            mlp: Mlp::load(w, "model.conf_output.output_mlp")?,
            alpha: w.scalar("model.conf_output.alpha")?,
            scale: w.scalar("model.conf_output.weight")?,
        })
    }
}
pub struct JointModel {
    strict_pocket: bool,
    conf: Option<ConformationHead>,
    pub device: Device,
    pure: bool,
    backbone: Backbone,
    atomic: Tensor<2>,
    chiral: Tensor<2>,
    ligand: Tensor<2>,
    task: Tensor<2>,
    time_offset: Tensor<1>,
    time_coeff: f32,
    time_linear: Linear,
    edge: Tensor<2>,
    edge_chiral: Tensor<2>,
    pocket_atom: Tensor<2>,
    pocket_res: Tensor<2>,
    pocket_edge: Tensor<2>,
    pocket_out: Linear,
    rank_atom: Tensor<2>,
    rank_edge: Tensor<2>,
    rank_out: Mlp,
    dock_out: Linear,
    dock_mlp: Mlp,
    axis0: Linear,
    axis: Linear,
    theta: Linear,
    shift: Linear,
    alpha: f32,
    scale: f32,
}
pub struct DockOutput {
    pub velocity: Tensor<2>,
    pub axis: Tensor<2>,
    pub theta: Tensor<2>,
    pub shift: Tensor<2>,
}
impl JointModel {
    /// Independent, original-weight FP32 model for blind-pocket precision audits.
    pub fn load_strict_pocket(path: &Path, device: &Device) -> Result<Self> {
        ensure!(
            path.extension().is_some_and(|v| v == "ckpt"),
            "strict FP32 pocket prediction requires original .ckpt weights"
        );
        let mut model = Self::load_mode(path, device, false, false)?;
        model.strict_pocket = true;
        Ok(model)
    }

    pub fn is_pure_fp16(&self) -> bool {
        self.pure
    }
    pub fn load(path: &Path, device: &Device, half: bool) -> Result<Self> {
        Self::load_mode(path, device, half, false)
    }
    pub fn load_mode(path: &Path, device: &Device, half: bool, pure: bool) -> Result<Self> {
        let mut w = Weights::open(path, device, half || pure)?;
        w.pure = pure;
        let m = Self {
            strict_pocket: false,
            conf: None,
            device: device.clone(),
            pure,
            backbone: Backbone::load(&mut w, 8, 8.0)?,
            atomic: w.tensor("model.atom_encoder.atomic_num_emb.weight")?,
            chiral: w.tensor("model.atom_encoder.chirality_feat_emb.weight")?,
            ligand: w.tensor("model.atom_encoder.ligand_mask_emb.weight")?,
            task: w.tensor("model.atom_encoder.task_feat_emb.weight")?,
            time_offset: w.tensor("model.atom_encoder.t_rbf.offset")?,
            time_coeff: w.scalar("model.atom_encoder.t_rbf.coeff")?,
            time_linear: Linear::load(&mut w, "model.atom_encoder.n_step_liner")?,
            edge: w.tensor("model.edge_encoder.bond_type_emb.weight")?,
            edge_chiral: w.tensor("model.edge_encoder.edge_chirality_feat_emb.weight")?,
            pocket_atom: w.tensor("model.pocket_atom_type.weight")?,
            pocket_res: w.tensor("model.pocket_residue_type.weight")?,
            pocket_edge: w.tensor("model.pocket_edge_type.weight")?,
            pocket_out: Linear::load(&mut w, "model.pocket_output.output_layer")?,
            rank_atom: w.tensor("model.pocket_ranker_atom_encoder.atomic_num_emb.weight")?,
            rank_edge: w.tensor("model.pocket_ranker_edge_type.weight")?,
            rank_out: Mlp::load(&mut w, "model.pocket_ranker_output.score")?,
            dock_out: Linear::load(&mut w, "model.dock_output.output_layer")?,
            dock_mlp: Mlp::load(&mut w, "model.dock_output.output_mlp")?,
            axis0: Linear::load(&mut w, "model.dock_output.rotation_axis_0")?,
            axis: Linear::load(&mut w, "model.dock_output.rotation_axis")?,
            theta: Linear::load(&mut w, "model.dock_output.theta")?,
            shift: Linear::load(&mut w, "model.dock_output.shift")?,
            alpha: w.scalar("model.dock_output.alpha")?,
            scale: w.scalar("model.dock_output.weight")?,
        };
        // Include the lazy conformation head when exporting a complete checkpoint.
        #[cfg(feature = "packed-weights")]
        if w.is_recording() {
            let _ = ConformationHead::load(&mut w)?;
        }
        let (a, b) = w.count();
        eprintln!("Joint checkpoint: loaded {a}/{b} tensors (unused task heads stay on disk)");
        w.finish()?;
        Ok(m)
    }
    /// Load only the conformation output tensors; all encoders and 8 backbone
    /// layers are the existing resident JointModel weights.
    pub fn enable_conformations(&mut self, path: &Path, half: bool) -> Result<()> {
        if self.conf.is_none() {
            let mut w = Weights::open(path, &self.device, half || self.pure)?;
            w.pure = self.pure;
            self.conf = Some(ConformationHead::load(&mut w)?);
            eprintln!(
                "Conformation head: loaded {} tensors; sharing Joint encoders and 8 backbone layers",
                w.count().0
            );
        }
        Ok(())
    }
    fn time_tensor(&self, time: f32) -> Tensor<1> {
        let t = if time > 0.8 { 1.0 } else { time };
        if self.pure {
            // Upload the final storage type; no scalar F32->F16 kernel per step.
            Tensor::from_data(
                TensorData::new(vec![half::f16::from_f32(t)], [1]),
                (&self.device, burn::tensor::DType::F16),
            )
        } else {
            Tensor::from_data([t], &self.device)
        }
    }
    pub fn conformation_gpu(&self, gg: GpuGraph, time: f32) -> Result<Tensor<2>> {
        let head = self
            .conf
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("conformation head not enabled"))?;
        let time = self.time_tensor(time);
        let dt = ((self.time_offset.clone().neg() + time).powf_scalar(2.0) * self.time_coeff)
            .exp()
            .unsqueeze();
        let te = self.time_linear.forward(dt);
        let (x, v) = if self.pure && crate::fused::enabled() {
            self.backbone.fused_forward(
                &gg,
                8,
                self.atomic.clone(),
                self.chiral.clone(),
                self.ligand.clone(),
                te,
                self.task.clone(),
                self.edge.clone(),
                self.edge_chiral.clone(),
                4,
            )
        } else {
            let x = embed(&self.atomic, gg.x.clone())
                + embed(&self.chiral, gg.chirality.clone())
                + embed(&self.ligand, gg.ligand_mask.clone())
                + te
                + self.task.clone().slice([1..2, 0..128]);
            let e = embed(&self.edge, gg.types.clone())
                + embed(&self.edge_chiral, gg.edge_chiral.clone());
            self.backbone.forward(x, e, &gg, 8)
        };
        if self.pure && crate::fused::enabled() {
            let (w, b) = head.vector.parameters();
            Ok(crate::fused::conf_head(
                x,
                v,
                gg.ligand,
                gg.ligand_ptr,
                w,
                b,
                head.mlp.parameters(),
                head.alpha,
                head.scale,
            ))
        } else {
            let raw = head.vector.vector(v).squeeze_dim::<2>(2);
            let len = raw.clone().powf_scalar(2.0).sum_dim(1).sqrt() + 1e-5;
            Ok(raw / len * (head.mlp.forward(x) * head.alpha).tanh() * head.scale)
        }
    }
    pub fn pocket(&self, g: &Graph) -> Tensor<2> {
        if self.strict_pocket {
            crate::strict_matmul::with(|| self.pocket_impl(g))
        } else {
            self.pocket_impl(g)
        }
    }
    fn pocket_impl(&self, g: &Graph) -> Tensor<2> {
        let gg = GpuGraph::upload_mode(g, &self.device, self.pure);
        let (_, v) = if self.pure && crate::fused::enabled() {
            self.backbone.fused_forward(
                &gg,
                8,
                self.pocket_atom.clone(),
                self.pocket_res.clone(),
                self.atomic.clone(),
                self.atomic.clone(),
                self.task.clone(),
                self.pocket_edge.clone(),
                self.pocket_edge.clone(),
                0,
            )
        } else {
            let x = embed(&self.pocket_atom, gg.x.clone())
                + embed(&self.pocket_res, gg.chirality.clone());
            let e = embed(&self.pocket_edge, gg.types.clone());
            self.backbone.forward(x, e, &gg, 8)
        };
        self.pocket_out
            .vector(v.select(0, gg.ligand))
            .squeeze_dim(2)
    }
    pub fn rank(&self, g: &Graph) -> Tensor<2> {
        if self.strict_pocket {
            crate::strict_matmul::with(|| self.rank_impl(g))
        } else {
            self.rank_impl(g)
        }
    }
    fn rank_impl(&self, g: &Graph) -> Tensor<2> {
        let gg = GpuGraph::upload_mode(g, &self.device, self.pure);
        let (x, _) = if self.pure && crate::fused::enabled() {
            self.backbone.fused_forward(
                &gg,
                8,
                self.rank_atom.clone(),
                self.rank_atom.clone(),
                self.atomic.clone(),
                self.atomic.clone(),
                self.task.clone(),
                self.rank_edge.clone(),
                self.rank_edge.clone(),
                1,
            )
        } else {
            let x = embed(&self.rank_atom, gg.x.clone());
            let e = embed(&self.rank_edge, gg.types.clone());
            self.backbone.forward(x, e, &gg, 8)
        };
        self.rank_out.forward(x.select(0, gg.ligand))
    }
    pub fn dock(&self, g: &Graph, time: f32) -> DockOutput {
        self.dock_gpu(GpuGraph::upload_mode(g, &self.device, self.pure), time)
    }
    pub fn dock_gpu(&self, gg: GpuGraph, time: f32) -> DockOutput {
        self.dock_uploaded(gg, self.time_tensor(time))
    }
    pub fn dock_uploaded(&self, gg: GpuGraph, time: Tensor<1>) -> DockOutput {
        #[cfg(feature = "validation")]
        let _local_scope = crate::fused::local::docking_scope();
        let dt = ((self.time_offset.clone().neg() + time).powf_scalar(2.0) * self.time_coeff)
            .exp()
            .unsqueeze();
        let te = self.time_linear.forward(dt);
        let (x, v) = if self.pure && crate::fused::enabled() {
            self.backbone.fused_forward(
                &gg,
                6,
                self.atomic.clone(),
                self.chiral.clone(),
                self.ligand.clone(),
                te,
                self.task.clone(),
                self.edge.clone(),
                self.edge_chiral.clone(),
                2,
            )
        } else {
            let task = self.task.clone().slice([0..1, 0..128]);
            let x = embed(&self.atomic, gg.x.clone())
                + embed(&self.chiral, gg.chirality.clone())
                + embed(&self.ligand, gg.ligand_mask.clone())
                + te
                + task;
            let e = embed(&self.edge, gg.types.clone())
                + embed(&self.edge_chiral, gg.edge_chiral.clone());
            self.backbone.forward(x, e, &gg, 6)
        };
        if self.pure && crate::fused::enabled() {
            let (rw, rb) = self.dock_out.parameters();
            let p = self.dock_mlp.parameters();
            let (aw0, ab0) = self.axis0.parameters();
            let (aw, ab) = self.axis.parameters();
            let (tw, tb) = self.theta.parameters();
            let (sw, sb) = self.shift.parameters();
            let (velocity, axis, theta, shift) = crate::fused::dock_head(
                x,
                v,
                gg.ligand,
                gg.ligand_ptr,
                rw,
                rb,
                p[0].0.clone(),
                p[0].1.clone(),
                p[1].0.clone(),
                p[1].1.clone(),
                p[2].0.clone(),
                p[2].1.clone(),
                aw0,
                ab0,
                aw,
                ab,
                tw,
                tb,
                sw,
                sb,
                self.alpha,
                self.scale,
            );
            return DockOutput {
                velocity,
                axis,
                theta,
                shift,
            };
        }
        let x = x.select(0, gg.ligand.clone());
        let v = v.select(0, gg.ligand.clone());
        let l = v.dims()[0];
        let raw = self.dock_out.vector(v.clone()).squeeze_dim::<2>(2);
        let len = raw.clone().powf_scalar(2.0).sum_dim(1).sqrt() + 1e-5;
        let velocity =
            raw / len * (self.dock_mlp.forward(x.clone()) * self.alpha).tanh() * self.scale;
        let avg = kernels::pool(v.clone().reshape([l, 384]), gg.ligand_ptr.clone(), 0)
            .reshape([gg.groups, 3, 128]);
        let rotavg = kernels::pool(
            self.axis0.vector(v).reshape([l, 384]),
            gg.ligand_ptr.clone(),
            0,
        )
        .reshape([gg.groups, 3, 128]);
        DockOutput {
            velocity,
            axis: self.axis.vector(rotavg).squeeze_dim(2),
            theta: self.theta.forward(kernels::pool(x, gg.ligand_ptr, 1)),
            shift: self.shift.vector(avg).mean_dim(2).squeeze_dim(2),
        }
    }
}
pub struct PoseRanker {
    pub(crate) half: bool,
    pub(crate) strict_fp32: bool,
    pub target_encoding: crate::scoring::TargetEncoding,
    device: Device,
    pure: bool,
    backbone: Backbone,
    atomic: Tensor<2>,
    ligand: Tensor<2>,
    edge: Tensor<2>,
    output: Mlp,
    num_layers: usize,
}
impl PoseRanker {
    pub fn load_fp32(
        path: &Path,
        device: &Device,
        encoding: crate::scoring::TargetEncoding,
        strict: bool,
    ) -> Result<Self> {
        let mut model = Self::load_mode_with_encoding(path, device, false, false, encoding)?;
        model.strict_fp32 = strict;
        Ok(model)
    }

    pub fn load(path: &Path, device: &Device, half: bool) -> Result<Self> {
        Self::load_mode(path, device, half, false)
    }
    pub fn load_mode(path: &Path, device: &Device, half: bool, pure: bool) -> Result<Self> {
        Self::load_mode_with_encoding(path, device, half, pure, Default::default())
    }
    pub fn load_mode_with_encoding(
        path: &Path,
        device: &Device,
        half: bool,
        pure: bool,
        target_encoding: crate::scoring::TargetEncoding,
    ) -> Result<Self> {
        let mut w = Weights::open(path, device, half || pure)?;
        w.pure = pure;
        let num_layers = (0..32)
            .take_while(|i| {
                w.contains(&format!(
                    "model.representation.interactions.{i}.lin_Q.weight"
                ))
            })
            .count();
        ensure!(
            matches!(num_layers, 3 | 6),
            "unsupported PoseRanker layer count {num_layers}"
        );
        let backbone = Backbone::load(&mut w, num_layers, 6.0)?;
        let span = backbone.deep_residual.as_ref().map_or(0, |deep| deep.span);
        ensure!(
            (num_layers, span) == (3, 0) || (num_layers, span) == (6, 3),
            "unsupported PoseRanker deep residual span {span} for {num_layers} layers"
        );
        let m = Self {
            half,
            strict_fp32: false,
            target_encoding,
            device: device.clone(),
            pure,
            backbone,
            atomic: w.tensor("model.atom_encoder.atomic_num_emb.weight")?,
            ligand: w.tensor("model.atom_encoder.ligand_mask_emb.weight")?,
            edge: w.tensor("model.edge_encoder.bond_type_emb.weight")?,
            output: Mlp::load(&mut w, "model.output.output_layer")?,
            num_layers,
        };
        let (a, b) = w.count();
        eprintln!(
            "Pose checkpoint ({} layers): loaded {a}/{b} tensors",
            m.num_layers
        );
        w.finish()?;
        Ok(m)
    }
    pub fn uses_half_storage(&self) -> bool {
        self.pure
    }
    pub fn score(&self, g: &Graph) -> Tensor<2> {
        self.score_uploaded(GpuGraph::upload_mode(g, &self.device, self.pure))
    }
    pub fn score_uploaded(&self, gg: GpuGraph) -> Tensor<2> {
        let raw = self.raw_score_uploaded(gg);
        if self.target_encoding.target_scale == 1.0 && self.target_encoding.target_offset == 0.0 {
            crate::scoring::softplus(raw)
        } else {
            crate::scoring::softplus(self.target_encoding.decode(raw))
        }
    }
    /// Raw model output, matching official Docking_pose_ranker::forward.
    /// Inference callers should use score(), which also applies Softplus.
    pub fn raw_score(&self, g: &Graph) -> Tensor<2> {
        self.raw_score_uploaded(GpuGraph::upload_mode(g, &self.device, self.pure))
    }
    pub fn raw_score_uploaded(&self, gg: GpuGraph) -> Tensor<2> {
        if self.strict_fp32 {
            crate::strict_matmul::with(|| self.raw_score_impl(gg))
        } else {
            self.raw_score_impl(gg)
        }
    }
    fn raw_score_impl(&self, gg: GpuGraph) -> Tensor<2> {
        let (x, v) = if self.pure && crate::fused::enabled() {
            self.backbone.fused_forward(
                &gg,
                self.num_layers,
                self.atomic.clone(),
                self.ligand.clone(),
                self.atomic.clone(),
                self.atomic.clone(),
                self.atomic.clone(),
                self.edge.clone(),
                self.edge.clone(),
                3,
            )
        } else {
            let x = embed(&self.atomic, gg.x.clone()) + embed(&self.ligand, gg.ligand_mask.clone());
            let e = embed(&self.edge, gg.types.clone());
            self.backbone.forward(x, e, &gg, self.num_layers)
        };
        let x = x.select(0, gg.ligand.clone());
        let v = norm(v.select(0, gg.ligand));
        let features = Tensor::cat(vec![x, v], 1);
        let max = kernels::pool(features.clone(), gg.ligand_ptr.clone(), 1);
        let mean = kernels::pool(features, gg.ligand_ptr, 0);
        self.output.forward(Tensor::cat(vec![max, mean], 1))
    }
}
/// Fallible readback: allocation failures must reach the runtime's batch backoff.
pub fn try_download<const D: usize>(x: Tensor<D>) -> Result<Vec<f32>> {
    Ok(x.try_into_data()?.convert::<f32>().try_to_vec::<f32>()?)
}
pub fn download<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}
pub fn download_points(x: Tensor<2>) -> Vec<Point> {
    download(x)
        .chunks_exact(3)
        .map(|v| [v[0], v[1], v[2]])
        .collect()
}

#[cfg(all(test, feature = "packed-weights"))]
mod packed_tests {
    use super::*;
    use anyhow::Context;

    #[test]
    #[ignore = "requires model checkpoints in COSMOL_ASSETS/ckpt"]
    fn default_weights_cover_device_layouts_and_conformation_head() -> Result<()> {
        let root = std::path::PathBuf::from(
            std::env::var_os("COSMOL_ASSETS")
                .context("set COSMOL_ASSETS to a checkpoint and fixture directory")?,
        )
        .join("ckpt");
        for name in ["Joint_all_v5.bpk", "Pose_ranker_v6.bpk"] {
            let packed = crate::packed_weights::PackedWeights::read(&root.join(name))?;
            let mut blocks = 0;
            for (name, data) in &packed.tensors {
                if let Some(prefix) = name.strip_suffix(":mma0") {
                    blocks += 1;
                    let original = data.as_slice::<half::f16>()?;
                    for k in [8, 16] {
                        let mut values: Vec<_> = original.iter().map(|v| v.to_f32()).collect();
                        let mut prefix_values = values[..crate::fused::packed::DW].to_vec();
                        crate::fused::native::pack_interaction(&mut prefix_values, k);
                        crate::fused::native::pack_values(&mut values, k);
                        assert_eq!(prefix_values, values[..crate::fused::packed::DW]);
                        let expected: Vec<_> =
                            values.into_iter().map(half::f16::from_f32).collect();
                        let actual = packed.get(&format!("{prefix}:mma{k}"))?;
                        assert_eq!(actual.as_slice::<half::f16>()?, expected);
                    }
                }
            }
            assert!(blocks > 0, "missing portable fused weights");
            // A prepared interaction uploads exactly the used prefix and still
            // reports the logical checkpoint tensors folded into that buffer.
            let mut w = Weights::open(&root.join(name), &Device::flex(), true)?;
            w.pure = true;
            let layer = "model.representation.interactions.0";
            let prefix = crate::fused::packed::load_interaction(&mut w, layer)?;
            assert_eq!(prefix.dims(), [crate::fused::packed::DW]);
            assert_eq!(w.count().0, 19);
            let data = prefix.into_data();
            let full = packed.get(&format!("fused:{layer}:mma0"))?;
            assert_eq!(
                data.as_slice::<half::f16>()?,
                &full.as_slice::<half::f16>()?[..crate::fused::packed::DW]
            );
        }
        // Device::flex uses the non-MMA layout without requiring a GPU.
        let device = Device::flex();
        let joint_path = root.join("Joint_all_v5.bpk");
        let mut joint = JointModel::load_mode(&joint_path, &device, true, true)?;
        joint.enable_conformations(&joint_path, true)?;
        assert!(joint.conf.is_some());
        let ranker = PoseRanker::load_mode(&root.join("Pose_ranker_v6.bpk"), &device, true, true)?;
        assert_eq!(ranker.num_layers, 6);
        Ok(())
    }
}
