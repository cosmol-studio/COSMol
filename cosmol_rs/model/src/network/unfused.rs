//! Unfused block composition (former baseline), also used for strict FP32.
//! Burn may still fuse elementwise expressions; no large fused MLP/edge blocks are used.
use super::*;

struct Interaction {
    qkv: Linear,
    qkv_vector: Linear,
    edge_value_projection: Linear,
    encoder: Linear,
    filter_direction: Linear,
    dyt: DyT,
}
impl Interaction {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        Ok(Self {
            qkv: Linear::packed(
                w,
                &[
                    &format!("{p}.lin_Q"),
                    &format!("{p}.lin_K"),
                    &format!("{p}.lin_V"),
                ],
            )?,
            qkv_vector: Linear::packed(
                w,
                &[
                    &format!("{p}.lin_Q_vec"),
                    &format!("{p}.lin_K_vec"),
                    &format!("{p}.lin_V_vec"),
                ],
            )?,
            edge_value_projection: Linear::packed(
                w,
                &[&format!("{p}.edge_V_j"), &format!("{p}.edge")],
            )?,
            encoder: Linear::load(w, &format!("{p}.edge_encoder.0"))?,
            filter_direction: Linear::packed(
                w,
                &[&format!("{p}.filter_mlp"), &format!("{p}.direction_mlp")],
            )?,
            dyt: DyT::load(w, p)?,
        })
    }
}
struct Update {
    mix: Linear,
    cross: Linear,
    context1: Linear,
    context2: Linear,
}
impl Update {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        Ok(Self {
            mix: Linear::load(w, &format!("{p}.channel_mix"))?,
            cross: Linear::load(w, &format!("{p}.linear_cross"))?,
            context1: Linear::load(w, &format!("{p}.intra_node_context_net.0"))?,
            context2: Linear::load(w, &format!("{p}.intra_node_context_net.2"))?,
        })
    }
}

pub(super) struct Layer {
    interaction: Interaction,
    update: Update,
}
impl Layer {
    pub(super) fn load(w: &mut Weights, p: &str) -> Result<Self> {
        Ok(Self {
            interaction: Interaction::load(w, p)?,
            update: Update::load(w, &p.replace(".interactions.", ".update."))?,
        })
    }
    pub(super) fn forward(
        &self,
        x: Tensor<2>,
        xv: Tensor<3>,
        edge: Tensor<2>,
        unit: Tensor<2>,
        cut: Tensor<1>,
        g: &GpuGraph,
    ) -> (Tensor<2>, Tensor<3>) {
        let (x, xv) = self.interaction.forward(x, xv, edge, unit, cut, g);
        self.update.forward(x, xv)
    }
}

impl Interaction {
    fn forward(
        &self,
        x: Tensor<2>,
        xv: Tensor<3>,
        edge: Tensor<2>,
        unit: Tensor<2>,
        cut: Tensor<1>,
        g: &GpuGraph,
    ) -> (Tensor<2>, Tensor<3>) {
        let [n, d] = x.dims();
        let e = edge.dims()[0];
        // With no messages only the residual normalization remains.
        if e == 0 {
            return self.dyt.apply(x, xv);
        }
        let (qkv, qkvv) = (
            self.qkv.forward(x.clone()),
            self.qkv_vector.vector(xv.clone()),
        );
        let edge = self.edge_value_projection.forward(edge);
        let att = if x.dtype() == burn::tensor::DType::F16 {
            kernels::attention_packed(
                qkv.clone(),
                qkvv.clone(),
                edge.clone(),
                unit.clone(),
                g.src.clone(),
                g.dst.clone(),
            )
        } else {
            kernels::attention(
                qkv.clone().slice([0..n, 0..d / 2]),
                qkv.clone().slice([0..n, d / 2..d]),
                qkvv.clone().slice([0..n, 0..3, 0..d / 2]),
                qkvv.clone().slice([0..n, 0..3, d / 2..d]),
                edge.clone().slice([0..e, d..2 * d]),
                unit.clone(),
                g.src.clone(),
                g.dst.clone(),
            )
        };
        let h = silu(self.encoder.forward(att));
        let fd = self.filter_direction.forward(h);
        if x.dtype() == burn::tensor::DType::F16 {
            return kernels::aggregate_dyt(
                x,
                xv,
                qkv,
                qkvv,
                edge,
                fd.clone(),
                fd,
                unit,
                cut,
                g.src.clone(),
                g.ptr.clone(),
                self.dyt.w.clone(),
                self.dyt.b.clone(),
                self.dyt.wv.clone(),
                self.dyt.a,
                self.dyt.av,
                true,
            );
        }
        let (x, xv) = kernels::aggregate(
            x,
            xv,
            qkv.slice([0..n, d..2 * d]),
            qkvv.slice([0..n, 0..3, d..2 * d]),
            edge.slice([0..e, 0..d]),
            fd.clone().slice([0..e, 0..2 * d]),
            silu(fd.slice([0..e, 2 * d..3 * d])),
            unit,
            cut,
            g.src.clone(),
            g.ptr.clone(),
        );
        self.dyt.apply(x, xv)
    }
}

impl Update {
    fn forward(&self, x: Tensor<2>, xv: Tensor<3>) -> (Tensor<2>, Tensor<3>) {
        let [n, d] = x.dims();
        let mix = self.mix.vector(xv.clone());
        if x.dtype() == burn::tensor::DType::F16 {
            let comb = self
                .context2
                .forward(silu(self.context1.forward(Tensor::cat(
                    vec![x.clone(), kernels::norm_packed(mix.clone())],
                    1,
                ))));
            let cross = self.cross.vector(kernels::cross_packed(mix.clone()));
            return kernels::update_packed(x, xv, mix, comb, cross);
        }
        let a = mix.clone().slice([0..n, 0..3, 0..d]);
        let b = mix.slice([0..n, 0..3, d..2 * d]);
        let comb = self.context2.forward(silu(
            self.context1
                .forward(Tensor::cat(vec![x.clone(), norm(a.clone())], 1)),
        ));
        let scalar = comb.clone().slice([0..n, 0..d]);
        let vector = comb.slice([0..n, d..2 * d]);
        (
            x + vector,
            xv + b.clone() * scalar.unsqueeze_dim::<3>(1) + self.cross.vector(cross3(a, b)),
        )
    }
}
