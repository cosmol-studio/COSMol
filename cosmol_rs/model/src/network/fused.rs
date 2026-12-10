//! Production FP16 path: packed QKV, tiled edge MLP, CSR aggregation and fused update.
use super::*;

pub(super) struct Layer {
    packed: Tensor<1>,
    dyt: DyT,
    update: Update,
}
struct Update {
    mix: Tensor<2>,
    cross: Tensor<2>,
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
}
impl Update {
    fn load(w: &mut Weights, p: &str) -> Result<Self> {
        let mix = Linear::load(w, &format!("{p}.channel_mix"))?.matrix();
        let cross = Linear::load(w, &format!("{p}.linear_cross"))?.matrix();
        let (w1, b1) = Linear::load(w, &format!("{p}.intra_node_context_net.0"))?.parameters();
        let (w2, b2) = Linear::load(w, &format!("{p}.intra_node_context_net.2"))?.parameters();
        ensure!(
            mix.dims() == [128, 256]
                && cross.dims() == [128, 128]
                && w1.dims() == [256, 256]
                && w2.dims() == [256, 256]
                && b1.dims() == [256]
                && b2.dims() == [256],
            "unsupported fused update dimensions: {p}"
        );
        Ok(Self {
            mix,
            cross,
            w1,
            b1,
            w2,
            b2,
        })
    }
}

impl Layer {
    pub(super) fn load(w: &mut Weights, p: &str) -> Result<Self> {
        let packed = crate::fused::packed::load_interaction(w, p)?;
        let dyt = DyT::load(w, p)?;
        ensure!(
            dyt.w.dims() == [128] && dyt.b.dims() == [128] && dyt.wv.dims() == [128],
            "unsupported fused DyT dimensions: {p}"
        );
        Ok(Self {
            packed,
            dyt,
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
        if edge.dims()[0] == 0 {
            let (x, xv) = self.dyt.apply(x, xv);
            return self.update.forward(x, xv);
        }
        let weights = self.packed.clone();
        let (q, qv) = crate::fused::packed::qkv(x.clone(), xv.clone(), weights.clone());
        #[cfg(feature = "validation")]
        if crate::fused::local::enabled() {
            let (a, b) = crate::fused::local::forward(
                x,
                xv,
                q,
                qv,
                edge,
                unit,
                cut,
                g.src.clone(),
                g.dst.clone(),
                g.ptr.clone(),
                weights,
                self.dyt.w.clone(),
                self.dyt.b.clone(),
                self.dyt.wv.clone(),
                self.dyt.a,
                self.dyt.av,
            );
            return self.update.forward(a, b);
        }
        let (ep, fd) = crate::fused::tiled::edge(
            q.clone(),
            qv.clone(),
            edge,
            unit.clone(),
            g.src.clone(),
            g.dst.clone(),
            weights,
        );
        let (a, b) = kernels::aggregate_dyt(
            x,
            xv,
            q,
            qv,
            ep,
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
        self.update.forward(a, b)
    }
}

impl Update {
    fn forward(&self, x: Tensor<2>, xv: Tensor<3>) -> (Tensor<2>, Tensor<3>) {
        crate::fused::update(
            x,
            xv,
            self.mix.clone(),
            self.w1.clone(),
            self.b1.clone(),
            self.w2.clone(),
            self.b2.clone(),
            self.cross.clone(),
        )
    }
}
