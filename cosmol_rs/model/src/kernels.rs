//! Memory-bounded graph blocks: avoid E×3×D messages and atomic scatter buffers.
use burn::{
    backend::{
        Backend, Dispatch, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{Int, Tensor},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::prelude::Tensor as KTensor;
use cubecl::prelude::*;

#[cube]
fn a2(t: &KTensor<f32>, i: usize, j: usize) -> f32 {
    t[i * t.stride(0) + j * t.stride(1)]
}
#[cube]
fn a3(t: &KTensor<f32>, i: usize, j: usize, k: usize) -> f32 {
    t[i * t.stride(0) + j * t.stride(1) + k * t.stride(2)]
}
#[cube]
fn ga2<F: Float>(t: &KTensor<F>, i: usize, j: usize) -> f32 {
    f32::cast_from(t[i * t.stride(0) + j * t.stride(1)])
}
#[cube]
fn ga3<F: Float>(t: &KTensor<F>, i: usize, j: usize, k: usize) -> f32 {
    f32::cast_from(t[i * t.stride(0) + j * t.stride(1) + k * t.stride(2)])
}
#[cube(launch)]
fn attention_kernel<F: Float>(
    q: &KTensor<F>,
    k: &KTensor<F>,
    qv: &KTensor<F>,
    kv: &KTensor<F>,
    edge: &KTensor<F>,
    unit: &KTensor<F>,
    src: &KTensor<i32>,
    dst: &KTensor<i32>,
    out: &mut [F],
    #[comptime] packed: bool,
) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() {
        let mut d = edge.shape(1);
        if packed {
            d /= 2;
        }
        let e = id / d;
        let c = id % d;
        let s = src[e] as usize;
        let t = dst[e] as usize;
        let mut v = 0.0f32;
        if c < d / 2 {
            let mut kc = c;
            if packed {
                kc += d / 2;
            }
            v = ga2(q, t, c) * ga2(k, s, kc);
        } else {
            let j = c - d / 2;
            let mut kj = j;
            if packed {
                kj += d / 2;
            }
            for axis in 0..3 {
                v += ga3(qv, t, axis, j) * (ga3(kv, s, axis, kj) + ga2(unit, e, axis));
            }
        }
        let mut ec = c;
        if packed {
            ec += d;
        }
        out[id] = F::cast_from(v * ga2(edge, e, ec));
    }
}
#[cube(launch)]
fn aggregate_kernel<F: Float>(
    x: &KTensor<F>,
    xv: &KTensor<F>,
    v: &KTensor<F>,
    vv: &KTensor<F>,
    ev: &KTensor<F>,
    filter: &KTensor<F>,
    direction: &KTensor<F>,
    unit: &KTensor<F>,
    cut: &KTensor<F>,
    src: &KTensor<i32>,
    ptr: &KTensor<i32>,
    out: &mut [F],
    outv: &mut [F],
    w: &KTensor<F>,
    b: &KTensor<F>,
    wv: &KTensor<F>,
    alpha: f32,
    alphav: f32,
    #[comptime] normalize: bool,
    #[comptime] packed: bool,
) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() {
        let d = x.shape(1);
        let node = id / d;
        let c = id % d;
        let mut scalar = 0.0f32;
        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        let mut vz = 0.0f32;
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        let mut dz = 0.0f32;
        for e in ptr[node] as usize..ptr[node + 1] as usize {
            let s = src[e] as usize;
            let cutoff = f32::cast_from(cut[e]);
            let f = ga2(filter, e, c) * cutoff;
            let fv = ga2(filter, e, d + c) * cutoff;
            let mut vc = c;
            let mut dc = c;
            if packed {
                vc += d;
                dc += 2 * d;
            }
            let mut dir = ga2(direction, e, dc);
            if packed {
                dir = f32::cast_from(F::cast_from(dir / (1.0 + f32::exp(-dir))));
            }
            let a = dir * cutoff;
            scalar += f * (ga2(v, s, vc) + ga2(ev, e, c));
            vx += fv * ga3(vv, s, 0, vc);
            vy += fv * ga3(vv, s, 1, vc);
            vz += fv * ga3(vv, s, 2, vc);
            dx += a * ga2(unit, e, 0);
            dy += a * ga2(unit, e, 1);
            dz += a * ga2(unit, e, 2);
        }
        let sx = scalar + ga2(x, node, c);
        let ax = vx + dx + ga3(xv, node, 0, c);
        let ay = vy + dy + ga3(xv, node, 1, c);
        let az = vz + dz + ga3(xv, node, 2, c);
        if normalize {
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(alphav * len) / (len + 1e-12) * f32::cast_from(wv[c]);
            out[id] =
                F::cast_from(f32::tanh(alpha * sx) * f32::cast_from(w[c]) + f32::cast_from(b[c]));
            outv[node * 3 * d + c] = F::cast_from(ax * scale);
            outv[(node * 3 + 1) * d + c] = F::cast_from(ay * scale);
            outv[(node * 3 + 2) * d + c] = F::cast_from(az * scale);
        } else {
            out[id] = F::cast_from(sx);
            outv[node * 3 * d + c] = F::cast_from(ax);
            outv[(node * 3 + 1) * d + c] = F::cast_from(ay);
            outv[(node * 3 + 2) * d + c] = F::cast_from(az);
        }
    }
}
#[cube(launch)]
fn pool_kernel<F: Float>(x: &KTensor<F>, ptr: &KTensor<i32>, out: &mut [F], #[comptime] mode: u32) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() {
        let d = x.shape(1);
        let g = id / d;
        let c = id % d;
        let start = ptr[g] as usize;
        let end = ptr[g + 1] as usize;
        let mut v = 0.0f32;
        if mode == 1 {
            v = -3.4028234e38f32;
        }
        for i in start..end {
            let a = ga2(x, i, c);
            if mode == 1 {
                v = f32::max(v, a);
            } else {
                v += a;
            }
        }
        if mode == 0 {
            v /= f32::max((end - start) as f32, 1.0);
        }
        out[id] = F::cast_from(v);
    }
}

#[backend_extension(Cube, Fusion)]
pub trait Blocks: Backend {
    #[fusion(dtype=x,shape=burn::tensor::Shape::new([x[0],x[2]/2]))]
    fn norm_packed(x: FloatTensor<Self>) -> FloatTensor<Self>;
    #[fusion(dtype=x,shape=burn::tensor::Shape::new([x[0],3,x[2]/2]))]
    fn cross_packed(x: FloatTensor<Self>) -> FloatTensor<Self>;
    #[fusion(meta=|x,xv,_mix,_comb,_cross|(x.clone(),xv.clone()))]
    fn update_packed(
        x: FloatTensor<Self>,
        xv: FloatTensor<Self>,
        mix: FloatTensor<Self>,
        comb: FloatTensor<Self>,
        cross: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(dtype=edge,shape=burn::tensor::Shape::new([edge[0],edge[1]/2]))]
    fn attention_packed(
        qkv: FloatTensor<Self>,
        qkvv: FloatTensor<Self>,
        edge: FloatTensor<Self>,
        unit: FloatTensor<Self>,
        src: IntTensor<Self>,
        dst: IntTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(meta=|x,xv,_v,_vv,_ev,_filter,_direction,_unit,_cut,_src,_ptr,_w,_b,_wv,_a,_av,_packed|(x.clone(),xv.clone()))]
    fn aggregate_dyt(
        x: FloatTensor<Self>,
        xv: FloatTensor<Self>,
        v: FloatTensor<Self>,
        vv: FloatTensor<Self>,
        ev: FloatTensor<Self>,
        filter: FloatTensor<Self>,
        direction: FloatTensor<Self>,
        unit: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        src: IntTensor<Self>,
        ptr: IntTensor<Self>,
        w: FloatTensor<Self>,
        b: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        a: f32,
        av: f32,
        packed: bool,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(dtype = x, shape = burn::tensor::Shape::new([x[0],x[2]]))]
    fn vector_norm(x: FloatTensor<Self>) -> FloatTensor<Self>;
    #[fusion(meta=|x,xv,_w,_b,_wv,_a,_av|(x.clone(),xv.clone()))]
    fn dyt(
        x: FloatTensor<Self>,
        xv: FloatTensor<Self>,
        w: FloatTensor<Self>,
        b: FloatTensor<Self>,
        wv: FloatTensor<Self>,
        a: f32,
        av: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(dtype = edge, shape = edge)]
    fn attention(
        q: FloatTensor<Self>,
        k: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        kv: FloatTensor<Self>,
        edge: FloatTensor<Self>,
        unit: FloatTensor<Self>,
        src: IntTensor<Self>,
        dst: IntTensor<Self>,
    ) -> FloatTensor<Self>;
    #[fusion(meta=|x,xv,_v,_vv,_ev,_filter,_direction,_unit,_cut,_src,_ptr|(x.clone(),xv.clone()))]
    fn aggregate(
        x: FloatTensor<Self>,
        xv: FloatTensor<Self>,
        v: FloatTensor<Self>,
        vv: FloatTensor<Self>,
        ev: FloatTensor<Self>,
        filter: FloatTensor<Self>,
        direction: FloatTensor<Self>,
        unit: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        src: IntTensor<Self>,
        ptr: IntTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(dtype = x, shape = burn::tensor::Shape::new([ptr.num_elements()-1,x[1]]))]
    fn pool(x: FloatTensor<Self>, ptr: IntTensor<Self>, mode: u32) -> FloatTensor<Self>;
}
#[cube(launch)]
fn norm_kernel<F: Float>(x: &KTensor<F>, out: &mut [F], #[comptime] packed: bool) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() {
        let mut d = x.shape(2);
        if packed {
            d /= 2;
        }
        let n = id / d;
        let c = id % d;
        let a = ga3(x, n, 0, c);
        let b = ga3(x, n, 1, c);
        let v = ga3(x, n, 2, c);
        out[id] = F::cast_from(f32::sqrt(a * a + b * b + v * v));
    }
}
#[cube(launch)]
fn cross_kernel<F: Float>(x: &KTensor<F>, out: &mut [F]) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() / 3 {
        let d = x.shape(2) / 2;
        let n = id / d;
        let c = id % d;
        let ax = ga3(x, n, 0, c);
        let ay = ga3(x, n, 1, c);
        let az = ga3(x, n, 2, c);
        let bx = ga3(x, n, 0, d + c);
        let by = ga3(x, n, 1, d + c);
        let bz = ga3(x, n, 2, d + c);
        out[n * 3 * d + c] = F::cast_from(ay * bz - az * by);
        out[(n * 3 + 1) * d + c] = F::cast_from(az * bx - ax * bz);
        out[(n * 3 + 2) * d + c] = F::cast_from(ax * by - ay * bx);
    }
}
#[cube(launch)]
fn update_kernel<F: Float>(
    x: &KTensor<F>,
    xv: &KTensor<F>,
    mix: &KTensor<F>,
    comb: &KTensor<F>,
    cross: &KTensor<F>,
    out: &mut [F],
    outv: &mut [F],
) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() {
        let d = x.shape(1);
        let n = id / d;
        let c = id % d;
        let alpha = ga2(comb, n, c);
        out[id] = F::cast_from(ga2(x, n, c) + ga2(comb, n, d + c));
        for axis in 0..3 {
            outv[(n * 3 + axis) * d + c] = F::cast_from(
                ga3(xv, n, axis, c) + ga3(mix, n, axis, d + c) * alpha + ga3(cross, n, axis, c),
            );
        }
    }
}
#[cube(launch)]
fn dyt_kernel<F: Float>(
    x: &KTensor<F>,
    xv: &KTensor<F>,
    w: &KTensor<F>,
    b: &KTensor<F>,
    wv: &KTensor<F>,
    out: &mut [F],
    outv: &mut [F],
    alpha: f32,
    alphav: f32,
) {
    let id = ABSOLUTE_POS as usize;
    if id < out.len() {
        let d = x.shape(1);
        let n = id / d;
        let c = id % d;
        let vx = ga3(xv, n, 0, c);
        let vy = ga3(xv, n, 1, c);
        let vz = ga3(xv, n, 2, c);
        let len = f32::sqrt(vx * vx + vy * vy + vz * vz);
        let scale = f32::tanh(alphav * len) / (len + 1e-12) * f32::cast_from(wv[c]);
        out[id] = F::cast_from(
            f32::tanh(alpha * ga2(x, n, c)) * f32::cast_from(w[c]) + f32::cast_from(b[c]),
        );
        outv[n * 3 * d + c] = F::cast_from(vx * scale);
        outv[(n * 3 + 1) * d + c] = F::cast_from(vy * scale);
        outv[(n * 3 + 2) * d + c] = F::cast_from(vz * scale);
    }
}
fn output(like: &CubeTensor, shape: burn::tensor::Shape) -> CubeTensor {
    let h = like.client.empty(shape.num_elements() * like.dtype.size());
    CubeTensor::new_contiguous(
        like.client.clone(),
        like.device.clone(),
        shape,
        h,
        like.dtype,
    )
}
fn dim(n: usize) -> CubeCount {
    CubeCount::Static(n.div_ceil(256) as u32, 1, 1)
}
impl Blocks for CubeBackend {
    fn norm_packed(x: CubeTensor) -> CubeTensor {
        let out = output(
            &x,
            burn::tensor::Shape::new([x.meta.shape()[0], x.meta.shape()[2] / 2]),
        );
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    norm_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        true,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        out
    }
    fn cross_packed(x: CubeTensor) -> CubeTensor {
        let out = output(
            &x,
            burn::tensor::Shape::new([x.meta.shape()[0], 3, x.meta.shape()[2] / 2]),
        );
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    cross_kernel::launch::<$f>(
                        &client,
                        dim(n / 3),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        out
    }
    fn update_packed(
        x: CubeTensor,
        xv: CubeTensor,
        mix: CubeTensor,
        comb: CubeTensor,
        cross: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let out = output(&x, x.meta.shape().clone());
        let outv = output(&xv, xv.meta.shape().clone());
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    update_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        xv.into_tensor_arg(),
                        mix.into_tensor_arg(),
                        comb.into_tensor_arg(),
                        cross.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        BufferArg::from_raw_parts(outv.handle.clone(), n * 3),
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        (out, outv)
    }
    fn attention_packed(
        qkv: CubeTensor,
        qkvv: CubeTensor,
        edge: CubeTensor,
        unit: CubeTensor,
        src: CubeTensor,
        dst: CubeTensor,
    ) -> CubeTensor {
        let out = output(
            &edge,
            burn::tensor::Shape::new([edge.meta.shape()[0], edge.meta.shape()[1] / 2]),
        );
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    attention_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        qkv.clone().into_tensor_arg(),
                        qkv.into_tensor_arg(),
                        qkvv.clone().into_tensor_arg(),
                        qkvv.into_tensor_arg(),
                        edge.into_tensor_arg(),
                        unit.into_tensor_arg(),
                        src.into_tensor_arg(),
                        dst.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        true,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        out
    }
    fn aggregate_dyt(
        x: CubeTensor,
        xv: CubeTensor,
        v: CubeTensor,
        vv: CubeTensor,
        ev: CubeTensor,
        filter: CubeTensor,
        direction: CubeTensor,
        unit: CubeTensor,
        cut: CubeTensor,
        src: CubeTensor,
        ptr: CubeTensor,
        w: CubeTensor,
        b: CubeTensor,
        wv: CubeTensor,
        a: f32,
        av: f32,
        packed: bool,
    ) -> (CubeTensor, CubeTensor) {
        let out = output(&x, x.meta.shape().clone());
        let outv = output(&xv, xv.meta.shape().clone());
        if crate::csr::eligible(
            &x, &xv, &v, &vv, &ev, &filter, &direction, &w, &b, &wv, packed,
        ) {
            crate::csr::launch(
                x, xv, v, vv, ev, filter, direction, unit, cut, src, ptr, &out, &outv, w, b, wv, a,
                av,
            );
            return (out, outv);
        }
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        let block = if x.dtype == burn::tensor::DType::F16 && packed {
            crate::csr::config().1
        } else {
            256
        };
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    aggregate_kernel::launch::<$f>(
                        &client,
                        CubeCount::Static(n.div_ceil(block) as u32, 1, 1),
                        CubeDim::new_1d(block as u32),
                        x.into_tensor_arg(),
                        xv.into_tensor_arg(),
                        v.into_tensor_arg(),
                        vv.into_tensor_arg(),
                        ev.into_tensor_arg(),
                        filter.into_tensor_arg(),
                        direction.into_tensor_arg(),
                        unit.into_tensor_arg(),
                        cut.into_tensor_arg(),
                        src.into_tensor_arg(),
                        ptr.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        BufferArg::from_raw_parts(outv.handle.clone(), n * 3),
                        w.into_tensor_arg(),
                        b.into_tensor_arg(),
                        wv.into_tensor_arg(),
                        a,
                        av,
                        true,
                        packed,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        (out, outv)
    }
    fn vector_norm(x: CubeTensor) -> CubeTensor {
        let out = output(
            &x,
            burn::tensor::Shape::new([x.meta.shape()[0], x.meta.shape()[2]]),
        );
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    norm_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        false,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        out
    }
    fn dyt(
        x: CubeTensor,
        xv: CubeTensor,
        w: CubeTensor,
        b: CubeTensor,
        wv: CubeTensor,
        a: f32,
        av: f32,
    ) -> (CubeTensor, CubeTensor) {
        let out = output(&x, x.meta.shape().clone());
        let outv = output(&xv, xv.meta.shape().clone());
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    dyt_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        xv.into_tensor_arg(),
                        w.into_tensor_arg(),
                        b.into_tensor_arg(),
                        wv.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        BufferArg::from_raw_parts(outv.handle.clone(), n * 3),
                        a,
                        av,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        (out, outv)
    }
    fn attention(
        q: CubeTensor,
        k: CubeTensor,
        qv: CubeTensor,
        kv: CubeTensor,
        edge: CubeTensor,
        unit: CubeTensor,
        src: CubeTensor,
        dst: CubeTensor,
    ) -> CubeTensor {
        let out = output(&edge, edge.meta.shape().clone());
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        let edge_dtype = edge.dtype;
        if n == 0 {
            return out;
        }
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    attention_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        q.into_tensor_arg(),
                        k.into_tensor_arg(),
                        qv.into_tensor_arg(),
                        kv.into_tensor_arg(),
                        edge.into_tensor_arg(),
                        unit.into_tensor_arg(),
                        src.into_tensor_arg(),
                        dst.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        false,
                    );
                }
            };
        }
        match edge_dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        out
    }
    fn aggregate(
        x: CubeTensor,
        xv: CubeTensor,
        v: CubeTensor,
        vv: CubeTensor,
        ev: CubeTensor,
        filter: CubeTensor,
        direction: CubeTensor,
        unit: CubeTensor,
        cut: CubeTensor,
        src: CubeTensor,
        ptr: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let out = output(&x, x.meta.shape().clone());
        let outv = output(&xv, xv.meta.shape().clone());
        let n = out.meta.shape().num_elements();
        let client = out.client.clone();
        let dummy = x.clone();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    aggregate_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        xv.into_tensor_arg(),
                        v.into_tensor_arg(),
                        vv.into_tensor_arg(),
                        ev.into_tensor_arg(),
                        filter.into_tensor_arg(),
                        direction.into_tensor_arg(),
                        unit.into_tensor_arg(),
                        cut.into_tensor_arg(),
                        src.into_tensor_arg(),
                        ptr.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        BufferArg::from_raw_parts(outv.handle.clone(), n * 3),
                        dummy.clone().into_tensor_arg(),
                        dummy.clone().into_tensor_arg(),
                        dummy.clone().into_tensor_arg(),
                        0.0,
                        0.0,
                        false,
                        false,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        (out, outv)
    }
    fn pool(x: CubeTensor, ptr: CubeTensor, mode: u32) -> CubeTensor {
        let out = output(
            &x,
            burn::tensor::Shape::new([ptr.meta.shape().num_elements() - 1, x.meta.shape()[1]]),
        );
        let client = out.client.clone();
        let n = out.meta.shape().num_elements();
        macro_rules! launch {
            ($f:ty) => {
                unsafe {
                    pool_kernel::launch::<$f>(
                        &client,
                        dim(n),
                        CubeDim::new_1d(256),
                        x.into_tensor_arg(),
                        ptr.into_tensor_arg(),
                        BufferArg::from_raw_parts(out.handle.clone(), n),
                        mode,
                    );
                }
            };
        }
        match out.dtype {
            burn::tensor::DType::F16 => launch!(half::f16),
            _ => launch!(f32),
        }
        out
    }
}
pub fn vector_norm(x: Tensor<3>) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as Blocks>::vector_norm(x.into_dispatch()))
}
pub fn norm_packed(x: Tensor<3>) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as Blocks>::norm_packed(x.into_dispatch()))
}
pub fn cross_packed(x: Tensor<3>) -> Tensor<3> {
    Tensor::from_dispatch(<Dispatch as Blocks>::cross_packed(x.into_dispatch()))
}
pub fn update_packed(
    x: Tensor<2>,
    xv: Tensor<3>,
    mix: Tensor<3>,
    comb: Tensor<2>,
    cross: Tensor<3>,
) -> (Tensor<2>, Tensor<3>) {
    let (x, v) = <Dispatch as Blocks>::update_packed(
        x.into_dispatch(),
        xv.into_dispatch(),
        mix.into_dispatch(),
        comb.into_dispatch(),
        cross.into_dispatch(),
    );
    (Tensor::from_dispatch(x), Tensor::from_dispatch(v))
}
pub fn attention_packed(
    qkv: Tensor<2>,
    qkvv: Tensor<3>,
    edge: Tensor<2>,
    unit: Tensor<2>,
    src: Tensor<1, Int>,
    dst: Tensor<1, Int>,
) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as Blocks>::attention_packed(
        qkv.into_dispatch(),
        qkvv.into_dispatch(),
        edge.into_dispatch(),
        unit.into_dispatch(),
        src.into_dispatch(),
        dst.into_dispatch(),
    ))
}
pub fn aggregate_dyt(
    x: Tensor<2>,
    xv: Tensor<3>,
    v: Tensor<2>,
    vv: Tensor<3>,
    ev: Tensor<2>,
    filter: Tensor<2>,
    direction: Tensor<2>,
    unit: Tensor<2>,
    cut: Tensor<1>,
    src: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    w: Tensor<1>,
    b: Tensor<1>,
    wv: Tensor<1>,
    a: f32,
    av: f32,
    packed: bool,
) -> (Tensor<2>, Tensor<3>) {
    let (x, y) = <Dispatch as Blocks>::aggregate_dyt(
        x.into_dispatch(),
        xv.into_dispatch(),
        v.into_dispatch(),
        vv.into_dispatch(),
        ev.into_dispatch(),
        filter.into_dispatch(),
        direction.into_dispatch(),
        unit.into_dispatch(),
        cut.into_dispatch(),
        src.into_dispatch(),
        ptr.into_dispatch(),
        w.into_dispatch(),
        b.into_dispatch(),
        wv.into_dispatch(),
        a,
        av,
        packed,
    );
    (Tensor::from_dispatch(x), Tensor::from_dispatch(y))
}
pub fn dyt(
    x: Tensor<2>,
    xv: Tensor<3>,
    w: Tensor<1>,
    b: Tensor<1>,
    wv: Tensor<1>,
    a: f32,
    av: f32,
) -> (Tensor<2>, Tensor<3>) {
    let (x, v) = <Dispatch as Blocks>::dyt(
        x.into_dispatch(),
        xv.into_dispatch(),
        w.into_dispatch(),
        b.into_dispatch(),
        wv.into_dispatch(),
        a,
        av,
    );
    (Tensor::from_dispatch(x), Tensor::from_dispatch(v))
}
pub fn attention(
    q: Tensor<2>,
    k: Tensor<2>,
    qv: Tensor<3>,
    kv: Tensor<3>,
    edge: Tensor<2>,
    unit: Tensor<2>,
    src: Tensor<1, Int>,
    dst: Tensor<1, Int>,
) -> Tensor<2> {
    #[cfg(feature = "validation")]
    if reference::enabled() {
        return reference::attention(q, k, qv, kv, edge, unit, src, dst);
    }
    Tensor::from_dispatch(<Dispatch as Blocks>::attention(
        q.into_dispatch(),
        k.into_dispatch(),
        qv.into_dispatch(),
        kv.into_dispatch(),
        edge.into_dispatch(),
        unit.into_dispatch(),
        src.into_dispatch(),
        dst.into_dispatch(),
    ))
}
pub fn aggregate(
    x: Tensor<2>,
    xv: Tensor<3>,
    v: Tensor<2>,
    vv: Tensor<3>,
    ev: Tensor<2>,
    filter: Tensor<2>,
    direction: Tensor<2>,
    unit: Tensor<2>,
    cut: Tensor<1>,
    src: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
) -> (Tensor<2>, Tensor<3>) {
    #[cfg(feature = "validation")]
    if reference::enabled() {
        return reference::aggregate(x, xv, v, vv, ev, filter, direction, unit, cut, src, ptr);
    }
    let (a, b) = <Dispatch as Blocks>::aggregate(
        x.into_dispatch(),
        xv.into_dispatch(),
        v.into_dispatch(),
        vv.into_dispatch(),
        ev.into_dispatch(),
        filter.into_dispatch(),
        direction.into_dispatch(),
        unit.into_dispatch(),
        cut.into_dispatch(),
        src.into_dispatch(),
        ptr.into_dispatch(),
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}
pub fn pool(x: Tensor<2>, ptr: Tensor<1, Int>, mode: u32) -> Tensor<2> {
    #[cfg(feature = "validation")]
    if reference::enabled() {
        return reference::pool(x, ptr, mode);
    }
    Tensor::from_dispatch(<Dispatch as Blocks>::pool(
        x.into_dispatch(),
        ptr.into_dispatch(),
        mode,
    ))
}

/// Deliberately materialized gather/message/scatter formulas for validation only.
/// This code is excluded from production builds.
#[cfg(feature = "validation")]
pub mod reference {
    use super::*;
    use std::cell::Cell;
    thread_local! {static ACTIVE:Cell<bool>=const {Cell::new(false)};}
    pub fn enabled() -> bool {
        ACTIVE.get()
    }
    pub fn with<T>(f: impl FnOnce() -> T) -> T {
        struct Reset(bool);
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE.set(self.0);
            }
        }
        let old = ACTIVE.replace(true);
        let _reset = Reset(old);
        f()
    }
    pub fn attention(
        q: Tensor<2>,
        k: Tensor<2>,
        qv: Tensor<3>,
        kv: Tensor<3>,
        edge: Tensor<2>,
        unit: Tensor<2>,
        src: Tensor<1, Int>,
        dst: Tensor<1, Int>,
    ) -> Tensor<2> {
        let a = q.select(0, dst.clone()) * k.select(0, src.clone());
        let b = (qv.select(0, dst) * (kv.select(0, src) + unit.unsqueeze_dim::<3>(2)))
            .sum_dim(1)
            .squeeze_dim(1);
        Tensor::cat(vec![a, b], 1) * edge
    }
    pub fn aggregate(
        x: Tensor<2>,
        xv: Tensor<3>,
        v: Tensor<2>,
        vv: Tensor<3>,
        ev: Tensor<2>,
        filter: Tensor<2>,
        direction: Tensor<2>,
        unit: Tensor<2>,
        cut: Tensor<1>,
        src: Tensor<1, Int>,
        ptr: Tensor<1, Int>,
    ) -> (Tensor<2>, Tensor<3>) {
        let [n, d] = x.dims();
        let e = ev.dims()[0];
        let device = x.device();
        let p = ptr
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .unwrap();
        let dst: Vec<i32> = (0..n)
            .flat_map(|i| std::iter::repeat_n(i as i32, (p[i + 1] - p[i]) as usize))
            .collect();
        let dst = crate::network::ints(dst, &device);
        let filter = filter * cut.clone().unsqueeze_dim::<2>(1);
        let scalar = filter.clone().slice([0..e, 0..d]) * (v.select(0, src.clone()) + ev);
        let vector = filter.slice([0..e, d..2 * d]).unsqueeze_dim::<3>(1) * vv.select(0, src);
        let directional = (direction * cut.unsqueeze_dim::<2>(1)).unsqueeze_dim::<3>(1)
            * unit.unsqueeze_dim::<3>(2);
        let a = Tensor::zeros([n, d], &device).select_assign(
            0,
            dst.clone(),
            scalar,
            burn::tensor::ops::IndexingUpdateOp::Add,
        ) + x;
        let b = Tensor::zeros([n, 3, d], &device).select_assign(
            0,
            dst.clone(),
            vector,
            burn::tensor::ops::IndexingUpdateOp::Add,
        ) + Tensor::zeros([n, 3, d], &device).select_assign(
            0,
            dst,
            directional,
            burn::tensor::ops::IndexingUpdateOp::Add,
        ) + xv;
        (a, b)
    }
    pub fn pool(x: Tensor<2>, ptr: Tensor<1, Int>, mode: u32) -> Tensor<2> {
        let p = ptr
            .into_data()
            .convert::<i32>()
            .try_to_vec::<i32>()
            .unwrap();
        let d = x.dims()[1];
        Tensor::cat(
            p.windows(2)
                .map(|p| {
                    let t = x.clone().slice([p[0] as usize..p[1] as usize, 0..d]);
                    match mode {
                        0 => t.mean_dim(0),
                        1 => t.max_dim(0),
                        _ => t.sum_dim(0),
                    }
                })
                .collect(),
            0,
        )
    }
}
