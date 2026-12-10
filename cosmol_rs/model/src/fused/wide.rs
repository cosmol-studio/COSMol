//! A wide CTA reuses each register-resident weight tile across 128 edge rows.
//! Filter outputs stream through the dead projection half; no E×384 tensor exists.
use super::packed::*;
use super::{alloc, native, read2, read3};
use burn::{
    backend::{
        Backend, Dispatch, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{Int, Shape, Tensor},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::prelude::Tensor as KT;
use cubecl::prelude::*;
use half::f16;
pub fn group() -> usize {
    let g = std::env::var("COSMOL_WIDE_GROUP")
        .ok()
        .map(|s| s.parse().expect("wide group must be 4, 5, 8 or 16"))
        .unwrap_or(4);
    assert!([4, 5, 8, 16].contains(&g));
    g
}
pub fn shared_bytes(g: usize) -> usize {
    let vr = (g * 3).div_ceil(16) * 16;
    let update = vr * 264 + vr * 136 + usize::max(vr * 136, 16 * 264) + 16 * 264;
    usize::max(if g <= 5 { 32 } else { g * 8 } * 400, update) * 2 + g * 7 * 128 * 4
}

#[cube]
fn filter_reduce(
    x: &KT<f16>,
    q: &KT<f16>,
    qv: &KT<f16>,
    u: &KT<f16>,
    cut: &KT<f16>,
    src: &KT<i32>,
    ptr: &KT<i32>,
    w: &KT<f16>,
    hidden: &[f16],
    projection: &mut [f16],
    state: &mut [f32],
    base: usize,
    edgebase: usize,
    #[comptime] component: usize,
    #[comptime] tk: usize,
    #[comptime] rows: usize,
    #[comptime] group: usize,
) {
    let c = UNIT_POS as usize;
    let plen = projection.len();
    native::mm(
        hidden,
        w,
        comptime![FW + component * 128 * 128],
        comptime![FB + component * 128],
        &mut projection[128..plen],
        rows,
        128usize,
        128usize,
        true,
        comptime![component == 2],
        136usize,
        264usize,
        tk,
    );
    for ni in 0..group {
        let n = base + ni;
        if n < x.shape(0) {
            let lo = usize::max(ptr[n] as usize, edgebase);
            let hi = usize::min(ptr[n + 1] as usize, edgebase + rows);
            if component == 0 {
                let mut a = state[ni * 128 + c];
                for e in lo..hi {
                    let r = e - edgebase;
                    let ss = src[e] as usize;
                    let gate =
                        f32::cast_from(projection[r * 264 + 128 + c]) * f32::cast_from(cut[e]);
                    a += gate * (read2(q, ss, 128 + c) + f32::cast_from(projection[r * 264 + c]));
                }
                state[ni * 128 + c] = a;
            } else if component == 1 {
                let mut a = state[(group + ni) * 128 + c];
                let mut b = state[(2 * group + ni) * 128 + c];
                let mut d = state[(3 * group + ni) * 128 + c];
                for e in lo..hi {
                    let r = e - edgebase;
                    let ss = src[e] as usize;
                    let gate =
                        f32::cast_from(projection[r * 264 + 128 + c]) * f32::cast_from(cut[e]);
                    a += gate * read3(qv, ss, 0, 128 + c);
                    b += gate * read3(qv, ss, 1, 128 + c);
                    d += gate * read3(qv, ss, 2, 128 + c);
                }
                state[(group + ni) * 128 + c] = a;
                state[(2 * group + ni) * 128 + c] = b;
                state[(3 * group + ni) * 128 + c] = d;
            } else {
                let mut a = state[(4 * group + ni) * 128 + c];
                let mut b = state[(5 * group + ni) * 128 + c];
                let mut d = state[(6 * group + ni) * 128 + c];
                for e in lo..hi {
                    let r = e - edgebase;
                    let gate =
                        f32::cast_from(projection[r * 264 + 128 + c]) * f32::cast_from(cut[e]);
                    a += gate * read2(u, e, 0);
                    b += gate * read2(u, e, 1);
                    d += gate * read2(u, e, 2);
                }
                state[(4 * group + ni) * 128 + c] = a;
                state[(5 * group + ni) * 128 + c] = b;
                state[(6 * group + ni) * 128 + c] = d;
            }
        }
    }
    sync_cube();
}
#[cube]
fn update(
    x: &KT<f16>,
    w: &KT<f16>,
    a: &mut [f16],
    b: &mut [f16],
    h: &mut [f16],
    comb: &mut [f16],
    out: &mut [f16],
    outv: &mut [f16],
    base: usize,
    #[comptime] tk: usize,
    #[comptime] group: usize,
) {
    let c = UNIT_POS as usize;
    let vr = comptime![(group * 3 + 15) / 16 * 16];
    sync_cube();
    native::mm(
        &b[0..b.len()],
        w,
        MW,
        B1,
        a,
        vr,
        128usize,
        256usize,
        false,
        false,
        136usize,
        264usize,
        tk,
    );
    for ni in 0..group {
        let n = base + ni;
        let mut scalar = 0.0f32;
        let mut norm = 0.0f32;
        if n < x.shape(0) {
            scalar = f32::cast_from(out[n * 128 + c]);
            let vx = f32::cast_from(a[ni * 3 * 264 + c]);
            let vy = f32::cast_from(a[(ni * 3 + 1) * 264 + c]);
            let vz = f32::cast_from(a[(ni * 3 + 2) * 264 + c]);
            norm = f32::sqrt(vx * vx + vy * vy + vz * vz);
        }
        b[ni * 264 + c] = f16::cast_from(scalar);
        b[ni * 264 + 128 + c] = f16::cast_from(norm);
    }
    sync_cube();
    for ni in group..16 {
        b[ni * 264 + c] = f16::cast_from(0.0f32);
        b[ni * 264 + 128 + c] = f16::cast_from(0.0f32);
    }
    sync_cube();
    native::mm(
        &b[0..b.len()],
        w,
        W1,
        B1,
        h,
        16usize,
        256usize,
        256usize,
        true,
        true,
        264usize,
        264usize,
        tk,
    );
    native::mm(
        &h[0..h.len()],
        w,
        W2,
        B2,
        comb,
        16usize,
        256usize,
        256usize,
        true,
        false,
        264usize,
        264usize,
        tk,
    );
    for r in 0..vr {
        let ni = r / 3;
        let ax = r % 3;
        let aa = (ax + 1) % 3;
        let bb = (ax + 2) % 3;
        let va = f32::cast_from(a[(ni * 3 + aa) * 264 + c]);
        let vb = f32::cast_from(a[(ni * 3 + bb) * 264 + c]);
        let wa = f32::cast_from(a[(ni * 3 + aa) * 264 + 128 + c]);
        let wb = f32::cast_from(a[(ni * 3 + bb) * 264 + 128 + c]);
        b[r * 136 + c] = f16::cast_from(va * wb - vb * wa);
    }
    sync_cube();
    native::mm(
        &b[0..b.len()],
        w,
        CW,
        B1,
        h,
        vr,
        128usize,
        128usize,
        false,
        false,
        136usize,
        136usize,
        tk,
    );
    for ni in 0..group {
        let n = base + ni;
        if n < x.shape(0) {
            let alpha = f32::cast_from(comb[ni * 264 + c]);
            out[n * 128 + c] = f16::cast_from(
                f32::cast_from(out[n * 128 + c]) + f32::cast_from(comb[ni * 264 + 128 + c]),
            );
            for ax in 0..3 {
                let id = (n * 3 + ax) * 128 + c;
                outv[id] = f16::cast_from(
                    f32::cast_from(outv[id])
                        + f32::cast_from(a[(ni * 3 + ax) * 264 + 128 + c]) * alpha
                        + f32::cast_from(h[(ni * 3 + ax) * 136 + c]),
                );
            }
        }
    }
}
#[cube(launch_unchecked)]
fn wide_message(
    x: &KT<f16>,
    v: &KT<f16>,
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    u: &KT<f16>,
    cut: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    ptr: &KT<i32>,
    w: &KT<f16>,
    alpha: f32,
    av: f32,
    out: &mut [f16],
    outv: &mut [f16],
    #[comptime] tk: usize,
    #[comptime] group: usize,
) {
    let c = UNIT_POS as usize;
    let rows = comptime![if group <= 5 { 32 } else { group * 8 }];
    let a_end = comptime![rows * 136];
    let state_len = comptime![group * 7 * 128];
    let vr = comptime![(group * 3 + 15) / 16 * 16];
    let va = comptime![vr * 264];
    let vb = comptime![vr * 136];
    let vh = comptime![usize::max(vr * 136, 16 * 264)];
    let work = comptime![usize::max(rows * 400, va + vb + vh + 16 * 264)];

    let base = CUBE_POS_X as usize * group;
    let mut arena = Shared::<[f16]>::new_aligned_slice(work, 32usize);
    let mut arena_b = arena.clone();
    let mut arena_c = arena.clone();
    let mut arena_d = arena.clone();
    let a_read = arena.clone();
    let mut state = Shared::<[f32]>::new_aligned_slice(state_len, 32usize);
    for i in 0..group * 7 {
        state[i * 128 + c] = 0.0f32;
    }
    let begin = ptr[base] as usize;
    let last = usize::min(base + group, x.shape(0));
    let end = ptr[last] as usize;
    for tile in 0..(end - begin + rows - 1) / rows {
        let edgebase = begin + tile * rows;
        for r in 0..rows {
            let e = edgebase + r;
            let mut val = 0.0f32;
            if e < edge.shape(0) {
                val = read2(edge, e, c);
            }
            arena[r * 136 + c] = f16::cast_from(val);
        }
        sync_cube();
        native::mm(
            &a_read[0..a_end],
            w,
            PW,
            PB,
            &mut arena_b[a_end..work],
            rows,
            128usize,
            128usize,
            true,
            false,
            136usize,
            264usize,
            tk,
        );
        native::mm(
            &a_read[0..a_end],
            w,
            comptime![PW + 128 * 128],
            comptime![PB + 128],
            &mut arena_b[a_end + 128..work],
            rows,
            128usize,
            128usize,
            true,
            false,
            136usize,
            264usize,
            tk,
        );
        for r in 0..rows {
            let e = edgebase + r;
            let mut val = 0.0f32;
            if e < edge.shape(0) {
                let ss = src[e] as usize;
                let dd = dst[e] as usize;
                if c < 64 {
                    val = read2(q, dd, c) * read2(q, ss, 64 + c);
                } else {
                    for ax in 0..3 {
                        val += read3(qv, dd, ax, c - 64) * (read3(qv, ss, ax, c) + read2(u, e, ax));
                    }
                }
                val *= f32::cast_from(arena_b[a_end + r * 264 + 128 + c]);
            }
            arena[r * 136 + c] = f16::cast_from(val);
        }
        sync_cube();
        // The explicit MMA epilogue is safe in-place: every input row has been
        // consumed by all warps before any output fragment is written.
        native::mm(
            &a_read[0..a_end],
            w,
            EW,
            EB,
            &mut arena[0..a_end],
            rows,
            128usize,
            128usize,
            true,
            true,
            136usize,
            136usize,
            tk,
        );
        filter_reduce(
            x,
            q,
            qv,
            u,
            cut,
            src,
            ptr,
            w,
            &a_read[0..a_end],
            &mut arena_b[a_end..work],
            &mut state,
            base,
            edgebase,
            0usize,
            tk,
            rows,
            group,
        );
        filter_reduce(
            x,
            q,
            qv,
            u,
            cut,
            src,
            ptr,
            w,
            &a_read[0..a_end],
            &mut arena_b[a_end..work],
            &mut state,
            base,
            edgebase,
            1usize,
            tk,
            rows,
            group,
        );
        filter_reduce(
            x,
            q,
            qv,
            u,
            cut,
            src,
            ptr,
            w,
            &a_read[0..a_end],
            &mut arena_b[a_end..work],
            &mut state,
            base,
            edgebase,
            2usize,
            tk,
            rows,
            group,
        );
    }
    for ni in 0..group {
        let n = base + ni;
        if n < x.shape(0) {
            let sx = state[ni * 128 + c] + read2(x, n, c);
            let ax = state[(group + ni) * 128 + c]
                + state[(4 * group + ni) * 128 + c]
                + read3(v, n, 0, c);
            let ay = state[(2 * group + ni) * 128 + c]
                + state[(5 * group + ni) * 128 + c]
                + read3(v, n, 1, c);
            let az = state[(3 * group + ni) * 128 + c]
                + state[(6 * group + ni) * 128 + c]
                + read3(v, n, 2, c);
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(av * len) / (len + 1e-12) * f32::cast_from(w[DVW + c]);
            out[n * 128 + c] = f16::cast_from(
                f32::tanh(alpha * sx) * f32::cast_from(w[DW + c]) + f32::cast_from(w[DB + c]),
            );
            outv[n * 3 * 128 + c] = f16::cast_from(ax * scale);
            outv[(n * 3 + 1) * 128 + c] = f16::cast_from(ay * scale);
            outv[(n * 3 + 2) * 128 + c] = f16::cast_from(az * scale);
            arena_b[va + ni * 3 * 136 + c] = f16::cast_from(ax * scale);
            arena_b[va + (ni * 3 + 1) * 136 + c] = f16::cast_from(ay * scale);
            arena_b[va + (ni * 3 + 2) * 136 + c] = f16::cast_from(az * scale);
        } else {
            arena_b[va + ni * 3 * 136 + c] = f16::cast_from(0.0f32);
            arena_b[va + (ni * 3 + 1) * 136 + c] = f16::cast_from(0.0f32);
            arena_b[va + (ni * 3 + 2) * 136 + c] = f16::cast_from(0.0f32);
        }
    }
    for r in group * 3..vr {
        arena_b[va + r * 136 + c] = f16::cast_from(0.0f32);
    }
    update(
        x,
        w,
        &mut arena[0..va],
        &mut arena_b[va..va + vb],
        &mut arena_c[va + vb..va + vb + vh],
        &mut arena_d[va + vb + vh..va + vb + vh + 16 * 264],
        out,
        outv,
        base,
        tk,
        group,
    );
}
#[backend_extension(Cube, Fusion)]
trait Wide: Backend {
    #[fusion(meta=|x,v,_q,_qv,_e,_u,_c,_s,_d,_p,_w,_alpha,_av|(x.clone(),v.clone()))]
    fn message(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        e: FloatTensor<Self>,
        u: FloatTensor<Self>,
        c: FloatTensor<Self>,
        s: IntTensor<Self>,
        d: IntTensor<Self>,
        p: IntTensor<Self>,
        w: FloatTensor<Self>,
        alpha: f32,
        av: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
impl Wide for CubeBackend {
    fn message(
        x: CubeTensor,
        v: CubeTensor,
        q: CubeTensor,
        qv: CubeTensor,
        e: CubeTensor,
        u: CubeTensor,
        c: CubeTensor,
        s: CubeTensor,
        d: CubeTensor,
        p: CubeTensor,
        w: CubeTensor,
        alpha: f32,
        av: f32,
    ) -> (CubeTensor, CubeTensor) {
        let tk = native::tile_k(&x.client);
        let group = group();
        if tk == 0 || x.client.properties().hardware.max_shared_memory_size < shared_bytes(group) {
            return <CubeBackend as super::packed::Packed>::message(
                x, v, q, qv, e, u, c, s, d, p, w, alpha, av,
            );
        }
        let n = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([n, 128]));
        let b = alloc(&x, Shape::new([n, 3, 128]));
        unsafe {
            wide_message::launch_unchecked(
                &x.client,
                CubeCount::Static(n.div_ceil(group) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                e.into_tensor_arg(),
                u.into_tensor_arg(),
                c.into_tensor_arg(),
                s.into_tensor_arg(),
                d.into_tensor_arg(),
                p.into_tensor_arg(),
                w.into_tensor_arg(),
                alpha,
                av,
                BufferArg::from_raw_parts(a.handle.clone(), n * 128),
                BufferArg::from_raw_parts(b.handle.clone(), n * 3 * 128),
                tk,
                group,
            );
        }
        (a, b)
    }
}
pub fn message(
    x: Tensor<2>,
    v: Tensor<3>,
    q: Tensor<2>,
    qv: Tensor<3>,
    e: Tensor<2>,
    u: Tensor<2>,
    c: Tensor<1>,
    s: Tensor<1, Int>,
    d: Tensor<1, Int>,
    p: Tensor<1, Int>,
    w: Tensor<1>,
    alpha: f32,
    av: f32,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Wide>::message(
        x.into_dispatch(),
        v.into_dispatch(),
        q.into_dispatch(),
        qv.into_dispatch(),
        e.into_dispatch(),
        u.into_dispatch(),
        c.into_dispatch(),
        s.into_dispatch(),
        d.into_dispatch(),
        p.into_dispatch(),
        w.into_dispatch(),
        alpha,
        av,
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}
