//! Validation-only continuous-edge GEMM + local CSR + two boundary slots.
use super::packed::*;
use super::{alloc, native, read2, read3};
use burn::{
    backend::{
        Backend, Dispatch, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Int, Shape, Tensor},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::prelude::Tensor as KT;
use cubecl::prelude::*;
use half::f16;
thread_local! { static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub(crate) struct DockScope(bool);
pub(crate) fn docking_scope() -> DockScope {
    DockScope(ACTIVE.with(|v| v.replace(true)))
}
impl Drop for DockScope {
    fn drop(&mut self) {
        ACTIVE.with(|v| v.set(self.0));
    }
}
pub fn enabled() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| std::env::var("COSMOL_EDGE_LOCAL").as_deref() == Ok("1"))
        && ACTIVE.with(|v| v.get())
}
#[cube(launch_unchecked)]
fn interaction_tile(
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    unit: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    w: &KT<f16>,
    x: &KT<f16>,
    xv: &KT<f16>,
    cut: &KT<f16>,
    ptr: &KT<i32>,
    dw: &KT<f16>,
    db: &KT<f16>,
    dvw: &KT<f16>,
    out: &mut [f16],
    outv: &mut [f16],
    partial: &mut [f32],
    alpha: f32,
    alphav: f32,
    #[comptime] rows: usize,
    #[comptime] tk: usize,
    #[comptime] variant: usize,
) {
    let c = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * rows;
    let ae = comptime![rows * 136];
    let stream_n = comptime![variant > 0];
    let compact = comptime![variant == 2];
    let stride = comptime![if compact { 136usize } else { 264usize }];
    let total = comptime![rows * (136 + stride)];
    let mut arena = Shared::<[f16]>::new_aligned_slice(total + rows * 128, 32usize);
    let mut b = arena.clone();
    let ar = arena.clone();
    for r in 0..rows {
        let mut val = 0.0f32;
        if base + r < edge.shape(0) {
            val = read2(edge, base + r, c);
        }
        arena[r * 136 + c] = f16::cast_from(val);
    }
    sync_cube();
    if compact {
        // Keep only one 128-column projection half in shared memory. Save the
        // edge residual first, then reuse its scratch for the attention gates.
        #[unroll]
        for half in 0..2 {
            native::mm_stream_columns(
                &ar[0..ae],
                w,
                comptime![PW + half * 16384],
                comptime![PB + half * 128],
                &mut b[ae..total],
                rows,
                128usize,
                128usize,
                false,
                136usize,
                stride,
                tk,
            );
            if comptime![half == 0] {
                for r in 0..rows {
                    if base + r < edge.shape(0) {
                        arena[total + r * 128 + c] = b[ae + r * stride + c];
                    }
                }
                sync_cube();
            }
        }
    } else {
        crate::fused::tiled::mm_edge(
            &ar[0..ae],
            w,
            PW,
            PB,
            &mut b[ae..total],
            rows,
            128usize,
            256usize,
            true,
            false,
            136usize,
            264usize,
            tk,
            stream_n,
        );
    }
    for r in 0..rows {
        let e = base + r;
        let mut att = 0.0f32;
        if e < edge.shape(0) {
            let s = src[e] as usize;
            let d = dst[e] as usize;
            if !compact {
                arena[total + r * 128 + c] = b[ae + r * stride + c];
            }
            if c < 64 {
                att = read2(q, d, c) * read2(q, s, 64 + c);
            } else {
                for ax in 0..3 {
                    att += read3(qv, d, ax, c - 64) * (read3(qv, s, ax, c) + read2(unit, e, ax));
                }
            }
            att *= f32::cast_from(
                b[ae + r * stride + comptime![if compact { 0usize } else { 128usize }] + c],
            );
        }
        arena[r * 136 + c] = f16::cast_from(att);
    }
    sync_cube();
    if stream_n {
        crate::fused::tiled::mm_edge(
            &ar[0..ae],
            w,
            EW,
            EB,
            &mut b[ae..total],
            rows,
            128usize,
            128usize,
            true,
            true,
            136usize,
            stride,
            tk,
            true,
        );
        // Streamed columns cannot overwrite the encoder input before all
        // column groups read it. Reuse the projection scratch, then copy back.
        for r in 0..rows {
            arena[r * 136 + c] = b[ae + r * stride + c];
        }
        sync_cube();
    } else {
        native::mm(
            &ar[0..ae],
            w,
            EW,
            EB,
            &mut arena[0..ae],
            rows,
            128usize,
            128usize,
            true,
            true,
            136usize,
            136usize,
            tk,
        );
    }
    #[unroll]
    for comp in 0..3 {
        crate::fused::tiled::mm_edge(
            &ar[0..ae],
            w,
            comptime![FW + comp * 16384],
            comptime![FB + comp * 128],
            &mut b[ae..total],
            rows,
            128usize,
            128usize,
            true,
            false,
            136usize,
            stride,
            tk,
            stream_n,
        );
        if comptime![comp == 1] {
            for r in 0..rows {
                arena[total + r * 128 + c] = b[ae + r * stride + c];
            }
        } else {
            let mut r = 0usize;
            while r < rows && base + r < edge.shape(0) {
                let e = base + r;
                {
                    let node = dst[e] as usize;
                    let begin = ptr[node] as usize;
                    let end = ptr[node + 1] as usize;
                    let stop = usize::min(end, base + rows) - base;
                    let interior = begin >= base && end <= base + rows;
                    let slot = CUBE_POS_X as usize * 2 + usize::cast_from(r != 0);
                    if comptime![comp == 0] {
                        let mut sum = 0.0f32;
                        for j in r..stop {
                            let src_node = src[base + j] as usize;
                            let f = f32::cast_from(b[ae + j * stride + c])
                                * f32::cast_from(cut[base + j]);
                            sum += f
                                * (read2(q, src_node, 128 + c)
                                    + f32::cast_from(ar[total + j * 128 + c]));
                        }
                        if interior {
                            let sx = sum + read2(x, node, c);
                            out[node * 128 + c] = f16::cast_from(
                                f32::tanh(alpha * sx) * f32::cast_from(dw[c])
                                    + f32::cast_from(db[c]),
                            );
                        } else {
                            partial[slot * 896 + c] = sum;
                        }
                    } else {
                        let mut vx = 0.0f32;
                        let mut vy = 0.0f32;
                        let mut vz = 0.0f32;
                        let mut dx = 0.0f32;
                        let mut dy = 0.0f32;
                        let mut dz = 0.0f32;
                        for j in r..stop {
                            let src_node = src[base + j] as usize;
                            let cutoff = f32::cast_from(cut[base + j]);
                            let fv = f32::cast_from(ar[total + j * 128 + c]) * cutoff;
                            let dr = f32::cast_from(b[ae + j * stride + c]);
                            let gate =
                                f32::cast_from(f16::cast_from(dr / (1.0 + f32::exp(-dr)))) * cutoff;
                            vx += fv * read3(qv, src_node, 0, 128 + c);
                            vy += fv * read3(qv, src_node, 1, 128 + c);
                            vz += fv * read3(qv, src_node, 2, 128 + c);
                            dx += gate * read2(unit, base + j, 0);
                            dy += gate * read2(unit, base + j, 1);
                            dz += gate * read2(unit, base + j, 2);
                        }
                        if interior {
                            let ax = vx + dx + read3(xv, node, 0, c);
                            let ay = vy + dy + read3(xv, node, 1, c);
                            let az = vz + dz + read3(xv, node, 2, c);
                            let len = f32::sqrt(ax * ax + ay * ay + az * az);
                            let scale =
                                f32::tanh(alphav * len) / (len + 1e-12) * f32::cast_from(dvw[c]);
                            outv[node * 384 + c] = f16::cast_from(ax * scale);
                            outv[node * 384 + 128 + c] = f16::cast_from(ay * scale);
                            outv[node * 384 + 256 + c] = f16::cast_from(az * scale);
                        } else {
                            partial[slot * 896 + 128 + c] = vx;
                            partial[slot * 896 + 256 + c] = vy;
                            partial[slot * 896 + 384 + c] = vz;
                            partial[slot * 896 + 512 + c] = dx;
                            partial[slot * 896 + 640 + c] = dy;
                            partial[slot * 896 + 768 + c] = dz;
                        }
                    }
                    r = stop;
                }
            }
        }
        sync_cube();
    }
}
#[cube(launch_unchecked)]
fn merge_boundary(
    x: &KT<f16>,
    xv: &KT<f16>,
    ptr: &KT<i32>,
    partial: &KT<f32>,
    dw: &KT<f16>,
    db: &KT<f16>,
    dvw: &KT<f16>,
    out: &mut [f16],
    outv: &mut [f16],
    alpha: f32,
    alphav: f32,
    #[comptime] rows: usize,
) {
    let id = ABSOLUTE_POS as usize;
    let node = id / 128;
    let c = id % 128;
    if node < x.shape(0) {
        let begin = ptr[node] as usize;
        let end = ptr[node + 1] as usize;
        let mut interior = false;
        if end > begin {
            interior = begin / rows == (end - 1) / rows;
        }
        if !interior {
            let mut sum = 0.0f32;
            let mut vx = 0.0f32;
            let mut vy = 0.0f32;
            let mut vz = 0.0f32;
            let mut dx = 0.0f32;
            let mut dy = 0.0f32;
            let mut dz = 0.0f32;
            if end > begin {
                let first = begin / rows;
                let last = (end - 1) / rows;
                for tile in first..last + 1 {
                    let side = usize::cast_from(tile == first && begin % rows != 0);
                    let a = (tile * 2 + side) * 896 + c;
                    sum += partial[a];
                    vx += partial[a + 128];
                    vy += partial[a + 256];
                    vz += partial[a + 384];
                    dx += partial[a + 512];
                    dy += partial[a + 640];
                    dz += partial[a + 768];
                }
            }
            let sx = sum + read2(x, node, c);
            out[node * 128 + c] = f16::cast_from(
                f32::tanh(alpha * sx) * f32::cast_from(dw[c]) + f32::cast_from(db[c]),
            );
            let ax = vx + dx + read3(xv, node, 0, c);
            let ay = vy + dy + read3(xv, node, 1, c);
            let az = vz + dz + read3(xv, node, 2, c);
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(alphav * len) / (len + 1e-12) * f32::cast_from(dvw[c]);
            outv[node * 384 + c] = f16::cast_from(ax * scale);
            outv[node * 384 + 128 + c] = f16::cast_from(ay * scale);
            outv[node * 384 + 256 + c] = f16::cast_from(az * scale);
        }
    }
}

#[backend_extension(Cube, Fusion)]
trait Local: Backend {
    #[fusion(meta=|x,xv,_q,_qv,_edge,_unit,_cut,_src,_dst,_ptr,_w,_dw,_db,_dvw,_alpha,_alphav|(x.clone(),xv.clone()))]
    fn forward(
        x: FloatTensor<Self>,
        xv: FloatTensor<Self>,
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        edge: FloatTensor<Self>,
        unit: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        src: IntTensor<Self>,
        dst: IntTensor<Self>,
        ptr: IntTensor<Self>,
        w: FloatTensor<Self>,
        dw: FloatTensor<Self>,
        db: FloatTensor<Self>,
        dvw: FloatTensor<Self>,
        alpha: f32,
        alphav: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
impl Local for CubeBackend {
    fn forward(
        x: CubeTensor,
        xv: CubeTensor,
        q: CubeTensor,
        qv: CubeTensor,
        edge: CubeTensor,
        unit: CubeTensor,
        cut: CubeTensor,
        src: CubeTensor,
        dst: CubeTensor,
        ptr: CubeTensor,
        w: CubeTensor,
        dw: CubeTensor,
        db: CubeTensor,
        dvw: CubeTensor,
        alpha: f32,
        alphav: f32,
    ) -> (CubeTensor, CubeTensor) {
        let client = x.client.clone();
        let n = x.meta.shape()[0];
        let e = edge.meta.shape()[0];
        let rows = std::env::var("COSMOL_LOCAL_ROWS")
            .ok()
            .map(|v| v.parse().expect("local rows must be 16/32/64"))
            .map(|r| {
                super::tiled::rows_for_limit(
                    x.client.properties().hardware.max_shared_memory_size,
                    Some(r),
                )
            })
            .unwrap_or_else(|| super::tiled::configured_rows(&x.client));
        let tk = native::tile_k(&x.client);
        let a = alloc(&x, Shape::new([n, 128]));
        let b = alloc(&x, Shape::new([n, 3, 128]));
        let slots = e.div_ceil(rows) * 2;
        let partial = CubeTensor::new_contiguous(
            x.client.clone(),
            x.device.clone(),
            Shape::new([slots, 896]),
            x.client.empty(slots * 896 * 4),
            DType::F32,
        );
        unsafe {
            interaction_tile::launch_unchecked(
                &client,
                CubeCount::Static(e.div_ceil(rows) as u32, 1, 1),
                CubeDim::new_1d(128),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                edge.into_tensor_arg(),
                unit.into_tensor_arg(),
                src.into_tensor_arg(),
                dst.into_tensor_arg(),
                w.into_tensor_arg(),
                x.clone().into_tensor_arg(),
                xv.clone().into_tensor_arg(),
                cut.into_tensor_arg(),
                ptr.clone().into_tensor_arg(),
                dw.clone().into_tensor_arg(),
                db.clone().into_tensor_arg(),
                dvw.clone().into_tensor_arg(),
                BufferArg::from_raw_parts(a.handle.clone(), n * 128),
                BufferArg::from_raw_parts(b.handle.clone(), n * 384),
                BufferArg::from_raw_parts(partial.handle.clone(), slots * 896),
                alpha,
                alphav,
                rows,
                tk,
                2usize,
            );
            merge_boundary::launch_unchecked(
                &client,
                CubeCount::Static(n as u32, 1, 1),
                CubeDim::new_1d(128),
                x.into_tensor_arg(),
                xv.into_tensor_arg(),
                ptr.into_tensor_arg(),
                partial.into_tensor_arg(),
                dw.into_tensor_arg(),
                db.into_tensor_arg(),
                dvw.into_tensor_arg(),
                BufferArg::from_raw_parts(a.handle.clone(), n * 128),
                BufferArg::from_raw_parts(b.handle.clone(), n * 384),
                alpha,
                alphav,
                rows,
            );
        }
        (a, b)
    }
}

pub fn forward(
    x: Tensor<2>,
    xv: Tensor<3>,
    q: Tensor<2>,
    qv: Tensor<3>,
    edge: Tensor<2>,
    unit: Tensor<2>,
    cut: Tensor<1>,
    src: Tensor<1, Int>,
    dst: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    w: Tensor<1>,
    dw: Tensor<1>,
    db: Tensor<1>,
    dvw: Tensor<1>,
    alpha: f32,
    alphav: f32,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Local>::forward(
        x.into_dispatch(),
        xv.into_dispatch(),
        q.into_dispatch(),
        qv.into_dispatch(),
        edge.into_dispatch(),
        unit.into_dispatch(),
        cut.into_dispatch(),
        src.into_dispatch(),
        dst.into_dispatch(),
        ptr.into_dispatch(),
        w.into_dispatch(),
        dw.into_dispatch(),
        db.into_dispatch(),
        dvw.into_dispatch(),
        alpha,
        alphav,
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}
