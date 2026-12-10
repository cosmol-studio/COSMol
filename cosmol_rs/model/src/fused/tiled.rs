//! Dense edge tiles are independent of CSR destination degree. Keep node updates
//! separately tiled, avoiding duplicated padded GEMMs in one CTA per few nodes.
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

#[cfg(feature = "validation")]
static BENCH_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "validation")]
static BENCH_VARIANT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);
/// Diagnostic-only; set between completed requests, without concurrent inference.
#[cfg(feature = "validation")]
pub fn set_benchmark_variant(variant: usize) {
    assert!(variant <= 2);
    BENCH_VARIANT.store(variant, std::sync::atomic::Ordering::Relaxed);
}
/// 0: original, 1: streamed MMA columns, 2: streamed columns + compact scratch.
/// The override is useful for paired regression tests; variant 2 is the default.
pub fn configured_variant() -> usize {
    #[cfg(feature = "validation")]
    {
        let value = BENCH_VARIANT.load(std::sync::atomic::Ordering::Relaxed);
        if value != usize::MAX {
            return value;
        }
    }
    let value = std::env::var("COSMOL_EDGE_VARIANT")
        .ok()
        .map(|s| s.parse::<usize>().expect("edge variant must be 0, 1 or 2"))
        .unwrap_or(2);
    assert!(value <= 2);
    value
}
/// Diagnostic-only. Change only between completed requests, without concurrent inference.
#[cfg(feature = "validation")]
pub fn set_benchmark_rows(rows: usize) {
    assert!([16, 32, 64].contains(&rows));
    BENCH_ROWS.store(rows, std::sync::atomic::Ordering::Relaxed);
}
pub fn configured_rows(client: &Client) -> usize {
    #[cfg(feature = "validation")]
    {
        let rows = BENCH_ROWS.load(std::sync::atomic::Ordering::Relaxed);
        if rows != 0 {
            return rows_for_limit(
                client.properties().hardware.max_shared_memory_size,
                Some(rows),
            );
        }
    }
    let requested = std::env::var("COSMOL_TILED_ROWS")
        .ok()
        .map(|s| s.parse::<usize>().expect("tiled rows must be 16, 32 or 64"));
    rows_for_limit(
        client.properties().hardware.max_shared_memory_size,
        requested,
    )
}

pub fn rows_for_limit(limit: usize, requested: Option<usize>) -> usize {
    let rows = requested.unwrap_or(if limit >= 96 * 1024 { 64 } else { 32 });
    assert!([16, 32, 64].contains(&rows));
    for r in [rows, 32, 16] {
        if r <= rows && r * 800 <= limit {
            return r;
        }
    }
    panic!("insufficient shared memory for edge tiles");
}
#[cube(launch_unchecked)]
fn edge_tile(
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    unit: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    w: &KT<f16>,
    out: &mut [f16],
    fd: &mut [f16],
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
    let mut arena = Shared::<[f16]>::new_aligned_slice(total, 32usize);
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
                        out[(base + r) * 128 + c] = b[ae + r * stride + c];
                    }
                }
                sync_cube();
            }
        }
    } else {
        mm_edge(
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
                out[e * 128 + c] = b[ae + r * stride + c];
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
        mm_edge(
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
        mm_edge(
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
        for r in 0..rows {
            let e = base + r;
            if e < edge.shape(0) {
                fd[e * 384 + comp * 128 + c] = b[ae + r * stride + c];
            }
        }
        sync_cube();
    }
}
#[cube]
pub(super) fn mm_edge(
    a: &[f16],
    w: &KT<f16>,
    #[comptime] wo: usize,
    #[comptime] bo: usize,
    out: &mut [f16],
    #[comptime] rows: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] biased: bool,
    #[comptime] activate: bool,
    #[comptime] lda: usize,
    #[comptime] ldo: usize,
    #[comptime] tk: usize,
    #[comptime] stream: bool,
) {
    if stream {
        native::mm_stream_columns(a, w, wo, bo, out, rows, k, n, activate, lda, ldo, tk);
    } else {
        native::mm(
            a, w, wo, bo, out, rows, k, n, biased, activate, lda, ldo, tk,
        );
    }
}
#[backend_extension(Cube, Fusion)]
trait Tiled: Backend {
    #[fusion(meta=|_q,_v,e,_u,_s,_d,_w| { let mut a=e.clone(); let mut b=e.clone(); a.shape[1]=128; b.shape[1]=384; (a,b) })]
    fn edge(
        q: FloatTensor<Self>,
        v: FloatTensor<Self>,
        e: FloatTensor<Self>,
        u: FloatTensor<Self>,
        s: IntTensor<Self>,
        d: IntTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
impl Tiled for CubeBackend {
    fn edge(
        q: CubeTensor,
        v: CubeTensor,
        e: CubeTensor,
        u: CubeTensor,
        s: CubeTensor,
        d: CubeTensor,
        w: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let tk = native::tile_k(&e.client);
        assert!(tk > 0);
        let rows = configured_rows(&e.client);
        let n = e.meta.shape()[0];
        let a = alloc(&e, Shape::new([n, 128]));
        let b = alloc(&e, Shape::new([n, 384]));
        unsafe {
            edge_tile::launch_unchecked(
                &e.client,
                CubeCount::Static(n.div_ceil(rows) as u32, 1, 1),
                CubeDim::new_1d(128),
                q.into_tensor_arg(),
                v.into_tensor_arg(),
                e.clone().into_tensor_arg(),
                u.into_tensor_arg(),
                s.into_tensor_arg(),
                d.into_tensor_arg(),
                w.into_tensor_arg(),
                BufferArg::from_raw_parts(a.handle.clone(), n * 128),
                BufferArg::from_raw_parts(b.handle.clone(), n * 384),
                rows,
                tk,
                configured_variant(),
            );
        }
        (a, b)
    }
}
pub fn edge(
    q: Tensor<2>,
    v: Tensor<3>,
    e: Tensor<2>,
    u: Tensor<2>,
    s: Tensor<1, Int>,
    d: Tensor<1, Int>,
    w: Tensor<1>,
) -> (Tensor<2>, Tensor<2>) {
    let (a, b) = <Dispatch as Tiled>::edge(
        q.into_dispatch(),
        v.into_dispatch(),
        e.into_dispatch(),
        u.into_dispatch(),
        s.into_dispatch(),
        d.into_dispatch(),
        w.into_dispatch(),
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}
