//! Tensor-Core blocks. Intermediate attention/MLP/update values stay in CTA shared memory.
//! One CTA owns all columns of its rows; no cross-CTA ordering or atomics are required.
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
#[cfg(feature = "validation")]
pub mod local;
pub mod native;
pub mod packed;
pub mod tiled;
pub mod wide;

/// Choose a smaller shared-memory tile on Turing-class devices. No device name checks.
pub fn rows_for_shared_limit(limit: usize, requested: Option<usize>) -> usize {
    let rows = requested.unwrap_or(if limit >= 96 * 1024 { 32 } else { 16 });
    assert!([16, 32].contains(&rows));
    if rows * 1328 + 4096 <= limit {
        rows
    } else {
        assert!(
            16 * 1328 + 4096 <= limit,
            "device shared memory too small; use --fusion unfused"
        );
        16
    }
}
pub fn edge_tile_rows(client: &cubecl::client::Client) -> usize {
    static REQUESTED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let requested = *REQUESTED.get_or_init(|| {
        std::env::var("COSMOL_EDGE_TILE_ROWS")
            .ok()
            .map(|v| v.parse().expect("edge tile rows must be 16 or 32"))
    });
    rows_for_shared_limit(
        client.properties().hardware.max_shared_memory_size,
        requested,
    )
}
pub fn pipeline_allowed(requested: bool, cpp: bool, copy_async: bool, shared_limit: usize) -> bool {
    requested && cpp && copy_async && shared_limit >= 56 * 1024
}

/// The production model has exactly two execution paths.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Fused,
    Unfused,
}
impl Mode {
    pub fn parse(value: &str) -> anyhow::Result<Self> {
        match value {
            "fused" | "fast" | "max" => Ok(Self::Fused),
            "unfused" | "baseline" => Ok(Self::Unfused),
            _ => anyhow::bail!("fusion must be fused or unfused"),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fused => "fused",
            Self::Unfused => "unfused",
        }
    }
}
static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
pub fn configure(mode: Mode) -> anyhow::Result<()> {
    MODE.set(mode)
        .map_err(|_| anyhow::anyhow!("fusion mode is already initialized"))
}
pub fn mode() -> Mode {
    *MODE.get_or_init(|| {
        std::env::var("COSMOL_FUSION")
            .map(|v| Mode::parse(&v).expect("COSMOL_FUSION must be fused or unfused"))
            .unwrap_or(Mode::Fused)
    })
}
pub fn enabled() -> bool {
    mode() == Mode::Fused
}
#[cube]
fn read2(x: &KT<f16>, i: usize, j: usize) -> f32 {
    f32::cast_from(x[i * x.stride(0) + j * x.stride(1)])
}
#[cube]
fn read3(x: &KT<f16>, i: usize, j: usize, k: usize) -> f32 {
    f32::cast_from(x[i * x.stride(0) + j * x.stride(1) + k * x.stride(2)])
}

// Four warps cover a 64-column strip. WMMA reads weights directly using their
// actual row/column-major layout; intermediate activations stay in shared memory.
#[cube]
fn mm(
    a: &[f16],
    w: &KT<f16>,
    bias: &KT<f16>,
    out: &mut [f16],
    scratch: &mut [f32],
    #[comptime] rows: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] biased: bool,
    #[comptime] activate: bool,
) {
    let tid = UNIT_POS as usize;
    let warp = tid / 32;
    for cb in 0..n / 128 {
        let acc00 = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0,
        );
        let acc01 = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0,
        );
        let acc10 = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0,
        );
        let acc11 = cmma::Matrix::<f32>::from_value(
            cmma::MatrixIdent::Accumulator,
            16usize,
            16usize,
            16usize,
            cmma::MatrixLayout::Undefined,
            0.0,
        );
        for kb in 0..k / 16 {
            let ao = kb * 16;
            let ma0 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::A,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::RowMajor,
                &a[ao..a.len()],
                (k + 8) as u32,
            );
            let col = cb * 128 + warp * 32;
            let bo0 = kb * 16 * w.stride(0) + col * w.stride(1);
            let bo1 = bo0 + 16 * w.stride(1);
            if w.stride(0) == 1 {
                let mb0 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                    &w[bo0..w.len()],
                    w.stride(1) as u32,
                );
                let mb1 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::ColMajor,
                    &w[bo1..w.len()],
                    w.stride(1) as u32,
                );
                cmma::execute(&ma0, &mb0, &acc00, &acc00);
                cmma::execute(&ma0, &mb1, &acc01, &acc01);
                if rows == 32 {
                    let ao1 = 16 * (k + 8) + kb * 16;
                    let ma1 = cmma::Matrix::<f16>::from_slice(
                        cmma::MatrixIdent::A,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                        &a[ao1..a.len()],
                        (k + 8) as u32,
                    );
                    cmma::execute(&ma1, &mb0, &acc10, &acc10);
                    cmma::execute(&ma1, &mb1, &acc11, &acc11);
                }
            } else {
                let mb0 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                    &w[bo0..w.len()],
                    w.stride(0) as u32,
                );
                let mb1 = cmma::Matrix::<f16>::from_slice(
                    cmma::MatrixIdent::B,
                    16usize,
                    16usize,
                    16usize,
                    cmma::MatrixLayout::RowMajor,
                    &w[bo1..w.len()],
                    w.stride(0) as u32,
                );
                cmma::execute(&ma0, &mb0, &acc00, &acc00);
                cmma::execute(&ma0, &mb1, &acc01, &acc01);
                if rows == 32 {
                    let ao1 = 16 * (k + 8) + kb * 16;
                    let ma1 = cmma::Matrix::<f16>::from_slice(
                        cmma::MatrixIdent::A,
                        16usize,
                        16usize,
                        16usize,
                        cmma::MatrixLayout::RowMajor,
                        &a[ao1..a.len()],
                        (k + 8) as u32,
                    );
                    cmma::execute(&ma1, &mb0, &acc10, &acc10);
                    cmma::execute(&ma1, &mb1, &acc11, &acc11);
                }
            }
        }
        for rr in 0..rows / 16 {
            for cc in 0..2 {
                let off = warp * 256;
                let scratch_len = scratch.len();
                if rr == 0 {
                    if cc == 0 {
                        cmma::store(
                            &mut scratch[off..scratch_len],
                            &acc00,
                            16u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                    } else {
                        cmma::store(
                            &mut scratch[off..scratch_len],
                            &acc01,
                            16u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                    }
                } else {
                    if cc == 0 {
                        cmma::store(
                            &mut scratch[off..scratch_len],
                            &acc10,
                            16u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                    } else {
                        cmma::store(
                            &mut scratch[off..scratch_len],
                            &acc11,
                            16u32,
                            cmma::MatrixLayout::RowMajor,
                        );
                    }
                }
                sync_cube();
                for t in 0..8 {
                    let p = tid + t * 128;
                    let r = rr * 16 + (p % 256) / 16;
                    let c = cb * 128 + (p / 256) * 32 + cc * 16 + p % 16;
                    let mut val = f32::cast_from(f16::cast_from(scratch[p]));
                    if biased {
                        val = f32::cast_from(f16::cast_from(val + f32::cast_from(bias[c])));
                    }
                    if activate {
                        val = val / (1.0 + f32::exp(-val));
                    }
                    out[r * (n + 8) + c] = f16::cast_from(val);
                }
                sync_cube();
            }
        }
    }
}

#[cube(launch_unchecked)]
fn qkv_block(
    x: &KT<f16>,
    xv: &KT<f16>,
    w: &KT<f16>,
    bias: &KT<f16>,
    wv: &KT<f16>,
    out: &mut [f16],
    outv: &mut [f16],
) {
    let tid = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 16;
    let mut a = Shared::<[f16]>::new_aligned_slice(2176usize, 32usize);
    let mut h = Shared::<[f16]>::new_aligned_slice(4224usize, 32usize);
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    for kind in 0..4 {
        for t in 0..16 {
            let id = tid + t * 128;
            let r = id / 128;
            let c = id % 128;
            let mut v = 0.0;
            if base + r < x.shape(0) {
                if kind == 0 {
                    v = read2(x, base + r, c);
                } else {
                    v = read3(xv, base + r, kind - 1, c);
                }
            }
            a[r * 136 + c] = f16::cast_from(v);
        }
        sync_cube();
        if kind == 0 {
            mm(
                &a,
                w,
                bias,
                &mut h,
                &mut scratch,
                16usize,
                128usize,
                256usize,
                true,
                false,
            );
        } else {
            mm(
                &a,
                wv,
                bias,
                &mut h,
                &mut scratch,
                16usize,
                128usize,
                256usize,
                false,
                false,
            );
        }
        for t in 0..32 {
            let id = tid + t * 128;
            let r = id / 256;
            let c = id % 256;
            if base + r < x.shape(0) {
                if kind == 0 {
                    out[(base + r) * 256 + c] = h[r * 264 + c];
                } else {
                    outv[((base + r) * 3 + kind - 1) * 256 + c] = h[r * 264 + c];
                }
            }
        }
        sync_cube();
    }
}
#[cube]
fn edge_shared(
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    unit: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    pw: &KT<f16>,
    pb: &KT<f16>,
    ew: &KT<f16>,
    eb: &KT<f16>,
    fw: &KT<f16>,
    fb: &KT<f16>,
    a: &mut [f16],
    p: &mut [f16],
    h: &mut [f16],
    scratch: &mut [f32],
    base: usize,
    projected: &mut [f16],
    filters: &mut [f16],
    #[comptime] write_output: bool,
    #[comptime] rows: usize,
) {
    let c = UNIT_POS as usize;
    for r in 0..rows {
        let e = base + r;
        let mut val = 0.0f32;
        if e < edge.shape(0) {
            val = read2(edge, e, c);
        }
        a[r * 136 + c] = f16::cast_from(val);
    }
    sync_cube();
    mm(
        &a[0..a.len()],
        pw,
        pb,
        p,
        scratch,
        rows,
        128usize,
        256usize,
        true,
        false,
    );
    for r in 0..rows {
        let e = base + r;
        let mut att = 0.0f32;
        if e < edge.shape(0) {
            let source = src[e] as usize;
            let target = dst[e] as usize;
            if c < 64 {
                att = read2(q, target, c) * read2(q, source, 64 + c);
            } else {
                for ax in 0..3 {
                    att += read3(qv, target, ax, c - 64)
                        * (read3(qv, source, ax, c) + read2(unit, e, ax));
                }
            }
            att *= f32::cast_from(p[r * 264 + 128 + c]);
            if write_output {
                projected[e * 256 + c] = p[r * 264 + c];
                projected[e * 256 + 128 + c] = p[r * 264 + 128 + c];
            }
        }
        a[r * 136 + c] = f16::cast_from(att);
    }
    sync_cube();
    mm(
        &a[0..a.len()],
        ew,
        eb,
        h,
        scratch,
        rows,
        128usize,
        128usize,
        true,
        true,
    );
    if !write_output {
        for r in 0..rows {
            a[r * 136 + c] = p[r * 264 + c];
        }
        sync_cube();
    }
    mm(
        &h[0..h.len()],
        fw,
        fb,
        p,
        scratch,
        rows,
        128usize,
        384usize,
        true,
        false,
    );
    if write_output {
        for t in 0..rows * 3 {
            let id = c + t * 128;
            let r = id / 384;
            let f = id % 384;
            if base + r < edge.shape(0) {
                filters[(base + r) * 384 + f] = p[r * 392 + f];
            }
        }
    }
}
#[cube(launch_unchecked)]
fn edge_block(
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    unit: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    pw: &KT<f16>,
    pb: &KT<f16>,
    ew: &KT<f16>,
    eb: &KT<f16>,
    fw: &KT<f16>,
    fb: &KT<f16>,
    projected: &mut [f16],
    filters: &mut [f16],
    #[comptime] rows: usize,
) {
    let base = CUBE_POS_X as usize * rows;
    let mut a = Shared::<[f16]>::new_aligned_slice(rows * 136usize, 32usize);
    let mut p = Shared::<[f16]>::new_aligned_slice(rows * 392usize, 32usize);
    let mut h = Shared::<[f16]>::new_aligned_slice(rows * 136usize, 32usize);
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    edge_shared(
        q,
        qv,
        edge,
        unit,
        src,
        dst,
        pw,
        pb,
        ew,
        eb,
        fw,
        fb,
        &mut a,
        &mut p,
        &mut h,
        &mut scratch,
        base,
        projected,
        filters,
        true,
        rows,
    );
}

#[cube]
fn update_math(
    x: &KT<f16>,
    xv: &KT<f16>,
    mw: &KT<f16>,
    w1: &KT<f16>,
    b1: &KT<f16>,
    w2: &KT<f16>,
    b2: &KT<f16>,
    cw: &KT<f16>,
    a: &mut [f16],
    b: &mut [f16],
    h: &mut [f16],
    comb: &mut [f16],
    scratch: &mut [f32],
    out: &mut [f16],
    outv: &mut [f16],
    #[comptime] aggregated: bool,
) {
    let tid = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 10;
    sync_cube();
    mm(
        &b[0..b.len()],
        mw,
        b1,
        a,
        scratch,
        32usize,
        128usize,
        256usize,
        false,
        false,
    );
    for t in 0..32 {
        let id = tid + t * 128;
        let r = id / 256;
        let c = id % 256;
        let mut val = 0.0;
        if r < 10 && base + r < x.shape(0) {
            if c < 128 {
                val = read2(x, base + r, c);
                if aggregated {
                    val = f32::cast_from(out[(base + r) * 128 + c]);
                }
            } else {
                let j = c - 128;
                let vx = f32::cast_from(a[r * 3 * 264 + j]);
                let vy = f32::cast_from(a[(r * 3 + 1) * 264 + j]);
                let vz = f32::cast_from(a[(r * 3 + 2) * 264 + j]);
                val = f32::sqrt(vx * vx + vy * vy + vz * vz);
            }
        }
        b[r * 264 + c] = f16::cast_from(val);
    }
    sync_cube();
    mm(
        &b[0..b.len()],
        w1,
        b1,
        h,
        scratch,
        16usize,
        256usize,
        256usize,
        true,
        true,
    );
    mm(
        &h[0..h.len()],
        w2,
        b2,
        comb,
        scratch,
        16usize,
        256usize,
        256usize,
        true,
        false,
    );
    for t in 0..32 {
        let id = tid + t * 128;
        let r = id / 128;
        let c = id % 128;
        let n = r / 3;
        let axis = r % 3;
        let aa = (axis + 1) % 3;
        let bb = (axis + 2) % 3;
        let mut val = 0.0;
        if r < 30 {
            let ax = f32::cast_from(a[(n * 3 + aa) * 264 + c]);
            let ay = f32::cast_from(a[(n * 3 + bb) * 264 + c]);
            let bx = f32::cast_from(a[(n * 3 + aa) * 264 + 128 + c]);
            let by = f32::cast_from(a[(n * 3 + bb) * 264 + 128 + c]);
            val = ax * by - ay * bx;
        }
        b[r * 136 + c] = f16::cast_from(val);
    }
    sync_cube();
    // Context hidden storage is dead after comb; reuse it for cross projection.
    mm(
        &b[0..b.len()],
        cw,
        b1,
        h,
        scratch,
        32usize,
        128usize,
        128usize,
        false,
        false,
    );
    for t in 0..10 {
        let id = tid + t * 128;
        let r = id / 128;
        let c = id % 128;
        let n = base + r;
        if n < x.shape(0) {
            let alpha = f32::cast_from(comb[r * 264 + c]);
            let mut oldx = read2(x, n, c);
            if aggregated {
                oldx = f32::cast_from(out[n * 128 + c]);
            }
            out[n * 128 + c] = f16::cast_from(oldx + f32::cast_from(comb[r * 264 + 128 + c]));
            for axis in 0..3 {
                let idx = (n * 3 + axis) * 128 + c;
                let mut oldv = read3(xv, n, axis, c);
                if aggregated {
                    oldv = f32::cast_from(outv[idx]);
                }
                outv[idx] = f16::cast_from(
                    oldv + f32::cast_from(a[(r * 3 + axis) * 264 + 128 + c]) * alpha
                        + f32::cast_from(h[(r * 3 + axis) * 136 + c]),
                );
            }
        }
    }
}
#[cube(launch_unchecked)]
fn update_block(
    x: &KT<f16>,
    xv: &KT<f16>,
    mw: &KT<f16>,
    w1: &KT<f16>,
    b1: &KT<f16>,
    w2: &KT<f16>,
    b2: &KT<f16>,
    cw: &KT<f16>,
    out: &mut [f16],
    outv: &mut [f16],
) {
    let tid = UNIT_POS as usize;
    // 10 nodes fit into 32 padded vector rows, keeping static shared memory <=48KiB.
    let base = CUBE_POS_X as usize * 10;
    let mut a = Shared::<[f16]>::new_aligned_slice(32usize * 264usize, 32usize);
    let mut b = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut h = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut comb = Shared::<[f16]>::new_aligned_slice(16usize * 264usize, 32usize);
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    for t in 0..32 {
        let id = tid + t * 128;
        let r = id / 128;
        let c = id % 128;
        let node = base + r / 3;
        let mut val = 0.0;
        if r < 30 && node < x.shape(0) {
            val = read3(xv, node, r % 3, c);
        }
        b[r * 136 + c] = f16::cast_from(val);
    }
    update_math(
        x,
        xv,
        mw,
        w1,
        b1,
        w2,
        b2,
        cw,
        &mut a,
        &mut b,
        &mut h,
        &mut comb,
        &mut scratch,
        out,
        outv,
        false,
    );
}

#[cube(launch_unchecked)]
fn aggregate_update_block(
    x: &KT<f16>,
    xv: &KT<f16>,
    q: &KT<f16>,
    qv: &KT<f16>,
    ev: &KT<f16>,
    fd: &KT<f16>,
    unit: &KT<f16>,
    cut: &KT<f16>,
    src: &KT<i32>,
    ptr: &KT<i32>,
    dw: &KT<f16>,
    db: &KT<f16>,
    dvw: &KT<f16>,
    alpha: f32,
    alphav: f32,
    mw: &KT<f16>,
    w1: &KT<f16>,
    b1: &KT<f16>,
    w2: &KT<f16>,
    b2: &KT<f16>,
    cw: &KT<f16>,
    out: &mut [f16],
    outv: &mut [f16],
) {
    let tid = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 10;
    let mut a = Shared::<[f16]>::new_aligned_slice(32usize * 264usize, 32usize);
    let mut b = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut h = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut comb = Shared::<[f16]>::new_aligned_slice(16usize * 264usize, 32usize);
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    for t in 0..10 {
        let c = tid;
        let n = base + t;
        let mut scalar = 0.0f32;
        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        let mut vz = 0.0f32;
        let mut dx = 0.0f32;
        let mut dy = 0.0f32;
        let mut dz = 0.0f32;
        if n < x.shape(0) {
            for e in ptr[n] as usize..ptr[n + 1] as usize {
                let source = src[e] as usize;
                let cutoff = f32::cast_from(cut[e]);
                let f = read2(fd, e, c) * cutoff;
                let fv = read2(fd, e, 128 + c) * cutoff;
                let dr = read2(fd, e, 256 + c);
                let dir = f32::cast_from(f16::cast_from(dr / (1.0 + f32::exp(-dr)))) * cutoff;
                scalar += f * (read2(q, source, 128 + c) + read2(ev, e, c));
                vx += fv * read3(qv, source, 0, 128 + c);
                vy += fv * read3(qv, source, 1, 128 + c);
                vz += fv * read3(qv, source, 2, 128 + c);
                dx += dir * read2(unit, e, 0);
                dy += dir * read2(unit, e, 1);
                dz += dir * read2(unit, e, 2);
            }
            let sx = scalar + read2(x, n, c);
            let ax = vx + dx + read3(xv, n, 0, c);
            let ay = vy + dy + read3(xv, n, 1, c);
            let az = vz + dz + read3(xv, n, 2, c);
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(alphav * len) / (len + 1e-12) * f32::cast_from(dvw[c]);
            out[n * 128 + c] = f16::cast_from(
                f32::tanh(alpha * sx) * f32::cast_from(dw[c]) + f32::cast_from(db[c]),
            );
            outv[n * 3 * 128 + c] = f16::cast_from(ax * scale);
            outv[(n * 3 + 1) * 128 + c] = f16::cast_from(ay * scale);
            outv[(n * 3 + 2) * 128 + c] = f16::cast_from(az * scale);
            b[t * 3 * 136 + c] = f16::cast_from(ax * scale);
            b[(t * 3 + 1) * 136 + c] = f16::cast_from(ay * scale);
            b[(t * 3 + 2) * 136 + c] = f16::cast_from(az * scale);
        } else {
            b[t * 3 * 136 + c] = f16::cast_from(0.0f32);
            b[(t * 3 + 1) * 136 + c] = f16::cast_from(0.0f32);
            b[(t * 3 + 2) * 136 + c] = f16::cast_from(0.0f32);
        }
    }
    b[4080usize + tid] = f16::cast_from(0.0f32);
    b[4216usize + tid] = f16::cast_from(0.0f32);
    update_math(
        x,
        xv,
        mw,
        w1,
        b1,
        w2,
        b2,
        cw,
        &mut a,
        &mut b,
        &mut h,
        &mut comb,
        &mut scratch,
        out,
        outv,
        true,
    );
}
#[cube(launch_unchecked)]
fn dock_head_block(
    x: &KT<f16>,
    v: &KT<f16>,
    lig: &KT<i32>,
    ptr: &KT<i32>,
    rw: &KT<f16>,
    rb: &KT<f16>,
    w0: &KT<f16>,
    b0: &KT<f16>,
    w1: &KT<f16>,
    b1: &KT<f16>,
    w2: &KT<f16>,
    b2: &KT<f16>,
    aw0: &KT<f16>,
    ab0: &KT<f16>,
    aw: &KT<f16>,
    ab: &KT<f16>,
    tw: &KT<f16>,
    tb: &KT<f16>,
    sw: &KT<f16>,
    sb: &KT<f16>,
    alpha: f32,
    scale: f32,
    #[comptime] velocity_only: bool,
    velocity: &mut [f16],
    axis: &mut [f16],
    theta: &mut [f16],
    shift: &mut [f16],
) {
    let tid = UNIT_POS as usize;
    let lane = tid % 32;
    let warp = tid / 32;
    let group = CUBE_POS_X as usize;
    let start = ptr[group] as usize;
    let end = ptr[group + 1] as usize;
    let mut a = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut h = Shared::<[f16]>::new_aligned_slice(32usize * 264usize, 32usize);
    let mut b = Shared::<[f16]>::new_aligned_slice(32usize * 264usize, 32usize);
    let mut pooled = Shared::<[f16]>::new_aligned_slice(512usize, 32usize);
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    if !velocity_only {
        let mut mx = -f32::cast_from(3.4028234e38f32);
        let mut vx = 0.0f32;
        let mut vy = 0.0f32;
        let mut vz = 0.0f32;
        for pos in start..end {
            let n = lig[pos] as usize;
            mx = f32::max(mx, read2(x, n, tid));
            vx += read3(v, n, 0, tid);
            vy += read3(v, n, 1, tid);
            vz += read3(v, n, 2, tid);
        }
        let count = f32::max((end - start) as f32, 1.0);
        pooled[tid] = f16::cast_from(vx / count);
        pooled[128 + tid] = f16::cast_from(vy / count);
        pooled[256 + tid] = f16::cast_from(vz / count);
        pooled[384 + tid] = f16::cast_from(mx);
    }
    for part in 0..(end - start + 31) / 32 {
        let base = start + part * 32;
        for t in 0..32 {
            let id = tid + t * 128;
            let r = id / 128;
            let c = id % 128;
            let mut val = 0.0;
            if base + r < end {
                val = read2(x, lig[base + r] as usize, c);
            }
            a[r * 136 + c] = f16::cast_from(val);
        }
        sync_cube();
        mm(
            &a,
            w0,
            b0,
            &mut h,
            &mut scratch,
            32usize,
            128usize,
            256usize,
            true,
            true,
        );
        mm(
            &h,
            w1,
            b1,
            &mut b,
            &mut scratch,
            32usize,
            256usize,
            256usize,
            true,
            true,
        );
        for chunk in 0..8 {
            let r = chunk * 4 + warp;
            let pos = base + r;
            let mut score = 0.0f32;
            let mut rx = 0.0f32;
            let mut ry = 0.0f32;
            let mut rz = 0.0f32;
            for j in 0..8 {
                let c = lane + j * 32;
                score += f32::cast_from(b[r * 264 + c]) * read2(w2, c, 0);
            }
            if pos < end {
                let n = lig[pos] as usize;
                for j in 0..4 {
                    let c = lane + j * 32;
                    let w = read2(rw, c, 0);
                    rx += read3(v, n, 0, c) * w;
                    ry += read3(v, n, 1, c) * w;
                    rz += read3(v, n, 2, c) * w;
                }
            }
            score = plane_sum(score);
            rx = plane_sum(rx);
            ry = plane_sum(ry);
            rz = plane_sum(rz);
            if lane == 0 && pos < end {
                let ss = f32::cast_from(f16::cast_from(
                    f32::cast_from(f16::cast_from(score)) + f32::cast_from(b2[0]),
                ));
                let xx = f32::cast_from(f16::cast_from(
                    f32::cast_from(f16::cast_from(rx)) + f32::cast_from(rb[0]),
                ));
                let yy = f32::cast_from(f16::cast_from(
                    f32::cast_from(f16::cast_from(ry)) + f32::cast_from(rb[0]),
                ));
                let zz = f32::cast_from(f16::cast_from(
                    f32::cast_from(f16::cast_from(rz)) + f32::cast_from(rb[0]),
                ));
                let norm2 = f32::cast_from(f16::cast_from(
                    f32::cast_from(f16::cast_from(xx * xx))
                        + f32::cast_from(f16::cast_from(yy * yy))
                        + f32::cast_from(f16::cast_from(zz * zz)),
                ));
                let norm = f32::cast_from(f16::cast_from(
                    f32::cast_from(f16::cast_from(f32::sqrt(norm2))) + 1e-5,
                ));
                let fac = f32::cast_from(f16::cast_from(f32::tanh(f32::cast_from(
                    f16::cast_from(ss * alpha),
                ))));
                velocity[pos * 3] = f16::cast_from(
                    f32::cast_from(f16::cast_from(
                        f32::cast_from(f16::cast_from(xx / norm)) * fac,
                    )) * scale,
                );
                velocity[pos * 3 + 1] = f16::cast_from(
                    f32::cast_from(f16::cast_from(
                        f32::cast_from(f16::cast_from(yy / norm)) * fac,
                    )) * scale,
                );
                velocity[pos * 3 + 2] = f16::cast_from(
                    f32::cast_from(f16::cast_from(
                        f32::cast_from(f16::cast_from(zz / norm)) * fac,
                    )) * scale,
                );
            }
        }
        sync_cube();
    }
    if !velocity_only {
        // mean(linear(v)) == linear(mean(v)): same real-valued operation, fewer GEMM rows.
        for t in 0..16 {
            let id = tid + t * 128;
            let r = id / 128;
            let c = id % 128;
            let mut val = 0.0;
            if r < 3 {
                val = f32::cast_from(pooled[r * 128 + c]);
            }
            a[r * 136 + c] = f16::cast_from(val);
        }
        sync_cube();
        mm(
            &a,
            aw0,
            ab0,
            &mut h,
            &mut scratch,
            16usize,
            128usize,
            128usize,
            true,
            false,
        );
        let mut aa = 0.0f32;
        let mut tt = 0.0f32;
        if warp < 3 {
            for j in 0..4 {
                let c = lane + j * 32;
                aa += f32::cast_from(h[warp * 136 + c]) * read2(aw, c, 0);
            }
        } else {
            for j in 0..4 {
                let c = lane + j * 32;
                tt += f32::cast_from(pooled[384 + c]) * read2(tw, c, 0);
            }
        }
        aa = plane_sum(aa);
        tt = plane_sum(tt);
        if lane == 0 {
            if warp < 3 {
                axis[group * 3 + warp] =
                    f16::cast_from(f32::cast_from(f16::cast_from(aa)) + f32::cast_from(ab[0]));
            } else {
                theta[group] =
                    f16::cast_from(f32::cast_from(f16::cast_from(tt)) + f32::cast_from(tb[0]));
            }
        }
        sync_cube();
        mm(
            &a,
            sw,
            sb,
            &mut h,
            &mut scratch,
            16usize,
            128usize,
            128usize,
            true,
            false,
        );
        let mut ss = 0.0f32;
        if warp < 3 {
            for j in 0..4 {
                let c = lane + j * 32;
                ss += f32::cast_from(h[warp * 136 + c]);
            }
        }
        ss = plane_sum(ss);
        if lane == 0 && warp < 3 {
            shift[group * 3 + warp] = f16::cast_from(ss / 128.0);
        }
    }
}
#[cube]
fn half_round(x: f32) -> f32 {
    f32::cast_from(f16::cast_from(x))
}
#[cube(launch_unchecked)]
fn init_block(
    elements: &KT<i32>,
    chir: &KT<i32>,
    mask: &KT<i32>,
    types: &KT<i32>,
    edgechir: &KT<i32>,
    vectors: &KT<f16>,
    aw: &KT<f16>,
    bw: &KT<f16>,
    cw: &KT<f16>,
    te: &KT<f16>,
    task: &KT<f16>,
    ew: &KT<f16>,
    ecw: &KT<f16>,
    offset: &KT<f16>,
    rw: &KT<f16>,
    rb: &KT<f16>,
    coeff: f32,
    cutoff: f32,
    #[comptime] kind: u32,
    x: &mut [f16],
    xv: &mut [f16],
    edge: &mut [f16],
    unit: &mut [f16],
    cuts: &mut [f16],
) {
    let tid = UNIT_POS as usize;
    let block = CUBE_POS_X as usize;
    let nodeblocks = (elements.shape(0) + 15) / 16;
    let mut a = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut h = Shared::<[f16]>::new_aligned_slice(32usize * 136usize, 32usize);
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    if block < nodeblocks {
        for r in 0..16 {
            let n = block * 16 + r;
            if n < elements.shape(0) {
                let c = tid;
                let mut val = read2(aw, elements[n] as usize, c);
                if kind == 0 {
                    val = half_round(val + read2(bw, chir[n] as usize, c));
                }
                if kind == 2 || kind == 4 {
                    val = half_round(val + read2(bw, chir[n] as usize, c));
                    val = half_round(val + read2(cw, mask[n] as usize, c));
                    val = half_round(val + read2(te, 0, c));
                    val = half_round(val + read2(task, if kind == 4 { 1usize } else { 0usize }, c));
                }
                if kind == 3 {
                    val = half_round(val + read2(bw, mask[n] as usize, c));
                }
                x[n * 128 + c] = f16::cast_from(val);
                xv[n * 3 * 128 + c] = f16::cast_from(0.0f32);
                xv[(n * 3 + 1) * 128 + c] = f16::cast_from(0.0f32);
                xv[(n * 3 + 2) * 128 + c] = f16::cast_from(0.0f32);
            }
        }
    } else {
        let base = (block - nodeblocks) * 32;
        for r in 0..32 {
            let e = base + r;
            let c = tid;
            let mut val = 0.0f32;
            if e < vectors.shape(0) {
                let vx = read2(vectors, e, 0);
                let vy = read2(vectors, e, 1);
                let vz = read2(vectors, e, 2);
                let ss =
                    half_round(half_round(vx * vx) + half_round(vy * vy) + half_round(vz * vz));
                let len = half_round(half_round(f32::sqrt(ss)) + half_round(0.001f32));
                let diff = half_round(len - f32::cast_from(offset[c]));
                val = half_round(f32::exp(half_round(
                    half_round(diff * diff) * half_round(coeff),
                )));
                if c == 0 {
                    unit[e * 3] = f16::cast_from(vx / len);
                    unit[e * 3 + 1] = f16::cast_from(vy / len);
                    unit[e * 3 + 2] = f16::cast_from(vz / len);
                    let cut = half_round(
                        half_round(half_round(
                            half_round(f32::tanh(half_round(
                                half_round(half_round(len / half_round(cutoff)) * 16.0f32)
                                    - 14.0f32,
                            ))) * (-0.5f32),
                        )) + 0.5f32,
                    );
                    cuts[e] = f16::cast_from(cut);
                }
            }
            a[r * 136 + c] = f16::cast_from(val);
        }
        sync_cube();
        mm(
            &a,
            rw,
            rb,
            &mut h,
            &mut scratch,
            32usize,
            128usize,
            128usize,
            true,
            false,
        );
        for r in 0..32 {
            let e = base + r;
            let c = tid;
            if e < vectors.shape(0) {
                let mut embed = read2(ew, types[e] as usize, c);
                if kind == 2 || kind == 4 {
                    embed = half_round(embed + read2(ecw, edgechir[e] as usize, c));
                }
                edge[e * 128 + c] = f16::cast_from(embed + f32::cast_from(h[r * 136 + c]));
            }
        }
    }
}
#[cube(launch_unchecked)]
fn message_update_block(
    x: &KT<f16>,
    v: &KT<f16>,
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    u: &KT<f16>,
    cut: &KT<f16>,
    pw: &KT<f16>,
    pb: &KT<f16>,
    ew: &KT<f16>,
    eb: &KT<f16>,
    fw: &KT<f16>,
    fb: &KT<f16>,
    dw: &KT<f16>,
    db: &KT<f16>,
    dvw: &KT<f16>,
    mw: &KT<f16>,
    w1: &KT<f16>,
    b1: &KT<f16>,
    w2: &KT<f16>,
    b2: &KT<f16>,
    cw: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    ptr: &KT<i32>,
    alpha: f32,
    av: f32,
    out: &mut [f16],
    outv: &mut [f16],
) {
    let c = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 10;
    // Both phases reuse one shared arena. Slices within each phase are disjoint.
    let mut arena = Shared::<[f16]>::new_aligned_slice(21376usize, 32usize);
    let mut p_arena = arena.clone();
    let mut h_arena = arena.clone();
    let mut comb_arena = arena.clone();
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    let mut ss = Array::<f32>::new(10usize);
    let mut vx = Array::<f32>::new(10usize);
    let mut vy = Array::<f32>::new(10usize);
    let mut vz = Array::<f32>::new(10usize);
    let mut dx = Array::<f32>::new(10usize);
    let mut dy = Array::<f32>::new(10usize);
    let mut dz = Array::<f32>::new(10usize);
    #[unroll]
    for ni in 0..10 {
        ss[ni] = 0.0f32;
        vx[ni] = 0.0f32;
        vy[ni] = 0.0f32;
        vz[ni] = 0.0f32;
        dx[ni] = 0.0f32;
        dy[ni] = 0.0f32;
        dz[ni] = 0.0f32;
    }
    let begin = ptr[base] as usize;
    let last = usize::min(base + 10, x.shape(0));
    let end = ptr[last] as usize;
    for tile in 0..(end - begin + 31) / 32 {
        let edgebase = begin + tile * 32;
        edge_shared(
            q,
            qv,
            edge,
            u,
            src,
            dst,
            pw,
            pb,
            ew,
            eb,
            fw,
            fb,
            &mut arena[0..4352],
            &mut p_arena[4352..16896],
            &mut h_arena[16896..21248],
            &mut scratch,
            edgebase,
            out,
            outv,
            false,
            32usize,
        );
        #[unroll]
        for ni in 0..10 {
            let n = base + ni;
            if n < x.shape(0) {
                let lo = usize::max(ptr[n] as usize, edgebase);
                let hi = usize::min(ptr[n + 1] as usize, edgebase + 32);
                for e in lo..hi {
                    let r = e - edgebase;
                    let source = src[e] as usize;
                    let cutoff = f32::cast_from(cut[e]);
                    let f = f32::cast_from(p_arena[4352 + r * 392 + c]) * cutoff;
                    let fv = f32::cast_from(p_arena[4352 + r * 392 + 128 + c]) * cutoff;
                    let dr = f32::cast_from(p_arena[4352 + r * 392 + 256 + c]);
                    let dir = half_round(dr / (1.0 + f32::exp(-dr))) * cutoff;
                    ss[ni] += f * (read2(q, source, 128 + c) + f32::cast_from(arena[r * 136 + c]));
                    vx[ni] += fv * read3(qv, source, 0, 128 + c);
                    vy[ni] += fv * read3(qv, source, 1, 128 + c);
                    vz[ni] += fv * read3(qv, source, 2, 128 + c);
                    dx[ni] += dir * read2(u, e, 0);
                    dy[ni] += dir * read2(u, e, 1);
                    dz[ni] += dir * read2(u, e, 2);
                }
            }
        }
        sync_cube();
    }
    // Shared edge intermediates are dead; repurpose the same arena for the node update.
    #[unroll]
    for ni in 0..10 {
        let n = base + ni;
        if n < x.shape(0) {
            let sx = ss[ni] + read2(x, n, c);
            let ax = vx[ni] + dx[ni] + read3(v, n, 0, c);
            let ay = vy[ni] + dy[ni] + read3(v, n, 1, c);
            let az = vz[ni] + dz[ni] + read3(v, n, 2, c);
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(av * len) / (len + 1e-12) * f32::cast_from(dvw[c]);
            out[n * 128 + c] = f16::cast_from(
                f32::tanh(alpha * sx) * f32::cast_from(dw[c]) + f32::cast_from(db[c]),
            );
            outv[n * 3 * 128 + c] = f16::cast_from(ax * scale);
            outv[(n * 3 + 1) * 128 + c] = f16::cast_from(ay * scale);
            outv[(n * 3 + 2) * 128 + c] = f16::cast_from(az * scale);
            p_arena[8448 + ni * 3 * 136 + c] = f16::cast_from(ax * scale);
            p_arena[8448 + (ni * 3 + 1) * 136 + c] = f16::cast_from(ay * scale);
            p_arena[8448 + (ni * 3 + 2) * 136 + c] = f16::cast_from(az * scale);
        } else {
            p_arena[8448 + ni * 3 * 136 + c] = f16::cast_from(0.0f32);
            p_arena[8448 + (ni * 3 + 1) * 136 + c] = f16::cast_from(0.0f32);
            p_arena[8448 + (ni * 3 + 2) * 136 + c] = f16::cast_from(0.0f32);
        }
    }
    p_arena[12528usize + c] = f16::cast_from(0.0f32);
    p_arena[12664usize + c] = f16::cast_from(0.0f32);
    update_math(
        x,
        v,
        mw,
        w1,
        b1,
        w2,
        b2,
        cw,
        &mut arena[0..8448],
        &mut p_arena[8448..12800],
        &mut h_arena[12800..17152],
        &mut comb_arena[17152..21376],
        &mut scratch,
        out,
        outv,
        true,
    );
}
fn alloc(x: &CubeTensor, shape: Shape) -> CubeTensor {
    CubeTensor::new_contiguous(
        x.client.clone(),
        x.device.clone(),
        shape.clone(),
        x.client.empty(shape.num_elements() * 2),
        DType::F16,
    )
}
#[backend_extension(Cube, Fusion)]
trait Fused: Backend {
    #[fusion(dtype=x,shape=Shape::new([lig[0],3]))]
    fn conf_head(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        lig: IntTensor<Self>,
        ptr: IntTensor<Self>,
        rw: FloatTensor<Self>,
        rb: FloatTensor<Self>,
        w0: FloatTensor<Self>,
        b0: FloatTensor<Self>,
        w1: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        w2: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        alpha: f32,
        scale: f32,
    ) -> FloatTensor<Self>;

    #[fusion(meta=|x,v,_q,_qv,_edge,_u,_cut,_pw,_pb,_ew,_eb,_fw,_fb,_dw,_db,_dvw,_mw,_w1,_b1,_w2,_b2,_cw,_src,_dst,_ptr,_alpha,_av|(x.clone(),v.clone()))]
    fn message_update(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        edge: FloatTensor<Self>,
        u: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        pw: FloatTensor<Self>,
        pb: FloatTensor<Self>,
        ew: FloatTensor<Self>,
        eb: FloatTensor<Self>,
        fw: FloatTensor<Self>,
        fb: FloatTensor<Self>,
        dw: FloatTensor<Self>,
        db: FloatTensor<Self>,
        dvw: FloatTensor<Self>,
        mw: FloatTensor<Self>,
        w1: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        w2: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        cw: FloatTensor<Self>,
        src: IntTensor<Self>,
        dst: IntTensor<Self>,
        ptr: IntTensor<Self>,
        alpha: f32,
        av: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta=|elements,_chir,_mask,types,_edgechir,_vectors,aw,_bw,_cw,_te,_task,_ew,_ecw,_offset,_rw,_rb,_coeff,_cutoff,_kind| ({let mut t=aw.clone();t.shape=Shape::new([elements.shape[0],128]);t},{let mut t=aw.clone();t.shape=Shape::new([elements.shape[0],3,128]);t},{let mut t=aw.clone();t.shape=Shape::new([types.shape[0],128]);t},{let mut t=aw.clone();t.shape=Shape::new([types.shape[0],3]);t},{let mut t=aw.clone();t.shape=Shape::new([types.shape[0]]);t}))]
    fn initialize(
        elements: IntTensor<Self>,
        chir: IntTensor<Self>,
        mask: IntTensor<Self>,
        types: IntTensor<Self>,
        edgechir: IntTensor<Self>,
        vectors: FloatTensor<Self>,
        aw: FloatTensor<Self>,
        bw: FloatTensor<Self>,
        cw: FloatTensor<Self>,
        te: FloatTensor<Self>,
        task: FloatTensor<Self>,
        ew: FloatTensor<Self>,
        ecw: FloatTensor<Self>,
        offset: FloatTensor<Self>,
        rw: FloatTensor<Self>,
        rb: FloatTensor<Self>,
        coeff: f32,
        cutoff: f32,
        kind: u32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta=|x,_v,lig,ptr,_rw,_rb,_w0,_b0,_w1,_b1,_w2,_b2,_aw0,_ab0,_aw,_ab,_tw,_tb,_sw,_sb,_alpha,_scale| ({let mut t=x.clone();t.shape=Shape::new([lig.shape[0],3]);t},{let mut t=x.clone();t.shape=Shape::new([ptr.shape[0]-1,3]);t},{let mut t=x.clone();t.shape=Shape::new([ptr.shape[0]-1,1]);t},{let mut t=x.clone();t.shape=Shape::new([ptr.shape[0]-1,3]);t}))]
    fn dock_head(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        lig: IntTensor<Self>,
        ptr: IntTensor<Self>,
        rw: FloatTensor<Self>,
        rb: FloatTensor<Self>,
        w0: FloatTensor<Self>,
        b0: FloatTensor<Self>,
        w1: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        w2: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        aw0: FloatTensor<Self>,
        ab0: FloatTensor<Self>,
        aw: FloatTensor<Self>,
        ab: FloatTensor<Self>,
        tw: FloatTensor<Self>,
        tb: FloatTensor<Self>,
        sw: FloatTensor<Self>,
        sb: FloatTensor<Self>,
        alpha: f32,
        scale: f32,
    ) -> (
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
        FloatTensor<Self>,
    );

    #[fusion(meta=|x,v,_q,_qv,_ev,_fd,_u,_cut,_src,_ptr,_dw,_db,_dvw,_alpha,_av,_mw,_w1,_b1,_w2,_b2,_cw|(x.clone(),v.clone()))]
    fn aggregate_update(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        ev: FloatTensor<Self>,
        fd: FloatTensor<Self>,
        u: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        src: IntTensor<Self>,
        ptr: IntTensor<Self>,
        dw: FloatTensor<Self>,
        db: FloatTensor<Self>,
        dvw: FloatTensor<Self>,
        alpha: f32,
        av: f32,
        mw: FloatTensor<Self>,
        w1: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        w2: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        cw: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);

    #[fusion(meta=|x,_v,_w,_b,_wv| ({let mut q=x.clone();q.shape=Shape::new([x.shape[0],256]);q},{let mut q=x.clone();q.shape=Shape::new([x.shape[0],3,256]);q}))]
    fn qkv(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        w: FloatTensor<Self>,
        b: FloatTensor<Self>,
        wv: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta=|_q,_qv,e,_u,_s,_d,_pw,_pb,_ew,_eb,_fw,_fb| ({ let mut p=e.clone(); p.shape=burn::tensor::Shape::new([e.shape[0],256]); p },{ let mut f=e.clone(); f.shape=burn::tensor::Shape::new([e.shape[0],384]); f }))]
    fn edge(
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        e: FloatTensor<Self>,
        u: FloatTensor<Self>,
        s: IntTensor<Self>,
        d: IntTensor<Self>,
        pw: FloatTensor<Self>,
        pb: FloatTensor<Self>,
        ew: FloatTensor<Self>,
        eb: FloatTensor<Self>,
        fw: FloatTensor<Self>,
        fb: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta=|x,v,_mw,_w1,_b1,_w2,_b2,_cw|(x.clone(),v.clone()))]
    fn update(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        mw: FloatTensor<Self>,
        w1: FloatTensor<Self>,
        b1: FloatTensor<Self>,
        w2: FloatTensor<Self>,
        b2: FloatTensor<Self>,
        cw: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
impl Fused for CubeBackend {
    fn message_update(
        x: CubeTensor,
        v: CubeTensor,
        q: CubeTensor,
        qv: CubeTensor,
        edge: CubeTensor,
        u: CubeTensor,
        cut: CubeTensor,
        pw: CubeTensor,
        pb: CubeTensor,
        ew: CubeTensor,
        eb: CubeTensor,
        fw: CubeTensor,
        fb: CubeTensor,
        dw: CubeTensor,
        db: CubeTensor,
        dvw: CubeTensor,
        mw: CubeTensor,
        w1: CubeTensor,
        b1: CubeTensor,
        w2: CubeTensor,
        b2: CubeTensor,
        cw: CubeTensor,
        src: CubeTensor,
        dst: CubeTensor,
        ptr: CubeTensor,
        alpha: f32,
        av: f32,
    ) -> (CubeTensor, CubeTensor) {
        let rows = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([rows, 128]));
        let b = alloc(&x, Shape::new([rows, 3, 128]));
        let client = x.client.clone();
        unsafe {
            message_update_block::launch_unchecked(
                &client,
                CubeCount::Static(rows.div_ceil(10) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.into_tensor_arg(),
                v.into_tensor_arg(),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                edge.into_tensor_arg(),
                u.into_tensor_arg(),
                cut.into_tensor_arg(),
                pw.into_tensor_arg(),
                pb.into_tensor_arg(),
                ew.into_tensor_arg(),
                eb.into_tensor_arg(),
                fw.into_tensor_arg(),
                fb.into_tensor_arg(),
                dw.into_tensor_arg(),
                db.into_tensor_arg(),
                dvw.into_tensor_arg(),
                mw.into_tensor_arg(),
                w1.into_tensor_arg(),
                b1.into_tensor_arg(),
                w2.into_tensor_arg(),
                b2.into_tensor_arg(),
                cw.into_tensor_arg(),
                src.into_tensor_arg(),
                dst.into_tensor_arg(),
                ptr.into_tensor_arg(),
                alpha,
                av,
                BufferArg::from_raw_parts(a.handle.clone(), rows * 128),
                BufferArg::from_raw_parts(b.handle.clone(), rows * 3 * 128),
            );
        }
        (a, b)
    }

    fn initialize(
        elements: CubeTensor,
        chir: CubeTensor,
        mask: CubeTensor,
        types: CubeTensor,
        edgechir: CubeTensor,
        vectors: CubeTensor,
        aw: CubeTensor,
        bw: CubeTensor,
        cw: CubeTensor,
        te: CubeTensor,
        task: CubeTensor,
        ew: CubeTensor,
        ecw: CubeTensor,
        offset: CubeTensor,
        rw: CubeTensor,
        rb: CubeTensor,
        coeff: f32,
        cutoff: f32,
        kind: u32,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let n = elements.meta.shape()[0];
        let e = types.meta.shape()[0];
        let x = alloc(&aw, Shape::new([n, 128]));
        let xv = alloc(&aw, Shape::new([n, 3, 128]));
        let edge = alloc(&aw, Shape::new([e, 128]));
        let unit = alloc(&aw, Shape::new([e, 3]));
        let cuts = alloc(&aw, Shape::new([e]));
        let client = aw.client.clone();
        unsafe {
            init_block::launch_unchecked(
                &client,
                CubeCount::Static((n.div_ceil(16) + e.div_ceil(32)) as u32, 1, 1),
                CubeDim::new_1d(128),
                elements.into_tensor_arg(),
                chir.into_tensor_arg(),
                mask.into_tensor_arg(),
                types.into_tensor_arg(),
                edgechir.into_tensor_arg(),
                vectors.into_tensor_arg(),
                aw.into_tensor_arg(),
                bw.into_tensor_arg(),
                cw.into_tensor_arg(),
                te.into_tensor_arg(),
                task.into_tensor_arg(),
                ew.into_tensor_arg(),
                ecw.into_tensor_arg(),
                offset.into_tensor_arg(),
                rw.into_tensor_arg(),
                rb.into_tensor_arg(),
                coeff,
                cutoff,
                kind,
                BufferArg::from_raw_parts(x.handle.clone(), n * 128),
                BufferArg::from_raw_parts(xv.handle.clone(), n * 3 * 128),
                BufferArg::from_raw_parts(edge.handle.clone(), e * 128),
                BufferArg::from_raw_parts(unit.handle.clone(), e * 3),
                BufferArg::from_raw_parts(cuts.handle.clone(), e),
            );
        }
        (x, xv, edge, unit, cuts)
    }

    fn dock_head(
        x: CubeTensor,
        v: CubeTensor,
        lig: CubeTensor,
        ptr: CubeTensor,
        rw: CubeTensor,
        rb: CubeTensor,
        w0: CubeTensor,
        b0: CubeTensor,
        w1: CubeTensor,
        b1: CubeTensor,
        w2: CubeTensor,
        b2: CubeTensor,
        aw0: CubeTensor,
        ab0: CubeTensor,
        aw: CubeTensor,
        ab: CubeTensor,
        tw: CubeTensor,
        tb: CubeTensor,
        sw: CubeTensor,
        sb: CubeTensor,
        alpha: f32,
        scale: f32,
    ) -> (CubeTensor, CubeTensor, CubeTensor, CubeTensor) {
        let n = lig.meta.shape()[0];
        let groups = ptr.meta.shape()[0] - 1;
        let vel = alloc(&x, Shape::new([n, 3]));
        let axis = alloc(&x, Shape::new([groups, 3]));
        let theta = alloc(&x, Shape::new([groups, 1]));
        let shift = alloc(&x, Shape::new([groups, 3]));
        unsafe {
            dock_head_block::launch_unchecked(
                &x.client,
                CubeCount::Static(groups as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                lig.into_tensor_arg(),
                ptr.into_tensor_arg(),
                rw.into_tensor_arg(),
                rb.into_tensor_arg(),
                w0.into_tensor_arg(),
                b0.into_tensor_arg(),
                w1.into_tensor_arg(),
                b1.into_tensor_arg(),
                w2.into_tensor_arg(),
                b2.into_tensor_arg(),
                aw0.into_tensor_arg(),
                ab0.into_tensor_arg(),
                aw.into_tensor_arg(),
                ab.into_tensor_arg(),
                tw.into_tensor_arg(),
                tb.into_tensor_arg(),
                sw.into_tensor_arg(),
                sb.into_tensor_arg(),
                alpha,
                scale,
                false,
                BufferArg::from_raw_parts(vel.handle.clone(), n * 3),
                BufferArg::from_raw_parts(axis.handle.clone(), groups * 3),
                BufferArg::from_raw_parts(theta.handle.clone(), groups),
                BufferArg::from_raw_parts(shift.handle.clone(), groups * 3),
            );
        }
        (vel, axis, theta, shift)
    }

    fn conf_head(
        x: CubeTensor,
        v: CubeTensor,
        lig: CubeTensor,
        ptr: CubeTensor,
        rw: CubeTensor,
        rb: CubeTensor,
        w0: CubeTensor,
        b0: CubeTensor,
        w1: CubeTensor,
        b1: CubeTensor,
        w2: CubeTensor,
        b2: CubeTensor,
        alpha: f32,
        scale: f32,
    ) -> CubeTensor {
        let n = lig.meta.shape()[0];
        let groups = ptr.meta.shape()[0] - 1;
        let vel = alloc(&x, Shape::new([n, 3]));
        unsafe {
            dock_head_block::launch_unchecked(
                &x.client,
                CubeCount::Static(groups as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                lig.into_tensor_arg(),
                ptr.into_tensor_arg(),
                rw.clone().into_tensor_arg(),
                rb.clone().into_tensor_arg(),
                w0.into_tensor_arg(),
                b0.into_tensor_arg(),
                w1.into_tensor_arg(),
                b1.into_tensor_arg(),
                w2.into_tensor_arg(),
                b2.into_tensor_arg(),
                rw.clone().into_tensor_arg(),
                rb.clone().into_tensor_arg(),
                rw.clone().into_tensor_arg(),
                rb.clone().into_tensor_arg(),
                rw.clone().into_tensor_arg(),
                rb.clone().into_tensor_arg(),
                rw.into_tensor_arg(),
                rb.into_tensor_arg(),
                alpha,
                scale,
                true,
                BufferArg::from_raw_parts(vel.handle.clone(), n * 3),
                BufferArg::from_raw_parts(vel.handle.clone(), n * 3),
                BufferArg::from_raw_parts(vel.handle.clone(), n * 3),
                BufferArg::from_raw_parts(vel.handle.clone(), n * 3),
            );
        }
        vel
    }

    fn aggregate_update(
        x: CubeTensor,
        v: CubeTensor,
        q: CubeTensor,
        qv: CubeTensor,
        ev: CubeTensor,
        fd: CubeTensor,
        u: CubeTensor,
        cut: CubeTensor,
        src: CubeTensor,
        ptr: CubeTensor,
        dw: CubeTensor,
        db: CubeTensor,
        dvw: CubeTensor,
        alpha: f32,
        av: f32,
        mw: CubeTensor,
        w1: CubeTensor,
        b1: CubeTensor,
        w2: CubeTensor,
        b2: CubeTensor,
        cw: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let rows = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([rows, 128]));
        let b = alloc(&x, Shape::new([rows, 3, 128]));
        unsafe {
            aggregate_update_block::launch_unchecked(
                &x.client,
                CubeCount::Static(rows.div_ceil(10) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                ev.into_tensor_arg(),
                fd.into_tensor_arg(),
                u.into_tensor_arg(),
                cut.into_tensor_arg(),
                src.into_tensor_arg(),
                ptr.into_tensor_arg(),
                dw.into_tensor_arg(),
                db.into_tensor_arg(),
                dvw.into_tensor_arg(),
                alpha,
                av,
                mw.into_tensor_arg(),
                w1.into_tensor_arg(),
                b1.into_tensor_arg(),
                w2.into_tensor_arg(),
                b2.into_tensor_arg(),
                cw.into_tensor_arg(),
                BufferArg::from_raw_parts(a.handle.clone(), rows * 128),
                BufferArg::from_raw_parts(b.handle.clone(), rows * 3 * 128),
            );
        }
        (a, b)
    }

    fn qkv(
        x: CubeTensor,
        v: CubeTensor,
        w: CubeTensor,
        b: CubeTensor,
        wv: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let rows = x.meta.shape()[0];
        let q = alloc(&x, Shape::new([rows, 256]));
        let qv = alloc(&x, Shape::new([rows, 3, 256]));
        unsafe {
            qkv_block::launch_unchecked(
                &x.client,
                CubeCount::Static(rows.div_ceil(16) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                w.into_tensor_arg(),
                b.into_tensor_arg(),
                wv.into_tensor_arg(),
                BufferArg::from_raw_parts(q.handle.clone(), rows * 256),
                BufferArg::from_raw_parts(qv.handle.clone(), rows * 3 * 256),
            );
        }
        (q, qv)
    }
    fn edge(
        q: CubeTensor,
        qv: CubeTensor,
        e: CubeTensor,
        u: CubeTensor,
        s: CubeTensor,
        d: CubeTensor,
        pw: CubeTensor,
        pb: CubeTensor,
        ew: CubeTensor,
        eb: CubeTensor,
        fw: CubeTensor,
        fb: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let tile = edge_tile_rows(&e.client);
        let rows = e.meta.shape()[0];
        let p = alloc(&e, Shape::new([rows, 256]));
        let f = alloc(&e, Shape::new([rows, 384]));
        unsafe {
            edge_block::launch_unchecked(
                &e.client,
                CubeCount::Static(rows.div_ceil(tile) as u32, 1, 1),
                CubeDim::new_1d(128),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                e.clone().into_tensor_arg(),
                u.into_tensor_arg(),
                s.into_tensor_arg(),
                d.into_tensor_arg(),
                pw.into_tensor_arg(),
                pb.into_tensor_arg(),
                ew.into_tensor_arg(),
                eb.into_tensor_arg(),
                fw.into_tensor_arg(),
                fb.into_tensor_arg(),
                BufferArg::from_raw_parts(p.handle.clone(), rows * 256),
                BufferArg::from_raw_parts(f.handle.clone(), rows * 384),
                tile,
            );
        }
        (p, f)
    }
    fn update(
        x: CubeTensor,
        v: CubeTensor,
        mw: CubeTensor,
        w1: CubeTensor,
        b1: CubeTensor,
        w2: CubeTensor,
        b2: CubeTensor,
        cw: CubeTensor,
    ) -> (CubeTensor, CubeTensor) {
        let rows = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([rows, 128]));
        let b = alloc(&x, Shape::new([rows, 3, 128]));
        unsafe {
            update_block::launch_unchecked(
                &x.client,
                CubeCount::Static(rows.div_ceil(10) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                mw.into_tensor_arg(),
                w1.into_tensor_arg(),
                b1.into_tensor_arg(),
                w2.into_tensor_arg(),
                b2.into_tensor_arg(),
                cw.into_tensor_arg(),
                BufferArg::from_raw_parts(a.handle.clone(), rows * 128),
                BufferArg::from_raw_parts(b.handle.clone(), rows * 3 * 128),
            );
        }
        (a, b)
    }
}
pub fn edge(
    q: Tensor<2>,
    qv: Tensor<3>,
    e: Tensor<2>,
    u: Tensor<2>,
    s: Tensor<1, Int>,
    d: Tensor<1, Int>,
    pw: Tensor<2>,
    pb: Tensor<1>,
    ew: Tensor<2>,
    eb: Tensor<1>,
    fw: Tensor<2>,
    fb: Tensor<1>,
) -> (Tensor<2>, Tensor<2>) {
    let (a, b) = <Dispatch as Fused>::edge(
        q.into_dispatch(),
        qv.into_dispatch(),
        e.into_dispatch(),
        u.into_dispatch(),
        s.into_dispatch(),
        d.into_dispatch(),
        pw.into_dispatch(),
        pb.into_dispatch(),
        ew.into_dispatch(),
        eb.into_dispatch(),
        fw.into_dispatch(),
        fb.into_dispatch(),
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}
pub fn update(
    x: Tensor<2>,
    v: Tensor<3>,
    mw: Tensor<2>,
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
    cw: Tensor<2>,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Fused>::update(
        x.into_dispatch(),
        v.into_dispatch(),
        mw.into_dispatch(),
        w1.into_dispatch(),
        b1.into_dispatch(),
        w2.into_dispatch(),
        b2.into_dispatch(),
        cw.into_dispatch(),
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}

pub fn qkv(
    x: Tensor<2>,
    v: Tensor<3>,
    w: Tensor<2>,
    b: Tensor<1>,
    wv: Tensor<2>,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Fused>::qkv(
        x.into_dispatch(),
        v.into_dispatch(),
        w.into_dispatch(),
        b.into_dispatch(),
        wv.into_dispatch(),
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}

pub fn aggregate_update(
    x: Tensor<2>,
    v: Tensor<3>,
    q: Tensor<2>,
    qv: Tensor<3>,
    ev: Tensor<2>,
    fd: Tensor<2>,
    u: Tensor<2>,
    cut: Tensor<1>,
    src: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    dw: Tensor<1>,
    db: Tensor<1>,
    dvw: Tensor<1>,
    alpha: f32,
    av: f32,
    mw: Tensor<2>,
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
    cw: Tensor<2>,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Fused>::aggregate_update(
        x.into_dispatch(),
        v.into_dispatch(),
        q.into_dispatch(),
        qv.into_dispatch(),
        ev.into_dispatch(),
        fd.into_dispatch(),
        u.into_dispatch(),
        cut.into_dispatch(),
        src.into_dispatch(),
        ptr.into_dispatch(),
        dw.into_dispatch(),
        db.into_dispatch(),
        dvw.into_dispatch(),
        alpha,
        av,
        mw.into_dispatch(),
        w1.into_dispatch(),
        b1.into_dispatch(),
        w2.into_dispatch(),
        b2.into_dispatch(),
        cw.into_dispatch(),
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}

pub fn dock_head(
    x: Tensor<2>,
    v: Tensor<3>,
    lig: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    rw: Tensor<2>,
    rb: Tensor<1>,
    w0: Tensor<2>,
    b0: Tensor<1>,
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
    aw0: Tensor<2>,
    ab0: Tensor<1>,
    aw: Tensor<2>,
    ab: Tensor<1>,
    tw: Tensor<2>,
    tb: Tensor<1>,
    sw: Tensor<2>,
    sb: Tensor<1>,
    alpha: f32,
    scale: f32,
) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
    let (a, b, c, d) = <Dispatch as Fused>::dock_head(
        x.into_dispatch(),
        v.into_dispatch(),
        lig.into_dispatch(),
        ptr.into_dispatch(),
        rw.into_dispatch(),
        rb.into_dispatch(),
        w0.into_dispatch(),
        b0.into_dispatch(),
        w1.into_dispatch(),
        b1.into_dispatch(),
        w2.into_dispatch(),
        b2.into_dispatch(),
        aw0.into_dispatch(),
        ab0.into_dispatch(),
        aw.into_dispatch(),
        ab.into_dispatch(),
        tw.into_dispatch(),
        tb.into_dispatch(),
        sw.into_dispatch(),
        sb.into_dispatch(),
        alpha,
        scale,
    );
    (
        Tensor::from_dispatch(a),
        Tensor::from_dispatch(b),
        Tensor::from_dispatch(c),
        Tensor::from_dispatch(d),
    )
}

pub fn initialize(
    elements: Tensor<1, Int>,
    chir: Tensor<1, Int>,
    mask: Tensor<1, Int>,
    types: Tensor<1, Int>,
    edgechir: Tensor<1, Int>,
    vectors: Tensor<2>,
    aw: Tensor<2>,
    bw: Tensor<2>,
    cw: Tensor<2>,
    te: Tensor<2>,
    task: Tensor<2>,
    ew: Tensor<2>,
    ecw: Tensor<2>,
    offset: Tensor<1>,
    rw: Tensor<2>,
    rb: Tensor<1>,
    coeff: f32,
    cutoff: f32,
    kind: u32,
) -> (Tensor<2>, Tensor<3>, Tensor<2>, Tensor<2>, Tensor<1>) {
    let (a, b, c, d, e) = <Dispatch as Fused>::initialize(
        elements.into_dispatch(),
        chir.into_dispatch(),
        mask.into_dispatch(),
        types.into_dispatch(),
        edgechir.into_dispatch(),
        vectors.into_dispatch(),
        aw.into_dispatch(),
        bw.into_dispatch(),
        cw.into_dispatch(),
        te.into_dispatch(),
        task.into_dispatch(),
        ew.into_dispatch(),
        ecw.into_dispatch(),
        offset.into_dispatch(),
        rw.into_dispatch(),
        rb.into_dispatch(),
        coeff,
        cutoff,
        kind,
    );
    (
        Tensor::from_dispatch(a),
        Tensor::from_dispatch(b),
        Tensor::from_dispatch(c),
        Tensor::from_dispatch(d),
        Tensor::from_dispatch(e),
    )
}

pub fn message_update(
    x: Tensor<2>,
    v: Tensor<3>,
    q: Tensor<2>,
    qv: Tensor<3>,
    edge: Tensor<2>,
    u: Tensor<2>,
    cut: Tensor<1>,
    pw: Tensor<2>,
    pb: Tensor<1>,
    ew: Tensor<2>,
    eb: Tensor<1>,
    fw: Tensor<2>,
    fb: Tensor<1>,
    dw: Tensor<1>,
    db: Tensor<1>,
    dvw: Tensor<1>,
    mw: Tensor<2>,
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
    cw: Tensor<2>,
    src: Tensor<1, Int>,
    dst: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    alpha: f32,
    av: f32,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Fused>::message_update(
        x.into_dispatch(),
        v.into_dispatch(),
        q.into_dispatch(),
        qv.into_dispatch(),
        edge.into_dispatch(),
        u.into_dispatch(),
        cut.into_dispatch(),
        pw.into_dispatch(),
        pb.into_dispatch(),
        ew.into_dispatch(),
        eb.into_dispatch(),
        fw.into_dispatch(),
        fb.into_dispatch(),
        dw.into_dispatch(),
        db.into_dispatch(),
        dvw.into_dispatch(),
        mw.into_dispatch(),
        w1.into_dispatch(),
        b1.into_dispatch(),
        w2.into_dispatch(),
        b2.into_dispatch(),
        cw.into_dispatch(),
        src.into_dispatch(),
        dst.into_dispatch(),
        ptr.into_dispatch(),
        alpha,
        av,
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}

pub fn conf_head(
    x: Tensor<2>,
    v: Tensor<3>,
    lig: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    rw: Tensor<2>,
    rb: Tensor<1>,
    weights: Vec<(Tensor<2>, Tensor<1>)>,
    alpha: f32,
    scale: f32,
) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as Fused>::conf_head(
        x.into_dispatch(),
        v.into_dispatch(),
        lig.into_dispatch(),
        ptr.into_dispatch(),
        rw.into_dispatch(),
        rb.into_dispatch(),
        weights[0].0.clone().into_dispatch(),
        weights[0].1.clone().into_dispatch(),
        weights[1].0.clone().into_dispatch(),
        weights[1].1.clone().into_dispatch(),
        weights[2].0.clone().into_dispatch(),
        weights[2].1.clone().into_dispatch(),
        alpha,
        scale,
    ))
}
