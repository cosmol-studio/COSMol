//! Layer weights in one OI-contiguous FP16 allocation. Fixed layout removes
//! per-matrix tensor metadata and address arithmetic from the fused block.
use super::{alloc, half_round, read2, read3};
use crate::weights::Weights;
use anyhow::{Result, ensure};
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
pub const QW: usize = 0;
pub const QB: usize = 32768;
pub const QVW: usize = 33024;
pub const PW: usize = 65792;
pub const PB: usize = 98560;
pub const EW: usize = 98816;
pub const EB: usize = 115200;
pub const FW: usize = 115328;
pub const FB: usize = 164480;
pub const DW: usize = 164864;
pub const DB: usize = 164992;
pub const DVW: usize = 165120;
pub const MW: usize = 165248;
pub const W1: usize = 198016;
pub const B1: usize = 263552;
pub const W2: usize = 263808;
pub const B2: usize = 329344;
pub const CW: usize = 329600;
pub const LEN: usize = 345984;
pub fn load(w: &mut Weights, p: &str) -> Result<Tensor<1>> {
    load_layout(w, p, false)
}
/// QKV and edge kernels only read the prefix before DyT/update parameters.
pub(crate) fn load_interaction(w: &mut Weights, p: &str) -> Result<Tensor<1>> {
    load_layout(w, p, true)
}
fn load_layout(w: &mut Weights, p: &str, interaction_only: bool) -> Result<Tensor<1>> {
    let tk = super::native::device_k(&w.device);
    // CPU preparation can include every supported layout in one portable file.
    #[cfg(feature = "packed-weights")]
    let tk = if std::env::var_os("COSMOL_EXPORT_WEIGHTS").is_some() {
        if let Ok(value) = std::env::var("COSMOL_PREPARE_MMA_K") {
            let prepared = if value == "all" { tk } else { value.parse()? };
            ensure!([0, 8, 16].contains(&prepared), "MMA K must be 0, 8 or 16");
            prepared
        } else {
            tk
        }
    } else {
        tk
    };
    let key = format!("fused:{p}:mma{tk}");
    #[cfg(feature = "packed-weights")]
    if w.is_prepared() {
        let names = [
            "lin_Q",
            "lin_K",
            "lin_V",
            "lin_Q_vec",
            "lin_K_vec",
            "lin_V_vec",
            "edge_V_j",
            "edge",
            "edge_encoder.0",
            "filter_mlp",
            "direction_mlp",
        ]
        .map(|name| format!("{p}.{name}"));
        w.mark_linear_used(&names.iter().map(String::as_str).collect::<Vec<_>>());
        return if interaction_only {
            w.prepared_prefix(&key, DW)
        } else {
            w.prepared_tensor(&key)
        };
    }
    #[cfg(feature = "packed-weights")]
    let recording = w.is_recording();
    #[cfg(not(feature = "packed-weights"))]
    let recording = false;
    let complete_layout = !interaction_only || recording;
    let u = p.replace(".interactions.", ".update.");
    let mut values = Vec::with_capacity(if complete_layout { LEN } else { DW });
    fn add(
        w: &mut Weights,
        out: &mut Vec<f32>,
        start: usize,
        len: usize,
        names: Vec<String>,
    ) -> Result<()> {
        ensure!(out.len() == start, "packed layer offset mismatch");
        for name in names {
            let (v, _) = w.raw_values(&name)?;
            out.extend(v);
        }
        ensure!(out.len() == start + len, "packed layer shape mismatch");
        Ok(())
    }
    add(
        w,
        &mut values,
        QW,
        32768,
        vec![
            format!("{}.lin_Q.weight", p),
            format!("{}.lin_K.weight", p),
            format!("{}.lin_V.weight", p),
        ],
    )?;
    add(
        w,
        &mut values,
        QB,
        256,
        vec![
            format!("{}.lin_Q.bias", p),
            format!("{}.lin_K.bias", p),
            format!("{}.lin_V.bias", p),
        ],
    )?;
    add(
        w,
        &mut values,
        QVW,
        32768,
        vec![
            format!("{}.lin_Q_vec.weight", p),
            format!("{}.lin_K_vec.weight", p),
            format!("{}.lin_V_vec.weight", p),
        ],
    )?;
    add(
        w,
        &mut values,
        PW,
        32768,
        vec![
            format!("{}.edge_V_j.weight", p),
            format!("{}.edge.weight", p),
        ],
    )?;
    add(
        w,
        &mut values,
        PB,
        256,
        vec![format!("{}.edge_V_j.bias", p), format!("{}.edge.bias", p)],
    )?;
    add(
        w,
        &mut values,
        EW,
        16384,
        vec![format!("{}.edge_encoder.0.weight", p)],
    )?;
    add(
        w,
        &mut values,
        EB,
        128,
        vec![format!("{}.edge_encoder.0.bias", p)],
    )?;
    add(
        w,
        &mut values,
        FW,
        49152,
        vec![
            format!("{}.filter_mlp.weight", p),
            format!("{}.direction_mlp.weight", p),
        ],
    )?;
    add(
        w,
        &mut values,
        FB,
        384,
        vec![
            format!("{}.filter_mlp.bias", p),
            format!("{}.direction_mlp.bias", p),
        ],
    )?;
    if complete_layout {
        add(
            w,
            &mut values,
            DW,
            128,
            vec![format!("{}.dyt_scalar.weight", p)],
        )?;
        add(
            w,
            &mut values,
            DB,
            128,
            vec![format!("{}.dyt_scalar.bias", p)],
        )?;
        add(
            w,
            &mut values,
            DVW,
            128,
            vec![format!("{}.dyt_vector.weight", p)],
        )?;
        add(
            w,
            &mut values,
            MW,
            32768,
            vec![format!("{}.channel_mix.weight", u)],
        )?;
        add(
            w,
            &mut values,
            W1,
            65536,
            vec![format!("{}.intra_node_context_net.0.weight", u)],
        )?;
        add(
            w,
            &mut values,
            B1,
            256,
            vec![format!("{}.intra_node_context_net.0.bias", u)],
        )?;
        add(
            w,
            &mut values,
            W2,
            65536,
            vec![format!("{}.intra_node_context_net.2.weight", u)],
        )?;
        add(
            w,
            &mut values,
            B2,
            256,
            vec![format!("{}.intra_node_context_net.2.bias", u)],
        )?;
        add(
            w,
            &mut values,
            CW,
            16384,
            vec![format!("{}.linear_cross.weight", u)],
        )?;
    }
    #[cfg(feature = "packed-weights")]
    if w.is_recording() && std::env::var("COSMOL_PREPARE_MMA_K").as_deref() == Ok("all") {
        for alternative in [0, 8, 16].into_iter().filter(|&k| k != tk) {
            let mut layout = values.clone();
            super::native::pack_values(&mut layout, alternative);
            w.record_fp16(format!("fused:{p}:mma{alternative}"), &layout, vec![LEN])?;
        }
    }
    if complete_layout {
        super::native::pack_values(&mut values, tk);
    } else {
        super::native::pack_interaction(&mut values, tk);
    }
    if interaction_only {
        #[cfg(feature = "packed-weights")]
        if w.is_recording() {
            w.record_fp16(key, &values, vec![LEN])?;
        }
        values.truncate(DW);
        return Ok(crate::weights::upload(values, vec![DW], &w.device, true));
    }
    w.named_upload(&key, values, vec![LEN])
}

#[cube]
fn mm_blob_direct(
    a: &[f16],
    blob: &KT<f16>,
    #[comptime] wo: usize,
    #[comptime] bo: usize,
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
            let bo0 = wo + col * k + kb * 16;
            let bo1 = bo0 + 16 * k;

            let mb0 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::ColMajor,
                &blob[bo0..blob.len()],
                k as u32,
            );
            let mb1 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::ColMajor,
                &blob[bo1..blob.len()],
                k as u32,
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
                        val = f32::cast_from(f16::cast_from(val + f32::cast_from(blob[bo + c])));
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
#[cube]
fn mm_blob_async(
    a: &[f16],
    blob: &KT<f16>,
    #[comptime] wo: usize,
    #[comptime] bo: usize,
    out: &mut [f16],
    scratch: &mut [f32],
    #[comptime] rows: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] biased: bool,
    #[comptime] activate: bool,
    stage: &mut [f16],
) {
    let tid = UNIT_POS as usize;
    let warp = tid / 32;
    let bar0 = barrier::Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    let bar1 = barrier::Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    for cb in 0..n / 128 {
        let g = wo + (cb * 128 + tid) * k;
        let d = tid * 16;
        cubecl::frontend::barrier::copy_async(&blob[g..g + 8], &mut stage[d..d + 8], 8u32);
        cubecl::frontend::barrier::copy_async(
            &blob[g + 8..g + 16],
            &mut stage[d + 8..d + 16],
            8u32,
        );
        bar0.commit_copy_async();
        bar0.arrive_and_wait();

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
            if kb + 1 < k / 16 {
                let g = wo + (cb * 128 + tid) * k + (kb + 1) * 16;
                let d = ((kb + 1) % 2) * 2048 + tid * 16;
                cubecl::frontend::barrier::copy_async(&blob[g..g + 8], &mut stage[d..d + 8], 8u32);
                cubecl::frontend::barrier::copy_async(
                    &blob[g + 8..g + 16],
                    &mut stage[d + 8..d + 16],
                    8u32,
                );
                if kb % 2 == 0 {
                    bar1.commit_copy_async();
                } else {
                    bar0.commit_copy_async();
                }
            }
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
            let bo0 = (kb % 2) * 2048 + (warp * 32) * 16;
            let bo1 = bo0 + 256;

            let mb0 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::ColMajor,
                &stage[bo0..stage.len()],
                16u32,
            );
            let mb1 = cmma::Matrix::<f16>::from_slice(
                cmma::MatrixIdent::B,
                16usize,
                16usize,
                16usize,
                cmma::MatrixLayout::ColMajor,
                &stage[bo1..stage.len()],
                16u32,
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
            if kb + 1 < k / 16 {
                if kb % 2 == 0 {
                    bar1.arrive_and_wait();
                } else {
                    bar0.arrive_and_wait();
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
                        val = f32::cast_from(f16::cast_from(val + f32::cast_from(blob[bo + c])));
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
#[cube]
fn mm_blob(
    a: &[f16],
    blob: &KT<f16>,
    #[comptime] wo: usize,
    #[comptime] bo: usize,
    out: &mut [f16],
    scratch: &mut [f32],
    #[comptime] rows: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] biased: bool,
    #[comptime] activate: bool,
    stage: &mut [f16],
    #[comptime] pipelined: bool,
    #[comptime] native_k: usize,
) {
    if native_k > 0 {
        crate::fused::native::mm(
            a,
            blob,
            wo,
            bo,
            out,
            rows,
            k,
            n,
            biased,
            activate,
            k + 8,
            n + 8,
            native_k,
        );
    } else if pipelined {
        mm_blob_async(
            a, blob, wo, bo, out, scratch, rows, k, n, biased, activate, stage,
        );
    } else {
        mm_blob_direct(a, blob, wo, bo, out, scratch, rows, k, n, biased, activate);
    }
}
#[cube]
fn edge_shared_blob(
    q: &KT<f16>,
    qv: &KT<f16>,
    edge: &KT<f16>,
    unit: &KT<f16>,
    src: &KT<i32>,
    dst: &KT<i32>,
    blob: &KT<f16>,
    a: &mut [f16],
    p: &mut [f16],
    h: &mut [f16],
    scratch: &mut [f32],
    base: usize,
    projected: &mut [f16],
    filters: &mut [f16],
    #[comptime] write_output: bool,
    stage: &mut [f16],
    #[comptime] pipelined: bool,
    #[comptime] native_k: usize,
) {
    let c = UNIT_POS as usize;
    for r in 0..32 {
        let e = base + r;
        let mut val = 0.0f32;
        if e < edge.shape(0) {
            val = read2(edge, e, c);
        }
        a[r * 136 + c] = f16::cast_from(val);
    }
    sync_cube();
    mm_blob(
        &a[0..a.len()],
        blob,
        PW,
        PB,
        p,
        scratch,
        32usize,
        128usize,
        256usize,
        true,
        false,
        stage,
        pipelined,
        native_k,
    );
    for r in 0..32 {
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
    mm_blob(
        &a[0..a.len()],
        blob,
        EW,
        EB,
        h,
        scratch,
        32usize,
        128usize,
        128usize,
        true,
        true,
        stage,
        pipelined,
        native_k,
    );
    if !write_output {
        for r in 0..32 {
            a[r * 136 + c] = p[r * 264 + c];
        }
        sync_cube();
    }
    mm_blob(
        &h[0..h.len()],
        blob,
        FW,
        FB,
        p,
        scratch,
        32usize,
        128usize,
        384usize,
        true,
        false,
        stage,
        pipelined,
        native_k,
    );
    if write_output {
        for t in 0..96 {
            let id = c + t * 128;
            let r = id / 384;
            let f = id % 384;
            if base + r < edge.shape(0) {
                filters[(base + r) * 384 + f] = p[r * 392 + f];
            }
        }
    }
}
#[cube]
fn update_math_blob(
    x: &KT<f16>,
    xv: &KT<f16>,
    blob: &KT<f16>,
    a: &mut [f16],
    b: &mut [f16],
    h: &mut [f16],
    comb: &mut [f16],
    scratch: &mut [f32],
    out: &mut [f16],
    outv: &mut [f16],
    #[comptime] aggregated: bool,
    stage: &mut [f16],
    #[comptime] pipelined: bool,
    #[comptime] native_k: usize,
) {
    let tid = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 4;
    sync_cube();
    mm_blob(
        &b[0..b.len()],
        blob,
        MW,
        B1,
        a,
        scratch,
        16usize,
        128usize,
        256usize,
        false,
        false,
        stage,
        pipelined,
        native_k,
    );
    for t in 0..32 {
        let id = tid + t * 128;
        let r = id / 256;
        let c = id % 256;
        let mut val = 0.0;
        if r < 4 && base + r < x.shape(0) {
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
    mm_blob(
        &b[0..b.len()],
        blob,
        W1,
        B1,
        h,
        scratch,
        16usize,
        256usize,
        256usize,
        true,
        true,
        stage,
        pipelined,
        native_k,
    );
    mm_blob(
        &h[0..h.len()],
        blob,
        W2,
        B2,
        comb,
        scratch,
        16usize,
        256usize,
        256usize,
        true,
        false,
        stage,
        pipelined,
        native_k,
    );
    for t in 0..16 {
        let id = tid + t * 128;
        let r = id / 128;
        let c = id % 128;
        let n = r / 3;
        let axis = r % 3;
        let aa = (axis + 1) % 3;
        let bb = (axis + 2) % 3;
        let mut val = 0.0;
        if r < 12 {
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
    mm_blob(
        &b[0..b.len()],
        blob,
        CW,
        B1,
        h,
        scratch,
        16usize,
        128usize,
        128usize,
        false,
        false,
        stage,
        pipelined,
        native_k,
    );
    for t in 0..4 {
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
fn qkv_packed_block(
    x: &KT<f16>,
    xv: &KT<f16>,
    blob: &KT<f16>,
    out: &mut [f16],
    outv: &mut [f16],
    #[comptime] pipelined: bool,
    #[comptime] native_k: usize,
) {
    let stage_size = comptime![if pipelined { 4096usize } else { 1usize }];
    let mut stage = Shared::<[f16]>::new_aligned_slice(stage_size, 32usize);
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
            mm_blob(
                &a,
                blob,
                QW,
                QB,
                &mut h,
                &mut scratch,
                16usize,
                128usize,
                256usize,
                true,
                false,
                &mut stage,
                pipelined,
                native_k,
            );
        } else {
            mm_blob(
                &a,
                blob,
                QVW,
                QB,
                &mut h,
                &mut scratch,
                16usize,
                128usize,
                256usize,
                false,
                false,
                &mut stage,
                pipelined,
                native_k,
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
#[cube(launch_unchecked)]
fn message_packed_block(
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
    blob: &KT<f16>,
    alpha: f32,
    av: f32,
    out: &mut [f16],
    outv: &mut [f16],
    #[comptime] pipelined: bool,
    #[comptime] native_k: usize,
) {
    let stage_size = comptime![if pipelined { 4096usize } else { 1usize }];
    let mut stage = Shared::<[f16]>::new_aligned_slice(stage_size, 32usize);
    let c = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * 4;
    // Both phases reuse one shared arena. Slices within each phase are disjoint.
    let mut arena = Shared::<[f16]>::new_aligned_slice(21376usize, 32usize);
    let mut p_arena = arena.clone();
    let mut h_arena = arena.clone();
    let mut comb_arena = arena.clone();
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    let mut ss = Array::<f32>::new(4usize);
    let mut vx = Array::<f32>::new(4usize);
    let mut vy = Array::<f32>::new(4usize);
    let mut vz = Array::<f32>::new(4usize);
    let mut dx = Array::<f32>::new(4usize);
    let mut dy = Array::<f32>::new(4usize);
    let mut dz = Array::<f32>::new(4usize);
    #[unroll]
    for ni in 0..4 {
        ss[ni] = 0.0f32;
        vx[ni] = 0.0f32;
        vy[ni] = 0.0f32;
        vz[ni] = 0.0f32;
        dx[ni] = 0.0f32;
        dy[ni] = 0.0f32;
        dz[ni] = 0.0f32;
    }
    let begin = ptr[base] as usize;
    let last = usize::min(base + 4, x.shape(0));
    let end = ptr[last] as usize;
    for tile in 0..(end - begin + 31) / 32 {
        let edgebase = begin + tile * 32;
        edge_shared_blob(
            q,
            qv,
            edge,
            u,
            src,
            dst,
            blob,
            &mut arena[0..4352],
            &mut p_arena[4352..16896],
            &mut h_arena[16896..21248],
            &mut scratch,
            edgebase,
            out,
            outv,
            false,
            &mut stage,
            pipelined,
            native_k,
        );
        #[unroll]
        for ni in 0..4 {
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
    for ni in 0..4 {
        let n = base + ni;
        if n < x.shape(0) {
            let sx = ss[ni] + read2(x, n, c);
            let ax = vx[ni] + dx[ni] + read3(v, n, 0, c);
            let ay = vy[ni] + dy[ni] + read3(v, n, 1, c);
            let az = vz[ni] + dz[ni] + read3(v, n, 2, c);
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(av * len) / (len + 1e-12) * f32::cast_from(blob[DVW + c]);
            out[n * 128 + c] = f16::cast_from(
                f32::tanh(alpha * sx) * f32::cast_from(blob[DW + c]) + f32::cast_from(blob[DB + c]),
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
    for r in 12usize..16usize {
        p_arena[8448 + r * 136 + c] = f16::cast_from(0.0f32);
    }
    update_math_blob(
        x,
        v,
        blob,
        &mut arena[0..8448],
        &mut p_arena[8448..12800],
        &mut h_arena[12800..17152],
        &mut comb_arena[17152..21376],
        &mut scratch,
        out,
        outv,
        true,
        &mut stage,
        pipelined,
        native_k,
    );
}
#[cube(launch_unchecked)]
fn aggregate_packed_block(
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
    blob: &KT<f16>,
    #[comptime] group: usize,
    alpha: f32,
    av: f32,
    out: &mut [f16],
    outv: &mut [f16],
    #[comptime] pipelined: bool,
    #[comptime] native_k: usize,
) {
    let stage_size = comptime![if pipelined { 4096usize } else { 1usize }];
    let mut stage = Shared::<[f16]>::new_aligned_slice(stage_size, 32usize);
    let c = UNIT_POS as usize;
    let base = CUBE_POS_X as usize * group;
    // Both phases reuse one shared arena. Slices within each phase are disjoint.
    let mut arena = Shared::<[f16]>::new_aligned_slice(21376usize, 32usize);
    let mut p_arena = arena.clone();
    let mut h_arena = arena.clone();
    let mut scratch = Shared::<[f32]>::new_aligned_slice(1024usize, 32usize);
    let mut ss = Array::<f32>::new(group);
    let mut vx = Array::<f32>::new(group);
    let mut vy = Array::<f32>::new(group);
    let mut vz = Array::<f32>::new(group);
    let mut dx = Array::<f32>::new(group);
    let mut dy = Array::<f32>::new(group);
    let mut dz = Array::<f32>::new(group);
    #[unroll]
    for ni in 0..group {
        ss[ni] = 0.0f32;
        vx[ni] = 0.0f32;
        vy[ni] = 0.0f32;
        vz[ni] = 0.0f32;
        dx[ni] = 0.0f32;
        dy[ni] = 0.0f32;
        dz[ni] = 0.0f32;
    }
    let begin = ptr[base] as usize;
    let last = usize::min(base + group, x.shape(0));
    let end = ptr[last] as usize;
    for tile in 0..(end - begin + 31) / 32 {
        let edgebase = begin + tile * 32;
        edge_shared_blob(
            q,
            qv,
            edge,
            u,
            src,
            dst,
            blob,
            &mut arena[0..4352],
            &mut p_arena[4352..16896],
            &mut h_arena[16896..21248],
            &mut scratch,
            edgebase,
            out,
            outv,
            false,
            &mut stage,
            pipelined,
            native_k,
        );
        #[unroll]
        for ni in 0..group {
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
    for ni in 0..group {
        let n = base + ni;
        if n < x.shape(0) {
            let sx = ss[ni] + read2(x, n, c);
            let ax = vx[ni] + dx[ni] + read3(v, n, 0, c);
            let ay = vy[ni] + dy[ni] + read3(v, n, 1, c);
            let az = vz[ni] + dz[ni] + read3(v, n, 2, c);
            let len = f32::sqrt(ax * ax + ay * ay + az * az);
            let scale = f32::tanh(av * len) / (len + 1e-12) * f32::cast_from(blob[DVW + c]);
            out[n * 128 + c] = f16::cast_from(
                f32::tanh(alpha * sx) * f32::cast_from(blob[DW + c]) + f32::cast_from(blob[DB + c]),
            );
            outv[n * 3 * 128 + c] = f16::cast_from(ax * scale);
            outv[(n * 3 + 1) * 128 + c] = f16::cast_from(ay * scale);
            outv[(n * 3 + 2) * 128 + c] = f16::cast_from(az * scale);
        }
    }
}
#[backend_extension(Cube, Fusion)]
pub(crate) trait Packed: Backend {
    #[fusion(meta=|x,_v,_w|({let mut t=x.clone();t.shape=Shape::new([x.shape[0],256]);t},{let mut t=x.clone();t.shape=Shape::new([x.shape[0],3,256]);t}))]
    fn qkv(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        w: FloatTensor<Self>,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta=|x,v,_q,_qv,_e,_u,_cut,_src,_dst,_ptr,_w,_alpha,_av|(x.clone(),v.clone()))]
    fn aggregate(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        e: FloatTensor<Self>,
        u: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        src: IntTensor<Self>,
        dst: IntTensor<Self>,
        ptr: IntTensor<Self>,
        w: FloatTensor<Self>,
        alpha: f32,
        av: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
    #[fusion(meta=|x,v,_q,_qv,_e,_u,_cut,_src,_dst,_ptr,_w,_alpha,_av|(x.clone(),v.clone()))]
    fn message(
        x: FloatTensor<Self>,
        v: FloatTensor<Self>,
        q: FloatTensor<Self>,
        qv: FloatTensor<Self>,
        e: FloatTensor<Self>,
        u: FloatTensor<Self>,
        cut: FloatTensor<Self>,
        src: IntTensor<Self>,
        dst: IntTensor<Self>,
        ptr: IntTensor<Self>,
        w: FloatTensor<Self>,
        alpha: f32,
        av: f32,
    ) -> (FloatTensor<Self>, FloatTensor<Self>);
}
impl Packed for CubeBackend {
    fn qkv(x: CubeTensor, v: CubeTensor, w: CubeTensor) -> (CubeTensor, CubeTensor) {
        let n = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([n, 256]));
        let b = alloc(&x, Shape::new([n, 3, 256]));
        unsafe {
            qkv_packed_block::launch_unchecked(
                &x.client,
                CubeCount::Static(n.div_ceil(16) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                w.into_tensor_arg(),
                BufferArg::from_raw_parts(a.handle.clone(), n * 256),
                BufferArg::from_raw_parts(b.handle.clone(), n * 3 * 256),
                pipeline_for(&x.client),
                super::native::tile_k(&x.client),
            );
        }
        (a, b)
    }
    fn aggregate(
        x: CubeTensor,
        v: CubeTensor,
        q: CubeTensor,
        qv: CubeTensor,
        e: CubeTensor,
        u: CubeTensor,
        cut: CubeTensor,
        src: CubeTensor,
        dst: CubeTensor,
        ptr: CubeTensor,
        w: CubeTensor,
        alpha: f32,
        av: f32,
    ) -> (CubeTensor, CubeTensor) {
        let group = csr_group();
        let n = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([n, 128]));
        let b = alloc(&x, Shape::new([n, 3, 128]));
        unsafe {
            aggregate_packed_block::launch_unchecked(
                &x.client,
                CubeCount::Static(n.div_ceil(group) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                e.into_tensor_arg(),
                u.into_tensor_arg(),
                cut.into_tensor_arg(),
                src.into_tensor_arg(),
                dst.into_tensor_arg(),
                ptr.into_tensor_arg(),
                w.into_tensor_arg(),
                group,
                alpha,
                av,
                BufferArg::from_raw_parts(a.handle.clone(), n * 128),
                BufferArg::from_raw_parts(b.handle.clone(), n * 3 * 128),
                pipeline_for(&x.client),
                super::native::tile_k(&x.client),
            );
        }
        (a, b)
    }
    fn message(
        x: CubeTensor,
        v: CubeTensor,
        q: CubeTensor,
        qv: CubeTensor,
        e: CubeTensor,
        u: CubeTensor,
        cut: CubeTensor,
        src: CubeTensor,
        dst: CubeTensor,
        ptr: CubeTensor,
        w: CubeTensor,
        alpha: f32,
        av: f32,
    ) -> (CubeTensor, CubeTensor) {
        let n = x.meta.shape()[0];
        let a = alloc(&x, Shape::new([n, 128]));
        let b = alloc(&x, Shape::new([n, 3, 128]));
        unsafe {
            message_packed_block::launch_unchecked(
                &x.client,
                CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                CubeDim::new_1d(128),
                x.clone().into_tensor_arg(),
                v.into_tensor_arg(),
                q.into_tensor_arg(),
                qv.into_tensor_arg(),
                e.into_tensor_arg(),
                u.into_tensor_arg(),
                cut.into_tensor_arg(),
                src.into_tensor_arg(),
                dst.into_tensor_arg(),
                ptr.into_tensor_arg(),
                w.into_tensor_arg(),
                alpha,
                av,
                BufferArg::from_raw_parts(a.handle.clone(), n * 128),
                BufferArg::from_raw_parts(b.handle.clone(), n * 3 * 128),
                pipeline_for(&x.client),
                super::native::tile_k(&x.client),
            );
        }
        (a, b)
    }
}
pub fn qkv(x: Tensor<2>, v: Tensor<3>, w: Tensor<1>) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Packed>::qkv(x.into_dispatch(), v.into_dispatch(), w.into_dispatch());
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}
pub fn message(
    x: Tensor<2>,
    v: Tensor<3>,
    q: Tensor<2>,
    qv: Tensor<3>,
    e: Tensor<2>,
    u: Tensor<2>,
    cut: Tensor<1>,
    src: Tensor<1, Int>,
    dst: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    w: Tensor<1>,
    alpha: f32,
    av: f32,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Packed>::message(
        x.into_dispatch(),
        v.into_dispatch(),
        q.into_dispatch(),
        qv.into_dispatch(),
        e.into_dispatch(),
        u.into_dispatch(),
        cut.into_dispatch(),
        src.into_dispatch(),
        dst.into_dispatch(),
        ptr.into_dispatch(),
        w.into_dispatch(),
        alpha,
        av,
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}

pub fn aggregate(
    x: Tensor<2>,
    v: Tensor<3>,
    q: Tensor<2>,
    qv: Tensor<3>,
    e: Tensor<2>,
    u: Tensor<2>,
    cut: Tensor<1>,
    src: Tensor<1, Int>,
    dst: Tensor<1, Int>,
    ptr: Tensor<1, Int>,
    w: Tensor<1>,
    alpha: f32,
    av: f32,
) -> (Tensor<2>, Tensor<3>) {
    let (a, b) = <Dispatch as Packed>::aggregate(
        x.into_dispatch(),
        v.into_dispatch(),
        q.into_dispatch(),
        qv.into_dispatch(),
        e.into_dispatch(),
        u.into_dispatch(),
        cut.into_dispatch(),
        src.into_dispatch(),
        dst.into_dispatch(),
        ptr.into_dispatch(),
        w.into_dispatch(),
        alpha,
        av,
    );
    (Tensor::from_dispatch(a), Tensor::from_dispatch(b))
}

pub fn csr_group() -> usize {
    static GROUP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GROUP.get_or_init(|| {
        let value = std::env::var("COSMOL_CSR_GROUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4);
        assert!([2, 4, 8, 10, 16].contains(&value));
        value
    })
}

pub fn async_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("COSMOL_ASYNC_GEMM").is_ok_and(|v| v == "1"))
}

pub fn pipeline_for(client: &cubecl::client::Client) -> bool {
    let p = client.properties();
    super::pipeline_allowed(
        async_enabled() && super::native::tile_k(client) == 0,
        cfg!(feature = "cuda-cpp"),
        p.features.copy_async,
        p.hardware.max_shared_memory_size,
    )
}
