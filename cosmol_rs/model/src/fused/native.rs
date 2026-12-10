//! Explicit MMA fragments: keep weights in registers and fuse the epilogue without
//! staging each accumulator fragment through a CTA-wide FP32 scratch buffer.
use cubecl::prelude::Tensor as KT;
use cubecl::prelude::*;
use half::f16;

pub fn tile_k(client: &Client) -> usize {
    static REQUEST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*REQUEST.get_or_init(|| std::env::var("COSMOL_NATIVE_MMA").map_or(true, |v| v == "1")) {
        return 0;
    }
    let props = client.properties();
    let force = std::env::var("COSMOL_MMA_K")
        .ok()
        .map(|v| v.parse::<u32>().expect("MMA K must be 8 or 16"));
    assert!(force.is_none_or(|k| [8, 16].contains(&k)));
    // CubeCL advertises only the preferred FP16 shape on Ampere. PTX also
    // permits the SM75 K=8 instruction there; expose it for compatibility tests.
    if force == Some(8)
        && props.features.matmul.mma.iter().any(|s| {
            s.m == 16
                && s.n == 8
                && s.k == 16
                && s.a_type == ElemType::Float(cubecl::ir::FloatKind::F16)
                && s.b_type == s.a_type
                && s.cd_type == ElemType::Float(cubecl::ir::FloatKind::F32)
        })
    {
        return 8;
    }
    for k in [16, 8] {
        if force.is_some_and(|f| f != k) {
            continue;
        }

        if props.features.matmul.mma.iter().any(|s| {
            s.m == 16
                && s.n == 8
                && s.k == k
                && s.a_type == ElemType::Float(cubecl::ir::FloatKind::F16)
                && s.b_type == s.a_type
                && s.cd_type == ElemType::Float(cubecl::ir::FloatKind::F32)
        }) {
            return k as usize;
        }
    }
    0
}
/// Pack once on the CPU for coalesced, instruction-order weight reads.
pub fn packed_enabled() -> bool {
    true
}
pub fn device_k(device: &burn::tensor::Device) -> usize {
    match device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(d) => tile_k(&d.client()),
        #[allow(unreachable_patterns)]
        _ => 0,
    }
}
pub fn pack_values(values: &mut [f32], tk: usize) {
    pack_matrices(values, tk, 9);
}
pub(crate) fn pack_interaction(values: &mut [f32], tk: usize) {
    assert_eq!(values.len(), super::packed::DW);
    pack_matrices(values, tk, 5);
}
fn pack_matrices(values: &mut [f32], tk: usize, matrices: usize) {
    if tk == 0 || !packed_enabled() {
        return;
    }
    use super::packed::*;
    for (offset, k, n) in [
        (QW, 128, 256),
        (QVW, 128, 256),
        (PW, 128, 256),
        (EW, 128, 128),
        (FW, 128, 384),
        (MW, 128, 256),
        (W1, 256, 256),
        (W2, 256, 256),
        (CW, 128, 128),
    ]
    .into_iter()
    .take(matrices)
    {
        let input = values[offset..offset + k * n].to_vec();
        for cb in 0..n / 128 {
            for kb in 0..k / tk {
                for warp in 0..4 {
                    for nt in 0..4 {
                        for i in 0..tk / 8 {
                            for lane in 0..32 {
                                for j in 0..2 {
                                    let kk = lane % 4 * 2 + i * 8 + j;
                                    let col = cb * 128 + warp * 32 + nt * 8 + lane / 4;
                                    let dst = cb * k * 128
                                        + kb * 128 * tk
                                        + (warp * 4 + nt) * 8 * tk
                                        + i * 64
                                        + lane * 2
                                        + j;
                                    values[offset + dst] = input[col * k + kb * tk + kk];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
#[cube]
pub fn mm(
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
    #[comptime] tile_k: usize,
) {
    let warp = UNIT_POS as usize / 32;
    let lane = UNIT_POS_PLANE;
    let def = cmma::MmaDefinition::<f16, f16, f32>::new(16usize, 8usize, tile_k);
    let na = comptime![tile_k / 4];
    let nb = comptime![tile_k / 8];
    let nc = comptime![4usize];
    let vb = comptime![2usize];
    let vc = comptime![1usize];
    for cb in 0..n / 128 {
        let mut b_all = Array::<Vector<f16, Const<2>>>::new(comptime![4 * nb]);
        let mut accum = Array::<Vector<f32, Const<1>>>::new(rows);
        #[unroll]
        for i in 0..(rows / 16) * 4 * nc {
            accum[i] = Vector::<f32, Const<1>>::cast_from(0.0f32);
        }
        for kb in 0..k / tile_k {
            #[unroll]
            for nt in 0..4 {
                #[unroll]
                for i in 0..nb {
                    let mut value = Vector::<f16, Const<2>>::empty();
                    #[unroll]
                    for j in 0..vb {
                        value.insert(
                            j,
                            w[wo + cb * k * 128
                                + kb * 128 * tile_k
                                + (warp * 4 + nt) * 8 * tile_k
                                + i * 64
                                + lane as usize * 2
                                + j],
                        );
                    }
                    b_all[nt * nb + i] = value;
                }
            }
            #[unroll]
            for rm in 0..rows / 16 {
                let row = rm * 16 + (lane as usize % 16);
                let col = kb * tile_k + (lane as usize / 16) * 8;
                let start = row * lda + col;
                let ar = def.load_matrix::<_, Const<2>>(
                    &a[start..start + 8],
                    cmma::MatrixIdent::A,
                    na,
                    false,
                );
                #[unroll]
                for nt in 0..4 {
                    let mut br = Array::<Vector<f16, Const<2>>>::new(nb);
                    #[unroll]
                    for i in 0..nb {
                        br[i] = b_all[nt * nb + i];
                    }
                    let mut cr = Array::<Vector<f32, Const<1>>>::new(nc);
                    #[unroll]
                    for i in 0..nc {
                        cr[i] = accum[(rm * 4 + nt) * nc + i];
                    }
                    def.execute_inplace(&ar, &br, &mut cr);
                    #[unroll]
                    for i in 0..nc {
                        accum[(rm * 4 + nt) * nc + i] = cr[i];
                    }
                }
            }
        }
        // All warps finish reading A before an optional in-place epilogue writes it.
        sync_cube();
        #[unroll]
        for rm in 0..rows / 16 {
            #[unroll]
            for nt in 0..4 {
                #[unroll]
                for i in 0..nc {
                    let reg = accum[(rm * 4 + nt) * nc + i];
                    #[unroll]
                    for j in 0..vc {
                        let (rr, cc) = def.position_of_nth(
                            lane,
                            (i * vc + j) as u32,
                            cmma::MatrixIdent::Accumulator,
                        );
                        let row = rm * 16 + rr as usize;
                        let col = cb * 128 + warp * 32 + nt * 8 + cc as usize;
                        let mut value = f32::cast_from(f16::cast_from(reg.extract(j)));
                        if biased {
                            value =
                                f32::cast_from(f16::cast_from(value + f32::cast_from(w[bo + col])));
                        }
                        if activate {
                            value = value / (1.0 + f32::exp(-value));
                        }
                        out[row * ldo + col] = f16::cast_from(value);
                    }
                }
            }
        }
        sync_cube();
    }
}

/// Keep only one 8-column fragment group live across K to limit register pressure.
/// Unlike `mm`, input and output MUST be disjoint: columns are stored before
/// later column groups have finished reading all input channels.
#[cube]
pub fn mm_stream_columns(
    a: &[f16],
    w: &KT<f16>,
    #[comptime] wo: usize,
    #[comptime] bo: usize,
    out: &mut [f16],
    #[comptime] rows: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] activate: bool,
    #[comptime] lda: usize,
    #[comptime] ldo: usize,
    #[comptime] tile_k: usize,
) {
    let warp = UNIT_POS as usize / 32;
    let lane = UNIT_POS_PLANE;
    let def = cmma::MmaDefinition::<f16, f16, f32>::new(16usize, 8usize, tile_k);
    let na = comptime![tile_k / 4];
    let nb = comptime![tile_k / 8];
    for cb in 0..n / 128 {
        // Deliberately not unrolled: one accumulator group, not four, is live.
        for nt in 0..4 {
            let mut accum = Array::<Vector<f32, Const<1>>>::new(comptime![rows / 4]);
            #[unroll]
            for i in 0..comptime![rows / 4] {
                accum[i] = Vector::<f32, Const<1>>::cast_from(0.0f32);
            }
            for kb in 0..k / tile_k {
                let mut br = Array::<Vector<f16, Const<2>>>::new(nb);
                #[unroll]
                for i in 0..nb {
                    let mut value = Vector::<f16, Const<2>>::empty();
                    #[unroll]
                    for j in 0..2 {
                        value.insert(
                            j,
                            w[wo + cb * k * 128
                                + kb * 128 * tile_k
                                + (warp * 4 + nt) * 8 * tile_k
                                + i * 64
                                + lane as usize * 2
                                + j],
                        );
                    }
                    br[i] = value;
                }
                #[unroll]
                for rm in 0..rows / 16 {
                    let start =
                        (rm * 16 + lane as usize % 16) * lda + kb * tile_k + lane as usize / 16 * 8;
                    let ar = def.load_matrix::<_, Const<2>>(
                        &a[start..start + 8],
                        cmma::MatrixIdent::A,
                        na,
                        false,
                    );
                    let mut cr = Array::<Vector<f32, Const<1>>>::new(4usize);
                    #[unroll]
                    for i in 0..4 {
                        cr[i] = accum[rm * 4 + i];
                    }
                    def.execute_inplace(&ar, &br, &mut cr);
                    #[unroll]
                    for i in 0..4 {
                        accum[rm * 4 + i] = cr[i];
                    }
                }
            }
            #[unroll]
            for rm in 0..rows / 16 {
                #[unroll]
                for i in 0..4 {
                    let (rr, cc) =
                        def.position_of_nth(lane, i as u32, cmma::MatrixIdent::Accumulator);
                    let row = rm * 16 + rr as usize;
                    let col = cb * 128 + warp * 32 + nt * 8 + cc as usize;
                    let dot = f32::cast_from(f16::cast_from(accum[rm * 4 + i].extract(0usize)));
                    let mut value =
                        f32::cast_from(f16::cast_from(dot + f32::cast_from(w[bo + col])));
                    if activate {
                        value = value / (1.0 + f32::exp(-value));
                    }
                    out[row * ldo + col] = f16::cast_from(value);
                }
            }
        }
    }
    sync_cube();
}
