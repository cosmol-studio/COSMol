#![cfg(feature = "validation")]
use anyhow::Result;
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use cosmol_dock_model::{
    fused::{native, packed, tiled},
    network::try_download,
};
fn values(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / 16777215.0 * 2.0 - 1.0) * scale
        })
        .collect()
}
fn tensor<const D: usize>(shape: [usize; D], seed: u32, scale: f32, device: &Device) -> Tensor<D> {
    Tensor::<D>::from_data(
        TensorData::new(values(shape.iter().product(), seed, scale), shape),
        device,
    )
    .cast(FloatDType::F16)
}
#[test]
#[ignore = "requires CUDA GPU; prewarms explicit edge experiments"]
fn streamed_edge_matches_original_with_tails_and_strides() -> Result<()> {
    cosmol_dock_model::allow_compilation();
    cosmol_dock_model::initialize();
    let gpu: usize = std::env::var("COSMOL_TEST_GPU")
        .unwrap_or("1".into())
        .parse()?;
    let device = Device::cuda(gpu);
    let n = 37;
    let mut weights = values(packed::LEN, 49, 0.08);
    native::pack_values(&mut weights, native::device_k(&device));
    let weights = Tensor::<1>::from_data(TensorData::new(weights, [packed::LEN]), &device)
        .cast(FloatDType::F16);
    let q = tensor([n, 256], 31, 0.5, &device);
    let qv = tensor([3, n, 256], 77, 0.5, &device).swap_dims(0, 1);
    for rows in [16, 32, 64] {
        tiled::set_benchmark_rows(rows);
        for e in [1, 17, 63, 64, 65, 129, 1025] {
            let edge = tensor([128, e], e as u32 + 3, 0.5, &device).transpose();
            let unit = tensor([e, 3], e as u32 + 11, 0.5, &device);
            let ids = |m: usize| {
                Tensor::<1, Int>::from_data(
                    TensorData::new(
                        (0..e).map(|i| ((i * m + 3) % n) as i32).collect::<Vec<_>>(),
                        [e],
                    ),
                    &device,
                )
            };
            let src = ids(7);
            let dst = ids(11);
            tiled::set_benchmark_variant(0);
            let (a, b) = tiled::edge(
                q.clone(),
                qv.clone(),
                edge.clone(),
                unit.clone(),
                src.clone(),
                dst.clone(),
                weights.clone(),
            );
            let reference = (try_download(a)?, try_download(b)?);
            for variant in [1, 2] {
                tiled::set_benchmark_variant(variant);
                let (a, b) = tiled::edge(
                    q.clone(),
                    qv.clone(),
                    edge.clone(),
                    unit.clone(),
                    src.clone(),
                    dst.clone(),
                    weights.clone(),
                );
                let actual = (try_download(a)?, try_download(b)?);
                for (label, a, b) in [
                    ("edge", &reference.0, actual.0),
                    ("filter", &reference.1, actual.1),
                ] {
                    assert_eq!(a.len(), b.len());
                    let bits = a
                        .iter()
                        .zip(&b)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert!(b.iter().all(|v| v.is_finite()));
                    assert_eq!(
                        bits, 0,
                        "{label}: rows={rows}, edges={e}, variant={variant}"
                    );
                }
                eprintln!("edge stream exact: rows={rows}, edges={e}, variant={variant}");
            }
        }
    }
    Ok(())
}
