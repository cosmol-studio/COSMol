#![cfg(feature = "validation")]
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};
use cosmol_dock_model::{csr, kernels, network::download};
fn tensor<const D: usize>(
    shape: [usize; D],
    seed: usize,
    dtype: FloatDType,
    d: &Device,
) -> Tensor<D> {
    let n = shape.iter().product();
    let values: Vec<f32> = (0..n)
        .map(|i| {
            let v = (i as u32)
                .wrapping_mul(1664525)
                .wrapping_add((seed as u32).wrapping_mul(1013904223));
            ((v >> 12) % 8191) as f32 / 32768.0 - 0.125
        })
        .collect();
    Tensor::<D>::from_data(TensorData::new(values, shape), d).cast(dtype)
}
fn ints(v: Vec<i32>, d: &Device) -> Tensor<1, Int> {
    let n = v.len();
    Tensor::from_data(TensorData::new(v, [n]), d)
}
fn evaluate(
    n: usize,
    width: usize,
    block: usize,
    views: bool,
    dtype: FloatDType,
    d: &Device,
) -> (Vec<f32>, Vec<f32>) {
    csr::set_benchmark_config(width, block);
    let degrees = [0, 1, 2, 3, 15, 16, 31, 32, 63, 64, 127, 257];
    let mut src = vec![];
    let mut ptr = vec![0];
    for node in 0..n {
        let degree = if n == 1 {
            3
        } else {
            degrees[node % degrees.len()]
        };
        for e in 0..degree {
            src.push(((e * 7 + node * 3) % n) as i32);
        }
        ptr.push(src.len() as i32);
    }
    let e = src.len();
    let x = tensor([n, 128], 1, dtype, d);
    let xv = tensor([n, 3, 128], 2, dtype, d);
    let v = tensor([n, 256], 3, dtype, d);
    let vv = tensor([n, 3, 256], 4, dtype, d);
    let ev = if views {
        tensor([e, 256], 5, dtype, d).slice([0..e, 0..128])
    } else {
        tensor([e, 128], 5, dtype, d)
    };
    let f = tensor([e, 384], 6, dtype, d);
    let unit = tensor([e, 3], 7, dtype, d);
    let cut = tensor([e], 8, dtype, d);
    let w = if views {
        tensor([129], 9, dtype, d).slice([1..129])
    } else {
        tensor([128], 9, dtype, d)
    };
    let b = tensor([128], 10, dtype, d);
    let wv = tensor([128], 11, dtype, d);
    let (a, b) = kernels::aggregate_dyt(
        x,
        xv,
        v,
        vv,
        ev,
        f.clone(),
        f,
        unit,
        cut,
        ints(src, d),
        ints(ptr, d),
        w,
        b,
        wv,
        0.37,
        0.29,
        true,
    );
    (download(a), download(b))
}
#[test]
#[ignore = "requires CUDA; COSMOL_GPU defaults to 1"]
fn csr_vectorization_keeps_scalar_results_and_view_fallbacks() {
    cosmol_dock_model::initialize();
    let gpu = std::env::var("COSMOL_GPU")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(1);
    let device = Device::cuda(gpu);
    let configs = [(2, 128), (4, 128), (8, 128), (4, 64), (4, 256)];
    for n in [1, 7, 33] {
        for views in [false, true] {
            let reference = evaluate(n, 1, 256, views, FloatDType::F16, &device);
            for (width, block) in configs {
                let result = evaluate(n, width, block, views, FloatDType::F16, &device);
                assert_eq!(
                    result, reference,
                    "n={n}, width={width}, block={block}, views={views}"
                );
            }
        }
    }
    let reference = evaluate(7, 1, 256, true, FloatDType::F32, &device);
    assert_eq!(
        evaluate(7, 4, 128, true, FloatDType::F32, &device),
        reference,
        "FP32 fallback changed"
    );
}
