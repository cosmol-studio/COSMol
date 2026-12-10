use burn::tensor::{DType, Device, Int, Tensor, TensorData};
use cosmol_dock_model::{kernels, network::download};
fn round(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}
fn tensor<const D: usize>(v: &[f32], shape: [usize; D], device: &Device) -> Tensor<D> {
    let t = Tensor::<D>::from_data(
        TensorData::new(
            v.iter()
                .copied()
                .map(half::f16::from_f32)
                .collect::<Vec<_>>(),
            shape,
        ),
        device,
    )
    .cast(burn::tensor::FloatDType::F16);
    assert_eq!(t.dtype(), DType::F16);
    t
}
fn ints(v: &[i32], device: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(v.to_vec(), [v.len()]), device)
}
fn data(n: usize, p: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + p) % 31) as f32 - 15.0) / 32.0)
        .collect()
}
fn check(a: Vec<f32>, b: &[f32]) {
    let max = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!("packed FP16 max error {max:.8e}");
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|v| v.is_finite()) && max < 0.002);
}
#[test]
#[ignore = "requires GPU 1"]
fn packed_fp16_blocks_match_scalar_formulas() {
    let dev = Device::cuda(1);
    let (n, d) = (5, 128);
    let src = [1, 2, 0, 3, 1, 2, 4];
    let dst = [0, 0, 1, 1, 2, 2, 2];
    let ptr = [0, 2, 4, 7, 7, 7];
    let e = src.len();
    let qkv = data(n * 2 * d, 1);
    let qkvv = data(n * 3 * 2 * d, 2);
    let edge = data(e * 2 * d, 3);
    let unit = data(e * 3, 4);
    let mut a = vec![0.0; e * d];
    for i in 0..e {
        let s = src[i] as usize;
        let t = dst[i] as usize;
        for c in 0..d {
            let value = if c < d / 2 {
                qkv[t * 2 * d + c] * qkv[s * 2 * d + d / 2 + c]
            } else {
                let j = c - d / 2;
                (0..3)
                    .map(|k| {
                        qkvv[(t * 3 + k) * 2 * d + j]
                            * (qkvv[(s * 3 + k) * 2 * d + d / 2 + j] + unit[i * 3 + k])
                    })
                    .sum()
            };
            a[i * d + c] = round(value * edge[i * 2 * d + d + c]);
        }
    }
    check(
        download(kernels::attention_packed(
            tensor(&qkv, [n, 2 * d], &dev),
            tensor(&qkvv, [n, 3, 2 * d], &dev),
            tensor(&edge, [e, 2 * d], &dev),
            tensor(&unit, [e, 3], &dev),
            ints(&src, &dev),
            ints(&dst, &dev),
        )),
        &a,
    );
    let x = data(n * d, 5);
    let xv = data(n * 3 * d, 6);
    let fd = data(e * 3 * d, 7);
    let cut = data(e, 8);
    let w = vec![2.0; d];
    let b = vec![round(0.1); d];
    let wv = vec![2.0; d];
    let mut expected = vec![0.0; n * d];
    let mut expectedv = vec![0.0; n * 3 * d];
    for node in 0..n {
        for c in 0..d {
            let mut scalar = 0.0;
            let mut vector = [0.0; 3];
            let mut direction = [0.0; 3];
            for i in ptr[node] as usize..ptr[node + 1] as usize {
                let s = src[i] as usize;
                scalar +=
                    fd[i * 3 * d + c] * cut[i] * (qkv[s * 2 * d + d + c] + edge[i * 2 * d + c]);
                let t = fd[i * 3 * d + 2 * d + c];
                let alpha = round(t / (1.0 + (-t).exp())) * cut[i];
                for k in 0..3 {
                    vector[k] += fd[i * 3 * d + d + c] * cut[i] * qkvv[(s * 3 + k) * 2 * d + d + c];
                    direction[k] += alpha * unit[i * 3 + k];
                }
            }
            for k in 0..3 {
                vector[k] += direction[k] + xv[(node * 3 + k) * d + c];
            }
            let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
            let scale = (0.5 * norm).tanh() / (norm + 1e-12) * wv[c];
            for k in 0..3 {
                expectedv[(node * 3 + k) * d + c] = round(vector[k] * scale);
            }
            expected[node * d + c] = round((0.5 * (scalar + x[node * d + c])).tanh() * w[c] + b[c]);
        }
    }
    let f = tensor(&fd, [e, 3 * d], &dev);
    let (a, b) = kernels::aggregate_dyt(
        tensor(&x, [n, d], &dev),
        tensor(&xv, [n, 3, d], &dev),
        tensor(&qkv, [n, 2 * d], &dev),
        tensor(&qkvv, [n, 3, 2 * d], &dev),
        tensor(&edge, [e, 2 * d], &dev),
        f.clone(),
        f,
        tensor(&unit, [e, 3], &dev),
        tensor(&cut, [e], &dev),
        ints(&src, &dev),
        ints(&ptr, &dev),
        tensor(&w, [d], &dev),
        tensor(&b, [d], &dev),
        tensor(&wv, [d], &dev),
        0.5,
        0.5,
        true,
    );
    assert_eq!(a.dtype(), DType::F16);
    assert_eq!(b.dtype(), DType::F16);
    check(download(a), &expected);
    check(download(b), &expectedv);
    let mut norm_expected = vec![0.0; n * d];
    let mut cross_expected = vec![0.0; n * 3 * d];
    let mut scalar_expected = vec![0.0; n * d];
    let mut vec_expected = vec![0.0; n * 3 * d];
    for node in 0..n {
        for c in 0..d {
            let a = [
                qkvv[(node * 3) * 2 * d + c],
                qkvv[(node * 3 + 1) * 2 * d + c],
                qkvv[(node * 3 + 2) * 2 * d + c],
            ];
            let b = [
                qkvv[(node * 3) * 2 * d + d + c],
                qkvv[(node * 3 + 1) * 2 * d + d + c],
                qkvv[(node * 3 + 2) * 2 * d + d + c],
            ];
            norm_expected[node * d + c] = round(a.iter().map(|v| v * v).sum::<f32>().sqrt());
            let cross = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            scalar_expected[node * d + c] = round(x[node * d + c] + qkv[node * 2 * d + d + c]);
            for axis in 0..3 {
                cross_expected[(node * 3 + axis) * d + c] = round(cross[axis]);
                vec_expected[(node * 3 + axis) * d + c] = round(
                    xv[(node * 3 + axis) * d + c]
                        + b[axis] * qkv[node * 2 * d + c]
                        + round(cross[axis]),
                );
            }
        }
    }
    check(
        download(kernels::norm_packed(tensor(&qkvv, [n, 3, 2 * d], &dev))),
        &norm_expected,
    );
    let cross = kernels::cross_packed(tensor(&qkvv, [n, 3, 2 * d], &dev));
    check(download(cross.clone()), &cross_expected);
    let (a, b) = kernels::update_packed(
        tensor(&x, [n, d], &dev),
        tensor(&xv, [n, 3, d], &dev),
        tensor(&qkvv, [n, 3, 2 * d], &dev),
        tensor(&qkv, [n, 2 * d], &dev),
        cross,
    );
    check(download(a), &scalar_expected);
    check(download(b), &vec_expected);
    let zero = vec![0.0; d];
    let zerov = vec![0.0; 3 * d];
    let bias = vec![round(0.1); d];
    let (a, b) = kernels::dyt(
        tensor(&zero, [1, d], &dev),
        tensor(&zerov, [1, 3, d], &dev),
        tensor(&w, [d], &dev),
        tensor(&bias, [d], &dev),
        tensor(&wv, [d], &dev),
        0.5,
        0.5,
    );
    check(download(a), &bias);
    check(download(b), &zerov);
}
