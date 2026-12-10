//! Independent scalar references for the memory-saving CubeCL blocks.
use burn::tensor::{Device, Int, Tensor, TensorData};
use cosmol_dock_model::{kernels, network::download};

fn tensor<const D: usize>(v: Vec<f32>, shape: [usize; D], d: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(v, shape), d)
}
fn ints(v: &[i32], d: &Device) -> Tensor<1, Int> {
    Tensor::from_data(TensorData::new(v.to_vec(), [v.len()]), d)
}
fn values(n: usize, phase: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 17 + phase) % 103) as f32 - 51.0) / 73.0)
        .collect()
}
fn close(actual: Vec<f32>, expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let max = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    eprintln!("max absolute error: {max:.8e}");
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.is_finite() && (a - b).abs() <= 2e-5 * (1.0 + b.abs()))
    );
}

#[test]
#[ignore = "requires CUDA; uses GPU 1"]
fn fused_blocks_match_scalar_reference() {
    let device = Device::cuda(1);
    let (n, d) = (5, 128);
    // Includes a zero-degree node and a degree spanning multiple lanes.
    let src = [1, 2, 0, 3, 1, 2, 4];
    let dst = [0, 0, 1, 1, 2, 2, 2];
    let ptr = [0, 2, 4, 7, 7, 7];
    let e = src.len();
    let q = values(n * d / 2, 1);
    let k = values(n * d / 2, 2);
    let qv = values(n * 3 * d / 2, 3);
    let kv = values(n * 3 * d / 2, 4);
    let edge = values(e * d, 5);
    let unit = values(e * 3, 6);
    let mut expected = vec![0.0; e * d];
    for i in 0..e {
        for c in 0..d {
            let s = src[i] as usize;
            let t = dst[i] as usize;
            let a = if c < d / 2 {
                q[t * d / 2 + c] * k[s * d / 2 + c]
            } else {
                (0..3)
                    .map(|axis| {
                        qv[(t * 3 + axis) * d / 2 + c - d / 2]
                            * (kv[(s * 3 + axis) * d / 2 + c - d / 2] + unit[i * 3 + axis])
                    })
                    .sum()
            };
            expected[i * d + c] = a * edge[i * d + c];
        }
    }
    close(
        download(kernels::attention(
            tensor(q, [n, d / 2], &device),
            tensor(k, [n, d / 2], &device),
            tensor(qv, [n, 3, d / 2], &device),
            tensor(kv, [n, 3, d / 2], &device),
            tensor(edge, [e, d], &device),
            tensor(unit.clone(), [e, 3], &device),
            ints(&src, &device),
            ints(&dst, &device),
        )),
        &expected,
    );
    let x = values(n * d, 7);
    let xv = values(n * 3 * d, 8);
    let v = values(n * d, 9);
    let vv = values(n * 3 * d, 10);
    let ev = values(e * d, 11);
    let filter = values(e * 2 * d, 12);
    let direction = values(e * d, 13);
    let cut = values(e, 14);
    let mut ex = x.clone();
    let mut exv = xv.clone();
    for node in 0..n {
        for c in 0..d {
            for i in ptr[node] as usize..ptr[node + 1] as usize {
                let s = src[i] as usize;
                ex[node * d + c] += filter[i * 2 * d + c] * cut[i] * (v[s * d + c] + ev[i * d + c]);
                for a in 0..3 {
                    exv[(node * 3 + a) * d + c] +=
                        filter[i * 2 * d + d + c] * cut[i] * vv[(s * 3 + a) * d + c]
                            + direction[i * d + c] * cut[i] * unit[i * 3 + a];
                }
            }
        }
    }
    let (a, b) = kernels::aggregate(
        tensor(x.clone(), [n, d], &device),
        tensor(xv, [n, 3, d], &device),
        tensor(v, [n, d], &device),
        tensor(vv, [n, 3, d], &device),
        tensor(ev, [e, d], &device),
        tensor(filter, [e, 2 * d], &device),
        tensor(direction, [e, d], &device),
        tensor(unit, [e, 3], &device),
        tensor(cut, [e], &device),
        ints(&src, &device),
        ints(&ptr, &device),
    );
    close(download(a), &ex);
    close(download(b), &exv);
    for mode in 0..3 {
        let mut p = vec![];
        for (start, end) in [(0, 2), (2, 5)] {
            for c in 0..d {
                let vs = (start..end).map(|i| x[i * d + c]);
                p.push(match mode {
                    0 => vs.sum::<f32>() / (end - start) as f32,
                    1 => vs.fold(f32::NEG_INFINITY, f32::max),
                    _ => vs.sum(),
                });
            }
        }
        close(
            download(kernels::pool(
                tensor(x.clone(), [n, d], &device),
                ints(&[0, 2, 5], &device),
                mode,
            )),
            &p,
        );
    }
}
