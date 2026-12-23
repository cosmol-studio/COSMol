//! Exercise Burn's output alias choices without changing inference.
use crate::COSMol;
use anyhow::{Result, ensure};
use burn::tensor::{DType, Shape};
use burn_cubecl::{ops::numeric, tensor::CubeTensor};
use cubecl::bytes::Bytes;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Output {
    Left,
    Right,
    Separate,
}

impl COSMol {
    /// Prewarm FP32 binary kernels whose output depends on tensor ownership.
    /// Call once when preparing a docking cache, before representative docking runs.
    pub fn warmup_ranker_binops(&self) -> Result<()> {
        if self.ranker.is_none() {
            return Ok(());
        }
        let device = cubecl::Device::Cuda(cubecl::device::CudaDevice::new(self.gpu));
        let client = device.client();
        let tensor = |dims: &[usize], pitched: bool| {
            let shape = Shape::from(dims);
            let len = shape.num_elements() * if pitched { 2 } else { 1 };
            let handle = client.create(Bytes::from_elems(vec![1f32; len]));
            let mut t = CubeTensor::new_contiguous(
                client.clone(),
                device.clone(),
                shape,
                handle,
                DType::F32,
            );
            if pitched {
                // A view of half the channels of a wider projection.
                t.meta.strides_mut()[0] *= 2;
            }
            t
        };

        let run = |op: fn(CubeTensor, CubeTensor) -> CubeTensor,
                   left: &[usize],
                   right: &[usize],
                   pitched: bool|
         -> Result<()> {
            for output in [Output::Left, Output::Right, Output::Separate] {
                // A broadcast operand cannot hold the expanded result.
                if output == Output::Right && left != right {
                    continue;
                }
                let lhs = tensor(left, false);
                let rhs = tensor(right, pitched);
                let id = |t: &CubeTensor| t.handle.clone().binding().memory.id();
                let (l, r) = (id(&lhs), id(&rhs));
                // CubeCL permits up to two handle references for in-place writes.
                let share = |t: &CubeTensor| [t.handle.clone(), t.handle.clone()];
                let _left = (output != Output::Left).then(|| share(&lhs));
                let _right = (output != Output::Right).then(|| share(&rhs));
                let result = op(lhs, rhs);
                let actual = match id(&result) {
                    x if x == l => Output::Left,
                    x if x == r => Output::Right,
                    _ => Output::Separate,
                };
                ensure!(
                    actual == output,
                    "ranker warmup {left:?} {right:?} pitched={pitched}: expected {output:?}, got {actual:?}"
                );
            }
            Ok(())
        };

        let matrix = &[128, 128];
        for op in [numeric::add, numeric::sub, numeric::mul] {
            run(op, matrix, matrix, false)?;
        }
        run(numeric::add, matrix, matrix, true)?;
        for op in [numeric::add, numeric::mul] {
            run(op, matrix, &[1, 128], false)?;
        }
        run(numeric::mul, &[128, 3, 128], &[128, 1, 128], false)?;
        cubecl::future::block_on(client.sync())?;
        Ok(())
    }
}
