//! FP32 SIMT GEMM: forbid implicit TF32 stage/register conversion.
use burn::{
    backend::{Backend, Dispatch, backend_extension, tensor::FloatTensor},
    tensor::{Shape, Tensor},
};
use burn_cubecl::{CubeBackend, tensor::CubeTensor};
use cubecl::prelude::*;
use cubek::{
    matmul::{
        definition::{MatmulElems, MatmulGlobalElems},
        multi_level,
        strategy::Strategy,
    },
    std::InputBinding,
};
use std::cell::Cell;
thread_local! { static STRICT: Cell<bool> = const { Cell::new(false) }; }
pub(crate) fn enabled() -> bool {
    STRICT.get()
}
pub(crate) fn with<R>(run: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            STRICT.set(self.0);
        }
    }
    let _reset = Reset(STRICT.replace(true));
    run()
}
#[backend_extension(Cube, Fusion)]
trait StrictGemm: Backend {
    #[fusion(dtype=a,shape=Shape::new([a[0],b[1]]))]
    fn strict_gemm(a: FloatTensor<Self>, b: FloatTensor<Self>) -> FloatTensor<Self>;
}
impl StrictGemm for CubeBackend {
    fn strict_gemm(a: CubeTensor, b: CubeTensor) -> CubeTensor {
        assert_eq!(a.dtype, burn::tensor::DType::F32);
        assert_eq!(b.dtype, a.dtype);
        let shape = Shape::new([a.meta.shape()[0], b.meta.shape()[1]]);
        let out = CubeTensor::new_contiguous(
            a.client.clone(),
            a.device.clone(),
            shape.clone(),
            a.client.empty(shape.num_elements() * 4),
            a.dtype,
        );
        let f32_type = f32::elem_type_native();
        let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: f32_type,
            rhs: f32_type,
            out: f32_type,
        });
        let strategy = Strategy::MultiLevel(multi_level::Strategy::SimpleUnit(Default::default()));
        let client = a.client.clone();
        cubek::matmul::launch::launch_ref(
            &strategy,
            &client,
            InputBinding::new(a.binding(), f32_type),
            InputBinding::new(b.binding(), f32_type),
            out.clone().binding(),
            &mut dtypes,
        )
        .expect("strict FP32 SIMT matmul");
        assert_eq!(
            dtypes.lhs_register, f32_type,
            "strict GEMM must not select TF32"
        );
        assert_eq!(dtypes.rhs_register, f32_type);
        assert_eq!(dtypes.lhs_stage, f32_type);
        assert_eq!(dtypes.rhs_stage, f32_type);
        out
    }
}
pub(crate) fn matmul(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as StrictGemm>::strict_gemm(
        a.into_dispatch(),
        b.into_dispatch(),
    ))
}
