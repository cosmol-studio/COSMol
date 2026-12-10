//! Channel-vectorized CSR reduction. Preserve the original sequential neighbor
//! accumulation order while changing loads and thread ownership; no partial sums.
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::Tensor as KT;
use cubecl::prelude::*;
use half::f16;
#[cfg(feature = "validation")]
static BENCH_CONFIG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Diagnostic-only: change after completing a request, without concurrent inference.
#[cfg(feature = "validation")]
pub fn set_benchmark_config(width: usize, block: usize) {
    assert!([1, 2, 4, 8].contains(&width) && [32, 64, 128, 256].contains(&block));
    BENCH_CONFIG.store(width * 1024 + block, std::sync::atomic::Ordering::Relaxed);
}
pub fn config() -> (usize, usize) {
    #[cfg(feature = "validation")]
    {
        let v = BENCH_CONFIG.load(std::sync::atomic::Ordering::Relaxed);
        if v != 0 {
            return (v / 1024, v % 1024);
        }
    }
    static CONFIG: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let width = std::env::var("COSMOL_CSR_WIDTH")
            .ok()
            .map(|v| v.parse().expect("CSR width must be 1, 2, 4 or 8"))
            .unwrap_or(4);
        let block = std::env::var("COSMOL_CSR_BLOCK")
            .ok()
            .map(|v| v.parse().expect("CSR block must be 32, 64, 128 or 256"))
            .unwrap_or(if width == 1 { 256 } else { 128 });
        assert!([1, 2, 4, 8].contains(&width) && [32, 64, 128, 256].contains(&block));
        (width, block)
    })
}
#[cube]
fn load<N: Size>(t: &KT<f16>, offset: usize) -> Vector<f32, N> {
    let data = t.as_slice().as_vectorized().with_vector_size::<N>();
    Vector::<f32, N>::cast_from(data[offset / N::value()])
}
#[cube(launch_unchecked)]
fn aggregate_vector<N: Size>(
    x: &KT<f16>,
    xv: &KT<f16>,
    v: &KT<f16>,
    vv: &KT<f16>,
    ev: &KT<f16>,
    filter: &KT<f16>,
    direction: &KT<f16>,
    unit: &KT<f16>,
    cut: &KT<f16>,
    src: &KT<i32>,
    ptr: &KT<i32>,
    out: &mut [f16],
    outv: &mut [f16],
    w: &KT<f16>,
    b: &KT<f16>,
    wv: &KT<f16>,
    alpha: f32,
    alphav: f32,
) {
    let id = ABSOLUTE_POS as usize;
    let d = x.shape(1);
    let width = N::value();
    let dc = d / width;
    let node = id / dc;
    let c = (id % dc) * width;
    if node < x.shape(0) {
        let mut scalar = Vector::<f32, N>::cast_from(0.0f32);
        let mut vx = Vector::<f32, N>::cast_from(0.0f32);
        let mut vy = Vector::<f32, N>::cast_from(0.0f32);
        let mut vz = Vector::<f32, N>::cast_from(0.0f32);
        let mut dx = Vector::<f32, N>::cast_from(0.0f32);
        let mut dy = Vector::<f32, N>::cast_from(0.0f32);
        let mut dz = Vector::<f32, N>::cast_from(0.0f32);
        for e in ptr[node] as usize..ptr[node + 1] as usize {
            let s = src[e] as usize;
            let cutoff = Vector::<f32, N>::cast_from(f32::cast_from(cut[e]));
            let f = load::<N>(filter, e * filter.stride(0) + c) * cutoff;
            let fv = load::<N>(filter, e * filter.stride(0) + d + c) * cutoff;
            let dir = load::<N>(direction, e * direction.stride(0) + 2 * d + c);
            let gate = Vector::<f32, N>::cast_from(Vector::<f16, N>::cast_from(
                dir / (Vector::<f32, N>::cast_from(1.0f32) + Vector::<f32, N>::exp(-dir)),
            )) * cutoff;
            scalar +=
                f * (load::<N>(v, s * v.stride(0) + d + c) + load::<N>(ev, e * ev.stride(0) + c));
            vx += fv * load::<N>(vv, s * vv.stride(0) + d + c);
            vy += fv * load::<N>(vv, s * vv.stride(0) + vv.stride(1) + d + c);
            vz += fv * load::<N>(vv, s * vv.stride(0) + 2 * vv.stride(1) + d + c);
            dx += gate * Vector::<f32, N>::cast_from(f32::cast_from(unit[e * unit.stride(0)]));
            dy += gate
                * Vector::<f32, N>::cast_from(f32::cast_from(
                    unit[e * unit.stride(0) + unit.stride(1)],
                ));
            dz += gate
                * Vector::<f32, N>::cast_from(f32::cast_from(
                    unit[e * unit.stride(0) + 2 * unit.stride(1)],
                ));
        }
        let sx = scalar + load::<N>(x, node * x.stride(0) + c);
        let ax = vx + dx + load::<N>(xv, node * xv.stride(0) + c);
        let ay = vy + dy + load::<N>(xv, node * xv.stride(0) + xv.stride(1) + c);
        let az = vz + dz + load::<N>(xv, node * xv.stride(0) + 2 * xv.stride(1) + c);
        let len = Vector::<f32, N>::sqrt(ax * ax + ay * ay + az * az);
        let scale = Vector::<f32, N>::tanh(Vector::<f32, N>::cast_from(alphav) * len)
            / (len + Vector::<f32, N>::cast_from(1e-12f32))
            * load::<N>(wv, c);
        let result = Vector::<f32, N>::tanh(Vector::<f32, N>::cast_from(alpha) * sx)
            * load::<N>(w, c)
            + load::<N>(b, c);
        out.as_vectorized_mut().with_vector_size_mut::<N>()[id] =
            Vector::<f16, N>::cast_from(result);
        let ov = outv.as_vectorized_mut().with_vector_size_mut::<N>();
        ov[(node * 3 * d + c) / width] = Vector::<f16, N>::cast_from(ax * scale);
        ov[((node * 3 + 1) * d + c) / width] = Vector::<f16, N>::cast_from(ay * scale);
        ov[((node * 3 + 2) * d + c) / width] = Vector::<f16, N>::cast_from(az * scale);
    }
}
/// Vector loads require contiguous, aligned FP16 packed features. Unsupported
/// views keep the generic stride-aware kernel, without a materializing copy.
#[allow(clippy::too_many_arguments)]
pub fn eligible(
    x: &CubeTensor,
    xv: &CubeTensor,
    v: &CubeTensor,
    vv: &CubeTensor,
    ev: &CubeTensor,
    filter: &CubeTensor,
    direction: &CubeTensor,
    w: &CubeTensor,
    b: &CubeTensor,
    wv: &CubeTensor,
    packed: bool,
) -> bool {
    let (width, _) = config();
    if width == 1
        || !packed
        || x.dtype != burn::tensor::DType::F16
        || x.meta.shape()[1] % width != 0
    {
        return false;
    }
    // Full contiguous views guarantee vector alignment; preserve the original
    // stride-aware kernel for arbitrary slices and layouts without adding copies.
    if [x, xv, v, vv, ev, filter, direction, w, b, wv]
        .iter()
        .any(|t| !t.is_contiguous() || t.handle.offset_start.unwrap_or(0) % (width as u64 * 2) != 0)
    {
        return false;
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn launch(
    x: CubeTensor,
    xv: CubeTensor,
    v: CubeTensor,
    vv: CubeTensor,
    ev: CubeTensor,
    filter: CubeTensor,
    direction: CubeTensor,
    unit: CubeTensor,
    cut: CubeTensor,
    src: CubeTensor,
    ptr: CubeTensor,
    out: &CubeTensor,
    outv: &CubeTensor,
    w: CubeTensor,
    b: CubeTensor,
    wv: CubeTensor,
    alpha: f32,
    alphav: f32,
) {
    let (width, block) = config();
    let client = x.client.clone();
    let count = x.meta.shape().num_elements() / width;
    unsafe {
        aggregate_vector::launch_unchecked(
            &client,
            CubeCount::Static(count.div_ceil(block) as u32, 1, 1),
            CubeDim::new_1d(block as u32),
            width,
            x.into_tensor_arg(),
            xv.into_tensor_arg(),
            v.into_tensor_arg(),
            vv.into_tensor_arg(),
            ev.into_tensor_arg(),
            filter.into_tensor_arg(),
            direction.into_tensor_arg(),
            unit.into_tensor_arg(),
            cut.into_tensor_arg(),
            src.into_tensor_arg(),
            ptr.into_tensor_arg(),
            BufferArg::from_raw_parts(out.handle.clone(), out.meta.shape().num_elements()),
            BufferArg::from_raw_parts(outv.handle.clone(), outv.meta.shape().num_elements()),
            w.into_tensor_arg(),
            b.into_tensor_arg(),
            wv.into_tensor_arg(),
            alpha,
            alphav,
        );
    }
}
