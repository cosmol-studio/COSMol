//! Free conformers: shared Joint weights/FP16 kernels, GPU CSR and integration.
use crate::{
    gpu_graph::{GpuDockingGraph, StaticGraphData},
    network::{GpuGraph, try_download},
    runtime::{Runtime, Timings},
};
use anyhow::{Result, ensure};
use burn::{
    backend::{
        Backend, Dispatch, DispatchKindConversion, DispatchTensor, backend_extension,
        tensor::FloatTensor,
    },
    tensor::{DType, Shape, Tensor},
};
use burn_cubecl::{Cube, CubeBackend, tensor::CubeTensor};
use cosmol_dock_utils::{
    graph::{self, Graph},
    prior::HarmonicPrior,
    *,
};
use cubecl::prelude::*;
use half::f16;
use rand::{SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    sync::{Arc, atomic::Ordering},
    time::Instant,
};
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConformerOptions {
    pub num_conformations: usize,
    pub steps: usize,
    pub temperature: f32,
    pub atom_budget: usize,
    pub seed: u64,
}
impl Default for ConformerOptions {
    fn default() -> Self {
        Self {
            num_conformations: 20,
            steps: 50,
            temperature: 2.0,
            atom_budget: 128000,
            seed: 42,
        }
    }
}
impl ConformerOptions {
    /// Standalone generation defaults, independent of screening's support ensemble.
    pub fn standalone() -> Self {
        Self {
            num_conformations: 40,
            temperature: 1.0,
            ..Self::default()
        }
    }
}
#[cube(launch_unchecked)]
fn integrate_kernel<F: Float>(
    positions: &cubecl::prelude::Tensor<f32>,
    velocity: &cubecl::prelude::Tensor<F>,
    scale: f32,
    output: &mut [f32],
) {
    let i = ABSOLUTE_POS as usize;
    if i < output.len() {
        let row = i / 3;
        let axis = i % 3;
        output[i] = positions[row * positions.stride(0) + axis * positions.stride(1)]
            + f32::cast_from(velocity[row * velocity.stride(0) + axis * velocity.stride(1)])
                * scale;
    }
}
#[backend_extension(Cube, Fusion)]
trait Integration: Backend {
    #[fusion(dtype=positions,shape=positions.clone())]
    fn integrate(
        positions: FloatTensor<Self>,
        velocity: FloatTensor<Self>,
        scale: f32,
    ) -> FloatTensor<Self>;
}
impl Integration for CubeBackend {
    fn integrate(positions: CubeTensor, velocity: CubeTensor, scale: f32) -> CubeTensor {
        let n = positions.meta.shape().num_elements();
        let h = positions.client.empty(n * 4);
        let out = CubeTensor::new_contiguous(
            positions.client.clone(),
            positions.device.clone(),
            Shape::new([n / 3, 3]),
            h,
            DType::F32,
        );
        unsafe {
            let args = BufferArg::from_raw_parts(out.handle.clone(), n);
            let grid = CubeCount::Static(n.div_ceil(256) as u32, 1, 1);
            match velocity.dtype {
                DType::F16 => integrate_kernel::launch_unchecked::<f16>(
                    &positions.client,
                    grid,
                    CubeDim::new_1d(256),
                    positions.clone().into_tensor_arg(),
                    velocity.into_tensor_arg(),
                    scale,
                    args,
                ),
                DType::F32 => integrate_kernel::launch_unchecked::<f32>(
                    &positions.client,
                    grid,
                    CubeDim::new_1d(256),
                    positions.clone().into_tensor_arg(),
                    velocity.into_tensor_arg(),
                    scale,
                    args,
                ),
                _ => unreachable!("conformer velocity dtype"),
            }
        }
        out
    }
}
fn integrate(positions: Tensor<2>, velocity: Tensor<2>, scale: f32) -> Tensor<2> {
    Tensor::from_dispatch(<Dispatch as Integration>::integrate(
        positions.into_dispatch(),
        velocity.into_dispatch(),
        scale,
    ))
}
/// Check an asynchronous GPU result without downloading coordinates.
fn check(tensor: &Tensor<2>) -> Result<()> {
    let t = <DispatchTensor as DispatchKindConversion<Cube>>::try_into_backend(
        tensor.clone().into_dispatch(),
    )
    .unwrap()
    .float();
    let t = t.client.clone().resolve_tensor_float::<CubeBackend>(t);
    cubecl::future::block_on(t.client.sync_buffers([&t.handle]))?;
    Ok(())
}
fn points(x: Tensor<2>) -> Result<Vec<Point>> {
    Ok(try_download(x)?
        .chunks_exact(3)
        .map(|x| [x[0], x[1], x[2]])
        .collect())
}
fn time(step: usize, steps: usize) -> f32 {
    let spacing = 1.0 / steps as f32;
    if step < (steps + 1) / 2 {
        step as f32 * spacing
    } else {
        1.0 - (steps - step) as f32 * spacing
    }
}
impl Runtime {
    pub fn learned_conformer_pose_limit(&self) -> Option<usize> {
        let n = self.conf_pose_limit.load(Ordering::Relaxed);
        (n < usize::MAX).then_some(n)
    }
    pub fn infer_conformations(
        &self,
        inputs: &[UnboundLigand],
        options: &ConformerOptions,
    ) -> Result<(Vec<Vec<Vec<Point>>>, Timings)> {
        self.infer_conformations_with_initial(inputs, options, None)
    }
    /// Initial poses use ligand-major, conformation-minor ordering, as Python.
    pub fn infer_conformations_with_initial(
        &self,
        inputs: &[UnboundLigand],
        options: &ConformerOptions,
        initial: Option<&[Vec<Point>]>,
    ) -> Result<(Vec<Vec<Vec<Point>>>, Timings)> {
        ensure!(
            !inputs.is_empty()
                && options.num_conformations > 0
                && options.steps > 0
                && options.atom_budget > 0
                && options.temperature.is_finite()
                && options.temperature > 0.0,
            "invalid conformer options"
        );
        let start = Instant::now();
        // This validated placeholder is never included by ligand_only().
        let receptor = Arc::new(Protein {
            graph: AtomGraph {
                elements: vec![6],
                positions: vec![[0.0; 3]],
                bonds: vec![],
                chirality: vec![0],
                centers: vec![],
            },
            backbone_positions: vec![],
            backbone_atom_types: vec![],
            backbone_residue_types: vec![],
        });
        let complexes: Vec<_> = inputs
            .iter()
            .enumerate()
            .map(|(i, g)| PreparedComplex {
                version: 1,
                name: format!("conf_{i}"),
                ligand: g.ligand.clone(),
                protein: receptor.clone(),
                pocket_center: Some([0.0; 3]),
            })
            .collect();
        for c in &complexes {
            c.validate()?;
        }
        let gpu = self.gpu_graph_enabled()
            && inputs.iter().all(|g| g.ligand.graph.elements.len() <= 1000);
        let shared = if gpu {
            Some(StaticGraphData::ligand_only(&complexes, self.gpu)?)
        } else {
            None
        };
        let owners: Vec<_> = (0..inputs.len())
            .flat_map(|i| std::iter::repeat_n(i, options.num_conformations))
            .collect();
        let poses = if let Some(initial) = initial {
            // Supplied prior samples avoid eigendecompositions and sampling
            // whose results would otherwise be overwritten.
            ensure!(
                initial.len() == owners.len(),
                "initial conformer count mismatch"
            );
            for (p, &owner) in initial.iter().zip(&owners) {
                ensure!(
                    p.len() == inputs[owner].ligand.graph.elements.len()
                        && p.iter().flatten().all(|v| v.is_finite()),
                    "invalid initial conformer"
                );
            }
            initial.to_vec()
        } else {
            let mut rng = StdRng::seed_from_u64(options.seed);
            let priors: Vec<_> = inputs
                .par_iter()
                .map(|g| HarmonicPrior::new(&g.ligand.graph))
                .collect();
            let mut poses = Vec::with_capacity(owners.len());
            for prior in &priors {
                for _ in 0..options.num_conformations {
                    poses.push(prior.sample_unconditioned(&mut rng));
                }
            }
            poses
        };
        let mut timings = Timings::default();
        let memory = self.total_device_memory().unwrap_or(16u64 << 30) / 2;
        let mut limit = self.conf_pose_limit.load(Ordering::Relaxed).min(65535);
        let mut results: Vec<Vec<Vec<Point>>> = vec![vec![]; inputs.len()];
        let mut offset = 0;
        while offset < poses.len() {
            let mut end = offset;
            let mut atoms = 0;
            let mut bytes = 0u64;
            while end < poses.len() && end - offset < limit {
                let n = poses[end].len();
                let cost = (n as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(if self.pure { 2048 } else { 8192 });
                if end > offset
                    && (atoms + n > options.atom_budget || bytes.saturating_add(cost) > memory)
                {
                    break;
                }
                atoms += n;
                bytes = bytes.saturating_add(cost);
                end += 1;
            }
            let coords = self.conformer_chunk(
                &complexes,
                shared.clone(),
                &owners[offset..end],
                &poses[offset..end],
                options,
                0,
                &mut limit,
                &mut timings,
            )?;
            for (&owner, coords) in owners[offset..end].iter().zip(coords) {
                results[owner].push(coords);
            }
            offset = end;
        }
        timings.conformation_oom_retries = timings.oom_retries;
        timings.conformation_seconds = start.elapsed().as_secs_f64();
        Ok((results, timings))
    }
    fn conformer_chunk(
        &self,
        complexes: &[PreparedComplex],
        shared: Option<Arc<StaticGraphData>>,
        owners: &[usize],
        initial: &[Vec<Point>],
        options: &ConformerOptions,
        start_step: usize,
        limit: &mut usize,
        timings: &mut Timings,
    ) -> Result<Vec<Vec<Point>>> {
        let n: usize = initial.iter().map(Vec::len).sum();
        let mut positions = Tensor::<2>::from_data(
            burn::tensor::TensorData::new(
                initial
                    .iter()
                    .flat_map(|p| p.iter().flatten().copied())
                    .collect::<Vec<_>>(),
                [n, 3],
            ),
            (&self.device, DType::F32),
        );
        check(&positions)?;
        let mut plan = None;
        for step in start_step..options.steps {
            let attempt = (|| -> Result<Tensor<2>> {
                let gt = Instant::now();
                let graph = if let Some(shared) = shared.as_ref() {
                    if plan.is_none() {
                        plan = Some(GpuDockingGraph::new(shared.clone(), owners, &self.device)?);
                    }
                    plan.as_mut()
                        .unwrap()
                        .build_tensor(positions.clone(), 8.0, 999)?
                } else {
                    let p = points(positions.clone())?;
                    let mut offset = 0;
                    let gs: Vec<_> = owners
                        .iter()
                        .zip(initial)
                        .map(|(&owner, old)| {
                            let g = graph::conformation(
                                &complexes[owner].ligand.graph,
                                &p[offset..offset + old.len()],
                                8.0,
                            );
                            offset += old.len();
                            g
                        })
                        .collect();
                    GpuGraph::upload_mode(&Graph::batch(&gs), &self.device, self.pure)
                };
                timings.graph_seconds += gt.elapsed().as_secs_f64();
                timings.max_batch_nodes = timings.max_batch_nodes.max(graph.nodes);
                timings.max_batch_edges = timings.max_batch_edges.max(graph.src.dims()[0]);
                let mt = Instant::now();
                let t = time(step, options.steps);
                let dt = time(step + 1, options.steps) - t;
                let velocity = self.joint.conformation_gpu(graph, t)?;
                let next = integrate(
                    positions.clone(),
                    velocity,
                    if t < 0.8 {
                        dt / (1.0 - t) * options.temperature
                    } else {
                        1.0
                    },
                );
                check(&next)?;
                timings.model_seconds += mt.elapsed().as_secs_f64();
                Ok(next)
            })();
            match attempt {
                Ok(next) => positions = next,
                Err(error) => {
                    drop(plan.take());
                    self.recover_allocation(
                        error,
                        owners.len(),
                        limit,
                        timings,
                        &self.conf_pose_limit,
                    )?;
                    let current = points(positions)?;
                    let mut split = Vec::with_capacity(owners.len());
                    let mut offset = 0;
                    for old in initial {
                        split.push(current[offset..offset + old.len()].to_vec());
                        offset += old.len();
                    }
                    let mut result = vec![];
                    let mut offset = 0;
                    while offset < owners.len() {
                        let end = (offset + *limit).min(owners.len());
                        result.extend(self.conformer_chunk(
                            complexes,
                            shared.clone(),
                            &owners[offset..end],
                            &split[offset..end],
                            options,
                            step,
                            limit,
                            timings,
                        )?);
                        offset = end;
                    }
                    return Ok(result);
                }
            }
        }
        let coordinates = points(positions)?;
        ensure!(
            coordinates.iter().flatten().all(|v| v.is_finite()),
            "nonfinite free conformer coordinates"
        );
        let mut results = Vec::with_capacity(owners.len());
        let mut offset = 0;
        for p in initial {
            results.push(coordinates[offset..offset + p.len()].to_vec());
            offset += p.len();
        }
        Ok(results)
    }
}
