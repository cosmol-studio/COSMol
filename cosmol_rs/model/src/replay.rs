//! Fixed-capacity device buffers and CUDA graph replay for complete docking forwards.
use crate::network::{DockOutput, GpuGraph, JointModel};
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{DispatchKindConversion, DispatchTensor},
    tensor::{Device, FloatDType, Int, Tensor},
};
use burn_cubecl::{Cube, CubeBackend, tensor::CubeTensor};
use cosmol_dock_utils::graph::Graph;
use cubecl::{bytes::Bytes, client::Graph as CapturedGraph};

fn float_raw<const D: usize>(x: Tensor<D>) -> CubeTensor {
    let t = <DispatchTensor as DispatchKindConversion<Cube>>::try_into_backend(x.into_dispatch())
        .unwrap()
        .float();
    t.client.clone().resolve_tensor_float::<CubeBackend>(t)
}
fn int_raw(x: Tensor<1, Int>) -> CubeTensor {
    let t = <DispatchTensor as DispatchKindConversion<Cube>>::try_into_backend(x.into_dispatch())
        .unwrap()
        .int();
    t.client.clone().resolve_tensor_int::<CubeBackend>(t)
}
fn pack(o: DockOutput) -> Tensor<1> {
    Tensor::cat(
        vec![
            o.velocity.flatten::<1>(0, 1),
            o.axis.flatten::<1>(0, 1),
            o.theta.flatten::<1>(0, 1),
            o.shift.flatten::<1>(0, 1),
        ],
        0,
    )
}
pub struct DockReplay {
    graph: CapturedGraph,
    _inputs: GpuGraph,
    _time: Tensor<1>,
    inputs: Vec<CubeTensor>,
    time: CubeTensor,
    output: CubeTensor,
    pub nodes: usize,
    pub edges: usize,
    ligands: usize,
    groups: usize,
}
impl DockReplay {
    pub fn fits(&self, g: &Graph) -> bool {
        self.capacity_matches(g)
            && (self.nodes <= 1024 || g.elements.len() * 5 >= self.nodes * 4)
            && (self.edges <= 16384 || g.src.len() * 5 >= self.edges * 4)
    }
    fn capacity_matches(&self, g: &Graph) -> bool {
        g.elements.len() <= self.nodes
            && g.src.len() <= self.edges
            && g.ligand_indices.len() == self.ligands
            && g.ligand_ptr.len() - 1 == self.groups
    }
    pub fn new(model: &JointModel, g: &Graph, time: f32, device: &Device) -> Result<Self> {
        ensure!(
            model.is_pure_fp16(),
            "CUDA graph replay requires the FP16 model"
        );
        let nodes = (g.elements.len() + 16.max(g.elements.len() / 50)).next_multiple_of(64);
        let edges = (g.src.len() + 256.max(g.src.len() / 20)).next_multiple_of(256);
        let padded = pad(g, nodes, edges)?;
        let gg = GpuGraph::upload_mode(&padded, device, true);
        let time_value = if time > 0.8 { 1.0 } else { time };
        let t = Tensor::<1>::from_data([time_value], device).cast(FloatDType::F16);
        let inputs = vec![
            int_raw(gg.x.clone()),
            int_raw(gg.chirality.clone()),
            int_raw(gg.ligand_mask.clone()),
            int_raw(gg.src.clone()),
            int_raw(gg.dst.clone()),
            int_raw(gg.types.clone()),
            int_raw(gg.edge_chiral.clone()),
            float_raw(gg.vectors.clone()),
            int_raw(gg.ptr.clone()),
            int_raw(gg.ligand.clone()),
            int_raw(gg.ligand_ptr.clone()),
        ];
        let time_raw = float_raw(t.clone());
        let client = time_raw.client.clone();
        client.graph_prepare().context("prepare CUDA graph")?;
        let warm = float_raw(pack(model.dock_uploaded(gg.clone(), t.clone())));
        cubecl::future::block_on(client.sync()).context("CUDA graph warmup")?;
        drop(warm);
        client.start_capture().context("start CUDA graph")?;
        let output = float_raw(pack(model.dock_uploaded(gg.clone(), t.clone())));
        let graph = client.stop_capture().context("finish CUDA graph")?;
        Ok(Self {
            graph,
            _inputs: gg,
            _time: t,
            inputs,
            time: time_raw,
            output,
            nodes,
            edges,
            ligands: g.ligand_indices.len(),
            groups: g.ligand_ptr.len() - 1,
        })
    }
    pub fn run(&self, g: &Graph, time: f32) -> Result<Vec<f32>> {
        ensure!(self.capacity_matches(g), "CUDA graph capacity mismatch");
        let p = pad(g, self.nodes, self.edges)?;
        let client = &self.time.client;
        let arrays = [
            p.elements,
            p.chirality,
            p.ligand_mask,
            p.src,
            p.dst,
            p.kinds,
            p.edge_chiral,
            p.indptr,
            p.ligand_indices,
            p.ligand_ptr.iter().map(|&v| v as i32).collect(),
        ];
        for (i, v) in arrays.into_iter().enumerate() {
            let slot = if i < 7 { i } else { i + 1 };
            client.write(&self.inputs[slot].handle, Bytes::from_elems(v));
        }
        let tensor = &self.inputs[7];
        let strides = tensor.meta.strides();
        let mut vectors = vec![half::f16::ZERO; tensor.handle.size() as usize / 2];
        for (i, v) in p.vectors.iter().enumerate() {
            for axis in 0..3 {
                vectors[i * strides[0] + axis * strides[1]] = half::f16::from_f32(v[axis]);
            }
        }
        client.write(&self.inputs[7].handle, Bytes::from_elems(vectors));
        client.write(
            &self.time.handle,
            Bytes::from_elems(vec![half::f16::from_f32(if time > 0.8 {
                1.0
            } else {
                time
            })]),
        );
        // Capture owns the touched device pages. Inputs/outputs remain live here,
        // and writes, replay and read all use the same logical stream.
        unsafe {
            self.graph.replay().context("CUDA graph replay")?;
        }
        let data = client
            .read_one(self.output.handle.clone())
            .context("CUDA graph readback")?;
        Ok(data
            .chunks_exact(2)
            .take(self.output.meta.shape().num_elements())
            .map(|b| half::f16::from_bits(u16::from_ne_bytes([b[0], b[1]])).to_f32())
            .collect())
    }
    #[cfg(feature = "validation")]
    pub fn reference(&self, model: &JointModel, g: &Graph, time: f32) -> Result<Vec<f32>> {
        let padded = pad(g, self.nodes, self.edges)?;
        Ok(crate::network::download(pack(model.dock(&padded, time))))
    }
}
fn pad(g: &Graph, n: usize, e: usize) -> Result<Graph> {
    ensure!(
        n > g.elements.len() && e >= g.src.len(),
        "invalid CUDA graph padding"
    );
    let mut p = g.clone();
    let original = p.elements.len();
    let extra = e - p.src.len();
    let dummy = n - original;
    p.elements.resize(n, 0);
    p.positions.resize(n, [0.0; 3]);
    p.chirality.resize(n, 0);
    p.ligand_mask.resize(n, 0);
    for i in 0..dummy {
        let node = original + i;
        let degree = extra / dummy + usize::from(i < extra % dummy);
        for _ in 0..degree {
            p.src.push(node as i32);
            p.dst.push(node as i32);
            p.kinds.push(0);
            p.edge_chiral.push(0);
            p.vectors.push([1000.0, 0.0, 0.0]);
        }
        p.indptr.push(p.src.len() as i32);
    }
    Ok(p)
}
