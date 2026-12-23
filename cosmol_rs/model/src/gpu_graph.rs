//! Exact destination-sorted docking CSR built on CUDA. Static chemistry is uploaded
//! once, coordinates each build; only two counts return to the host for Burn shapes.
mod kernels;
use crate::network::GpuGraph;
use anyhow::{Context, Result, ensure};
use burn::{
    backend::{
        Backend, Dispatch, DispatchKindConversion, DispatchTensor, backend_extension,
        tensor::{FloatTensor, IntTensor},
    },
    tensor::{DType, Device, Int, Shape, Tensor},
};
use burn_cubecl::{Cube, CubeBackend, tensor::CubeTensor};
use cosmol_dock_utils::{Point, PreparedDocking, PreparedLigand, PreparedProtein, UnboundLigand};
use cubecl::{bytes::Bytes, prelude::*};
use std::{collections::HashMap, sync::Arc};
fn raw_int(x: Tensor<1, Int>) -> CubeTensor {
    let t = <DispatchTensor as DispatchKindConversion<Cube>>::try_into_backend(x.into_dispatch())
        .unwrap()
        .int();
    t.client.clone().resolve_tensor_int::<CubeBackend>(t)
}
fn raw_float(x: Tensor<1>) -> CubeTensor {
    let t = <DispatchTensor as DispatchKindConversion<Cube>>::try_into_backend(x.into_dispatch())
        .unwrap()
        .float();
    t.client.clone().resolve_tensor_float::<CubeBackend>(t)
}
fn empty(client: &Client, device: &cubecl::Device, n: usize, dtype: DType) -> CubeTensor {
    let h = client.empty(n.max(1) * dtype.size());
    CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([n.max(1)]),
        h,
        dtype,
    )
}
fn int_data(client: &Client, device: &cubecl::Device, mut v: Vec<i32>) -> CubeTensor {
    if v.is_empty() {
        v.push(0);
    }
    let n = v.len();
    let h = client.create(Bytes::from_elems(v));
    CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([n]),
        h,
        DType::I32,
    )
}
fn float_data(client: &Client, device: &cubecl::Device, mut v: Vec<f32>) -> CubeTensor {
    if v.is_empty() {
        v.push(0.0);
    }
    let n = v.len();
    let h = client.create(Bytes::from_elems(v));
    CubeTensor::new_contiguous(
        client.clone(),
        device.clone(),
        Shape::new([n]),
        h,
        DType::F32,
    )
}
#[backend_extension(Cube, Fusion)]
trait PrefixView: Backend {
    #[fusion(dtype=x,shape=Shape::new([*len]))]
    fn int_prefix(x: IntTensor<Self>, len: usize) -> IntTensor<Self>;
    #[fusion(dtype=x,shape=Shape::new([*rows,3]))]
    fn vector_prefix(x: FloatTensor<Self>, rows: usize) -> FloatTensor<Self>;
}
impl PrefixView for CubeBackend {
    fn int_prefix(x: CubeTensor, len: usize) -> CubeTensor {
        CubeTensor::new_contiguous(x.client, x.device, Shape::new([len]), x.handle, x.dtype)
    }
    fn vector_prefix(x: CubeTensor, rows: usize) -> CubeTensor {
        CubeTensor::new_contiguous(x.client, x.device, Shape::new([rows, 3]), x.handle, x.dtype)
    }
}
struct IntBuffer {
    tensor: Tensor<1, Int>,
    raw: CubeTensor,
}
impl IntBuffer {
    fn new(n: usize, device: &Device) -> Self {
        let tensor = Tensor::<1, Int>::empty([n.max(1)], (device, DType::I32));
        let raw = raw_int(tensor.clone());
        Self { tensor, raw }
    }
    fn view(&self, len: usize) -> Tensor<1, Int> {
        Tensor::from_dispatch(<Dispatch as PrefixView>::int_prefix(
            self.tensor.clone().into_dispatch(),
            len,
        ))
    }
}
struct VectorBuffer {
    tensor: Tensor<1>,
    raw: CubeTensor,
}
impl VectorBuffer {
    fn new(n: usize, device: &Device, dtype: DType) -> Self {
        let tensor = Tensor::<1>::empty([n.max(1) * 3], (device, dtype));
        let raw = raw_float(tensor.clone());
        Self { tensor, raw }
    }
    fn view(&self, n: usize) -> Tensor<2> {
        Tensor::from_dispatch(<Dispatch as PrefixView>::vector_prefix(
            self.tensor.clone().into_dispatch(),
            n,
        ))
    }
}
#[derive(Clone)]
struct ComplexInfo {
    l: usize,
    p: usize,
    po: usize,
    lf: usize,
    lb: usize,
    lc: usize,
    protein_edges: usize,
}
pub struct StaticGraphData {
    client: Client,
    device: cubecl::Device,
    info: Vec<ComplexInfo>,
    protein: CubeTensor,
    pe: CubeTensor,
    le: CubeTensor,
    lc: CubeTensor,
    lb: CubeTensor,
    centers: CubeTensor,
    pbptr: CubeTensor,
    pbsrc: CubeTensor,
    pbkind: CubeTensor,
}
/// CPU batch in input order. Each distinct protein and ligand is packed once.
pub struct DockingBatch {
    samples: Vec<PreparedDocking>,
    graph: HostGraph,
}

/// A batch resident on the GPU that claimed it.
pub struct DeviceBatch {
    samples: Vec<PreparedDocking>,
    pub(crate) gpu: usize,
    graph: Arc<StaticGraphData>,
}
impl DockingBatch {
    pub fn collate(samples: Vec<PreparedDocking>) -> Result<Self> {
        ensure!(!samples.is_empty(), "empty docking batch");
        let graph = HostGraph::collate(
            samples
                .iter()
                .map(|c| (c.ligand.as_ref(), Some(c.protein.as_ref()))),
        )?;
        Ok(Self { samples, graph })
    }
    pub fn into_device(self, gpu: usize) -> DeviceBatch {
        DeviceBatch {
            samples: self.samples,
            gpu,
            graph: self.graph.upload(gpu),
        }
    }
}
impl DeviceBatch {
    pub fn samples(&self) -> &[PreparedDocking] {
        &self.samples
    }
    pub fn graph(&self) -> &Arc<StaticGraphData> {
        &self.graph
    }
}
struct HostGraph {
    info: Vec<ComplexInfo>,
    pp: Vec<f32>,
    pe: Vec<i32>,
    le: Vec<i32>,
    lc: Vec<i32>,
    lb: Vec<i32>,
    centers: Vec<i32>,
    pbptr: Vec<i32>,
    pbsrc: Vec<i32>,
    pbkind: Vec<i32>,
}
impl HostGraph {
    fn collate<'a>(
        inputs: impl Iterator<Item = (&'a PreparedLigand, Option<&'a PreparedProtein>)>,
    ) -> Result<Self> {
        let (mut pp, mut pe, mut le, mut lc, mut lb, mut centers) =
            (vec![], vec![], vec![], vec![], vec![], vec![]);
        let (mut pbptr, mut pbsrc, mut pbkind) = (vec![0i32], vec![], vec![]);
        let mut proteins = HashMap::new();
        let mut ligands = HashMap::new();
        let mut info = vec![];
        for (ligand, protein) in inputs {
            let (po, p, protein_edges) = if let Some(protein) = protein {
                let pk = std::ptr::from_ref(protein);
                if let Some(&info) = proteins.get(&pk) {
                    info
                } else {
                    let g = &protein.nodes().graph;
                    let po = pe.len();
                    let p = g.elements.len();
                    pp.extend_from_slice(g.positions.as_flattened());
                    pe.extend_from_slice(&g.elements);
                    // Row offsets span the batch, but source indices stay protein-local.
                    let csr = protein.bonds();
                    let base = i32::try_from(pbsrc.len())?;
                    ensure!(
                        csr.rows.src.len() <= (i32::MAX - base) as usize,
                        "CSR index overflow"
                    );
                    pbptr.extend(csr.rows.ptr[1..].iter().map(|&v| v + base));
                    pbsrc.extend_from_slice(&csr.rows.src);
                    pbkind.extend_from_slice(&csr.kinds);
                    let info = (po, p, csr.rows.src.len());
                    proteins.insert(pk, info);
                    info
                }
            } else {
                (0, 0, 0)
            };
            let lk = std::ptr::from_ref(ligand);
            let (l, lf, bo, co) = if let Some(&v) = ligands.get(&lk) {
                v
            } else {
                let g = &ligand.nodes().graph;
                let l = g.elements.len();

                let lf = le.len();
                let bo = lb.len();
                let co = centers.len();
                le.extend_from_slice(&g.elements);
                lc.extend_from_slice(&g.chirality);
                if protein.is_some() {
                    lb.extend_from_slice(ligand.bond_matrix());
                } else {
                    // Free conformers omit bonds of type 4.
                    lb.extend(
                        ligand
                            .bond_matrix()
                            .iter()
                            .map(|&k| if k == 4 { -1 } else { k }),
                    );
                }
                centers.extend_from_slice(ligand.center_neighbors());
                ligands.insert(lk, (l, lf, bo, co));
                (l, lf, bo, co)
            };
            info.push(ComplexInfo {
                l,
                p,
                po,
                lf,
                lb: bo,
                lc: co,
                protein_edges,
            });
        }
        ensure!(
            [
                pp.len(),
                pe.len(),
                le.len(),
                lc.len(),
                lb.len(),
                centers.len(),
                pbsrc.len()
            ]
            .iter()
            .all(|&n| n <= i32::MAX as usize),
            "GPU static graph exceeds i32 indexing"
        );

        Ok(Self {
            info,
            pp,
            pe,
            le,
            lc,
            lb,
            centers,
            pbptr,
            pbsrc,
            pbkind,
        })
    }
    fn upload(self, gpu: usize) -> Arc<StaticGraphData> {
        let Self {
            info,
            pp,
            pe,
            le,
            lc,
            lb,
            centers,
            pbptr,
            pbsrc,
            pbkind,
        } = self;
        let device = cubecl::Device::Cuda(cubecl::device::CudaDevice::new(gpu));
        let client = device.client();
        Arc::new(StaticGraphData {
            protein: float_data(&client, &device, pp),
            pe: int_data(&client, &device, pe),
            le: int_data(&client, &device, le),
            lc: int_data(&client, &device, lc),
            lb: int_data(&client, &device, lb),
            centers: int_data(&client, &device, centers),
            pbptr: int_data(&client, &device, pbptr),
            pbsrc: int_data(&client, &device, pbsrc),
            pbkind: int_data(&client, &device, pbkind),
            client,
            device,
            info,
        })
    }
}

impl StaticGraphData {
    pub fn ligand_only(inputs: &[UnboundLigand], gpu: usize) -> Result<Arc<Self>> {
        Ok(HostGraph::collate(inputs.iter().map(|c| (c.ligand.as_ref(), None)))?.upload(gpu))
    }
}
struct Layout {
    meta: Vec<i32>,
    qp: Vec<i32>,
    ligand_offsets: Vec<usize>,
    nh: usize,
    nm: usize,
    nr: usize,
    nl: usize,
    max_p: usize,
    max_full_nodes: usize,
}
impl Layout {
    fn new(shared: &StaticGraphData, pose_complexes: &[usize]) -> Result<Self> {
        ensure!(
            !pose_complexes.is_empty() && pose_complexes.len() <= 65535,
            "GPU graph batch must contain 1..=65535 poses"
        );
        let (mut meta, mut qp, mut ligand_offsets) = (vec![], vec![], vec![0usize]);
        let (mut nh, mut nm, mut nr, mut nl) = (0usize, 0usize, 0usize, 0usize);
        let (mut max_p, mut max_full_nodes) = (0, 0);
        let mut edge_bound = 0usize;
        for (pose, &ci) in pose_complexes.iter().enumerate() {
            let i = shared
                .info
                .get(ci)
                .context("GPU graph complex index out of bounds")?;
            meta.extend([nl, i.l, i.po, i.p, nh, nm, nr, i.lf, i.lb, i.lc].map(|v| v as i32));
            qp.extend(std::iter::repeat_n(pose as i32, i.l));
            nl += i.l;
            ligand_offsets.push(nl);
            nh = nh
                .checked_add(i.l * i.p)
                .context("GPU hit workspace overflow")?;
            nm += i.p;
            nr += i.l + i.p + 1;
            max_p = max_p.max(i.p);
            max_full_nodes = max_full_nodes.max(i.l + i.p);
            edge_bound = edge_bound
                .checked_add(
                    i.l.checked_mul(i.p)
                        .and_then(|v| v.checked_mul(2))
                        .context("GPU graph edge bound overflow")?,
                )
                .and_then(|v| v.checked_add(i.l * i.l))
                .and_then(|v| v.checked_add(i.protein_edges))
                .context("GPU graph edge bound overflow")?;
        }
        ensure!(
            nh <= i32::MAX as usize && nr <= i32::MAX as usize && edge_bound <= i32::MAX as usize,
            "GPU graph exceeds int32 indexing"
        );
        Ok(Self {
            meta,
            qp,
            ligand_offsets,
            nh,
            nm,
            nr,
            nl,
            max_p,
            max_full_nodes,
        })
    }
}
fn grow_raw(x: &mut CubeTensor, n: usize, dtype: DType, c: &Client, d: &cubecl::Device) {
    if x.meta.shape().num_elements() < n {
        *x = empty(c, d, n, dtype);
    }
}
pub struct GpuDockingGraph {
    shared: Arc<StaticGraphData>,
    device: Device,
    meta: CubeTensor,
    query_pose: CubeTensor,
    positions: CubeTensor,
    hits: CubeTensor,
    map: CubeTensor,
    degrees: CubeTensor,
    rowptr: CubeTensor,
    counts: CubeTensor,
    edge_counts: CubeTensor,
    offsets: CubeTensor,
    totals: CubeTensor,
    node_pos: CubeTensor,
    node_pose: CubeTensor,
    original: CubeTensor,
    elements: IntBuffer,
    chiral: IntBuffer,
    mask: IntBuffer,
    ptr: IntBuffer,
    ligand: IntBuffer,
    src: IntBuffer,
    dst: IntBuffer,
    types: IntBuffer,
    edge_chiral: IntBuffer,
    vectors: VectorBuffer,
    ligand_ptr: Tensor<1, Int>,
    pub ligand_offsets: Vec<usize>,
    pose_complexes: Vec<usize>,
    poses: usize,
    max_p: usize,
    max_full_nodes: usize,
    node_cap: usize,
    edge_cap: usize,
}
impl GpuDockingGraph {
    pub fn new(
        shared: Arc<StaticGraphData>,
        pose_complexes: &[usize],
        device: &Device,
    ) -> Result<Self> {
        let Layout {
            meta,
            qp,
            ligand_offsets,
            nh,
            nm,
            nr,
            nl,
            max_p,
            max_full_nodes,
        } = Layout::new(&shared, pose_complexes)?;
        let c = &shared.client;
        let d = &shared.device;
        let poses = pose_complexes.len();
        Ok(Self {
            meta: int_data(c, d, meta),
            query_pose: int_data(c, d, qp),
            positions: empty(c, d, nl * 3, DType::F32),
            hits: empty(c, d, nh, DType::I32),
            map: empty(c, d, nm, DType::I32),
            degrees: empty(c, d, nr, DType::I32),
            rowptr: empty(c, d, nr, DType::I32),
            counts: if max_p == 0 {
                int_data(
                    c,
                    d,
                    pose_complexes
                        .iter()
                        .map(|&i| shared.info[i].l as i32)
                        .collect(),
                )
            } else {
                empty(c, d, poses, DType::I32)
            },
            edge_counts: empty(c, d, poses, DType::I32),
            offsets: empty(c, d, poses * 2, DType::I32),
            totals: empty(c, d, 2, DType::I32),
            node_pos: empty(c, d, 1, DType::F32),
            node_pose: empty(c, d, 1, DType::I32),
            original: empty(c, d, 1, DType::I32),
            elements: IntBuffer::new(1, device),
            chiral: IntBuffer::new(1, device),
            mask: IntBuffer::new(1, device),
            ptr: IntBuffer::new(2, device),
            ligand: IntBuffer::new(nl, device),
            src: IntBuffer::new(1, device),
            dst: IntBuffer::new(1, device),
            types: IntBuffer::new(1, device),
            edge_chiral: IntBuffer::new(1, device),
            vectors: VectorBuffer::new(1, device, DType::F16),
            ligand_ptr: crate::network::ints(
                ligand_offsets.iter().map(|&v| v as i32).collect(),
                device,
            ),
            ligand_offsets,
            pose_complexes: pose_complexes.to_vec(),
            poses,
            max_p,
            max_full_nodes,
            node_cap: 0,
            edge_cap: 0,
            shared,
            device: device.clone(),
        })
    }
    /// Reuse a bounded workspace for successive chunks, including heterogeneous
    /// layouts and a shorter final chunk. Only changed metadata is uploaded.
    pub fn reconfigure(&mut self, pose_complexes: &[usize]) -> Result<()> {
        if self.pose_complexes == pose_complexes {
            return Ok(());
        }
        let Layout {
            meta,
            qp,
            ligand_offsets,
            nh,
            nm,
            nr,
            nl,
            max_p,
            max_full_nodes,
        } = Layout::new(&self.shared, pose_complexes)?;
        let poses = pose_complexes.len();
        let c = &self.shared.client;
        let d = &self.shared.device;
        grow_raw(&mut self.meta, meta.len(), DType::I32, c, d);
        c.write(&self.meta.handle, Bytes::from_elems(meta));
        grow_raw(&mut self.query_pose, qp.len(), DType::I32, c, d);
        c.write(&self.query_pose.handle, Bytes::from_elems(qp));
        grow_raw(&mut self.positions, nl * 3, DType::F32, c, d);
        for (buffer, n) in [
            (&mut self.hits, nh),
            (&mut self.map, nm),
            (&mut self.degrees, nr),
            (&mut self.rowptr, nr),
            (&mut self.counts, poses),
            (&mut self.edge_counts, poses),
            (&mut self.offsets, poses * 2),
        ] {
            grow_raw(buffer, n, DType::I32, c, d);
        }
        if self.ligand.raw.meta.shape().num_elements() < nl {
            self.ligand = IntBuffer::new(nl, &self.device);
        }
        self.ligand_ptr = crate::network::ints(
            ligand_offsets.iter().map(|&v| v as i32).collect(),
            &self.device,
        );
        self.ligand_offsets = ligand_offsets;
        self.pose_complexes.clear();
        self.pose_complexes.extend_from_slice(pose_complexes);
        self.poses = poses;
        self.max_p = max_p;
        if max_p == 0 {
            c.write(
                &self.counts.handle,
                Bytes::from_elems(
                    self.ligand_offsets
                        .windows(2)
                        .map(|w| (w[1] - w[0]) as i32)
                        .collect::<Vec<_>>(),
                ),
            );
        }
        self.max_full_nodes = max_full_nodes;
        Ok(())
    }
    fn reserve(&mut self, n: usize, e: usize, dtype: DType) {
        if n > self.node_cap {
            self.node_cap = (n + n / 8 + 1).next_multiple_of(64);
            let cap = self.node_cap;
            self.elements = IntBuffer::new(cap, &self.device);
            self.chiral = IntBuffer::new(cap, &self.device);
            self.mask = IntBuffer::new(cap, &self.device);
            self.ptr = IntBuffer::new(cap + 1, &self.device);
            self.node_pos = empty(
                &self.shared.client,
                &self.shared.device,
                cap * 3,
                DType::F32,
            );
            self.node_pose = empty(&self.shared.client, &self.shared.device, cap, DType::I32);
            self.original = empty(&self.shared.client, &self.shared.device, cap, DType::I32);
        }
        if e > self.edge_cap || self.edge_cap == 0 {
            self.edge_cap = (e + e / 8 + 1).next_multiple_of(256);
            let cap = self.edge_cap;
            self.src = IntBuffer::new(cap, &self.device);
            self.dst = IntBuffer::new(cap, &self.device);
            self.types = IntBuffer::new(cap, &self.device);
            self.edge_chiral = IntBuffer::new(cap, &self.device);
        }
        if self.vectors.raw.dtype != dtype || self.vectors.tensor.dims()[0] < e * 3 {
            self.vectors = VectorBuffer::new(self.edge_cap, &self.device, dtype);
        }
    }
    /// Return views of reusable output buffers. Consume the graph on the same
    /// CUDA stream before the next build; a subsequent build overwrites its data.
    pub fn build<'a>(
        &mut self,
        poses: impl IntoIterator<Item = &'a [Point]>,
        cutoff: f32,
        cap: usize,
    ) -> Result<GpuGraph> {
        self.build_host::<half::f16>(poses, cutoff, cap)
    }
    pub fn build_fp32<'a>(
        &mut self,
        poses: impl IntoIterator<Item = &'a [Point]>,
        cutoff: f32,
        cap: usize,
    ) -> Result<GpuGraph> {
        self.build_host::<f32>(poses, cutoff, cap)
    }
    fn build_host<'a, F: Float + burn::tensor::Element>(
        &mut self,
        poses: impl IntoIterator<Item = &'a [Point]>,
        cutoff: f32,
        cap: usize,
    ) -> Result<GpuGraph> {
        ensure!(
            cutoff > 0.0 && cutoff.is_finite() && cap <= i32::MAX as usize,
            "invalid graph cutoff/cap"
        );
        let mut flat = Vec::with_capacity(*self.ligand_offsets.last().unwrap() * 3);
        let mut count = 0;
        for (i, p) in poses.into_iter().enumerate() {
            ensure!(
                i < self.poses && p.len() == self.ligand_offsets[i + 1] - self.ligand_offsets[i],
                "pose atom count mismatch"
            );
            ensure!(
                p.iter().flatten().all(|v| v.is_finite()),
                "nonfinite graph coordinates"
            );
            flat.extend_from_slice(p.as_flattened());
            count += 1;
        }
        ensure!(count == self.poses, "pose count mismatch");
        let c = self.shared.client.clone();
        c.write(&self.positions.handle, Bytes::from_elems(flat));
        self.build_current::<F>(cutoff, cap)
    }
    pub fn build_tensor<F: Float + burn::tensor::Element>(
        &mut self,
        positions: Tensor<2>,
        cutoff: f32,
        cap: usize,
    ) -> Result<GpuGraph> {
        ensure!(
            positions.dims() == [*self.ligand_offsets.last().unwrap(), 3]
                && positions.dtype() == DType::F32
                && positions.device() == self.device,
            "GPU graph position shape/dtype/device mismatch"
        );
        self.positions = raw_float(positions.reshape([*self.ligand_offsets.last().unwrap() * 3]));
        self.build_current::<F>(cutoff, cap)
    }
    fn build_current<F: Float + burn::tensor::Element>(
        &mut self,
        cutoff: f32,
        cap: usize,
    ) -> Result<GpuGraph> {
        ensure!(
            cutoff > 0.0 && cutoff.is_finite() && cap <= i32::MAX as usize,
            "invalid graph cutoff/cap"
        );
        let c = self.shared.client.clone();
        macro_rules! arg {
            ($x:expr) => {
                $x.clone().into_tensor_arg()
            };
        }
        macro_rules! out {
            ($x:expr) => {
                BufferArg::from_raw_parts($x.handle.clone(), $x.meta.shape().num_elements())
            };
        }
        let grid = CubeCount::Static(self.max_p.div_ceil(256).max(1) as u32, self.poses as u32, 1);
        let block = CubeDim::new_1d(256);
        let r2 = cutoff * cutoff;
        let nl = *self.ligand_offsets.last().unwrap();
        unsafe {
            if self.max_p > 0 {
                kernels::hits::launch_unchecked(
                    &c,
                    grid.clone(),
                    block,
                    arg!(self.meta),
                    arg!(self.positions),
                    arg!(self.shared.protein),
                    out!(self.hits),
                    r2,
                );
                if cap < self.max_p {
                    kernels::limit_hits::launch_unchecked(
                        &c,
                        CubeCount::Static(nl as u32, 1, 1),
                        block,
                        arg!(self.meta),
                        arg!(self.query_pose),
                        out!(self.hits),
                        cap as i32,
                    );
                }
                kernels::select::launch_unchecked(
                    &c,
                    CubeCount::Static(self.poses as u32, 1, 1),
                    block,
                    arg!(self.meta),
                    arg!(self.hits),
                    out!(self.map),
                    out!(self.counts),
                );
            }
            kernels::ligand_degrees::launch_unchecked(
                &c,
                CubeCount::Static(nl as u32, 1, 1),
                block,
                arg!(self.meta),
                arg!(self.query_pose),
                arg!(self.positions),
                arg!(self.hits),
                arg!(self.shared.lb),
                out!(self.degrees),
                r2,
            );
            if self.max_p > 0 {
                kernels::protein_degrees::launch_unchecked(
                    &c,
                    grid,
                    block,
                    arg!(self.meta),
                    arg!(self.hits),
                    arg!(self.map),
                    arg!(self.shared.pbptr),
                    arg!(self.shared.pbsrc),
                    out!(self.degrees),
                );
            }
            kernels::row_prefix::launch_unchecked(
                &c,
                CubeCount::Static(self.poses as u32, 1, 1),
                block,
                arg!(self.meta),
                arg!(self.degrees),
                arg!(self.counts),
                out!(self.rowptr),
                out!(self.edge_counts),
            );
            kernels::batch_prefix::launch_unchecked(
                &c,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                arg!(self.counts),
                arg!(self.edge_counts),
                out!(self.offsets),
                out!(self.totals),
                self.poses as u32,
            );
        }
        let bytes = c
            .read_one(self.totals.handle.clone())
            .context("GPU graph counts")?;
        let read = |i: usize| i32::from_ne_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let (n, e) = (read(0), read(1));
        ensure!(n >= 0 && e >= 0, "GPU graph count overflow");
        let (n, e) = (n as usize, e as usize);
        self.reserve(n, e, <F as burn::tensor::Element>::dtype());
        unsafe {
            kernels::nodes::launch_unchecked(
                &c,
                CubeCount::Static(
                    self.max_full_nodes.div_ceil(256) as u32,
                    self.poses as u32,
                    1,
                ),
                block,
                arg!(self.meta),
                arg!(self.positions),
                arg!(self.shared.protein),
                arg!(self.map),
                arg!(self.offsets),
                arg!(self.rowptr),
                arg!(self.counts),
                arg!(self.shared.le),
                arg!(self.shared.lc),
                arg!(self.shared.pe),
                out!(self.elements.raw),
                out!(self.chiral.raw),
                out!(self.mask.raw),
                out!(self.ptr.raw),
                out!(self.ligand.raw),
                out!(self.node_pos),
                out!(self.node_pose),
                out!(self.original),
            );
            kernels::ligand_edges::launch_unchecked::<F>(
                &c,
                CubeCount::Static(nl as u32, 1, 1),
                block,
                arg!(self.meta),
                arg!(self.query_pose),
                arg!(self.positions),
                arg!(self.hits),
                arg!(self.map),
                arg!(self.offsets),
                arg!(self.rowptr),
                arg!(self.shared.lb),
                arg!(self.shared.centers),
                arg!(self.node_pos),
                out!(self.src.raw),
                out!(self.dst.raw),
                out!(self.types.raw),
                out!(self.edge_chiral.raw),
                out!(self.vectors.raw),
                r2,
            );
            if self.max_p > 0 {
                kernels::protein_edges::launch_unchecked::<F>(
                    &c,
                    CubeCount::Static(n.div_ceil(4) as u32, 1, 1),
                    CubeDim::new_1d(128),
                    arg!(self.meta),
                    arg!(self.hits),
                    arg!(self.map),
                    arg!(self.offsets),
                    arg!(self.rowptr),
                    arg!(self.shared.pbptr),
                    arg!(self.shared.pbsrc),
                    arg!(self.shared.pbkind),
                    arg!(self.node_pos),
                    arg!(self.node_pose),
                    arg!(self.original),
                    arg!(self.totals),
                    out!(self.src.raw),
                    out!(self.dst.raw),
                    out!(self.types.raw),
                    out!(self.edge_chiral.raw),
                    out!(self.vectors.raw),
                );
            }
        }
        Ok(GpuGraph {
            x: self.elements.view(n),
            chirality: self.chiral.view(n),
            ligand_mask: self.mask.view(n),
            src: self.src.view(e),
            dst: self.dst.view(e),
            types: self.types.view(e),
            edge_chiral: self.edge_chiral.view(e),
            vectors: self.vectors.view(e),
            ptr: self.ptr.view(n + 1),
            ligand: self.ligand.view(nl),
            ligand_ptr: self.ligand_ptr.clone(),
            nodes: n,
            groups: self.poses,
        })
    }
}
