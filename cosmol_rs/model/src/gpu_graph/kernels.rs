use cubecl::prelude::Tensor as KT;
use cubecl::prelude::*;
use half::f16;
pub const META: usize = 10;
#[cube]
fn field(m: &KT<i32>, p: usize, #[comptime] k: usize) -> usize {
    m[p * META + k] as usize
}
#[cube]
fn near(a: &KT<f32>, ai: usize, b: &KT<f32>, bi: usize, r2: f32) -> bool {
    let dx = a[ai * 3] - b[bi * 3];
    let dy = a[ai * 3 + 1] - b[bi * 3 + 1];
    let dz = a[ai * 3 + 2] - b[bi * 3 + 2];
    // LLVM enables FMA contraction on CUDA. Explicit round-to-nearest steps
    // preserve the CPU cutoff predicate, including points one ULP from the sphere.
    rounded_add(
        rounded_add(rounded_mul(dx, dx), rounded_mul(dy, dy)),
        rounded_mul(dz, dz),
    ) < r2
}
#[cube]
fn rounded_mul(a: f32, b: f32) -> f32 {
    fma(a, b, 0.0f32)
}
#[cube]
fn rounded_add(a: f32, b: f32) -> f32 {
    fma(1.0f32, a, b)
}
#[cube]
fn prefix(v: i32, work: &mut [i32]) -> (i32, i32) {
    let lane = UNIT_POS_PLANE as usize;
    let warp = UNIT_POS as usize / 32;
    let scan = plane_inclusive_sum(v);
    if lane == 31 {
        work[warp] = scan;
    }
    sync_cube();
    let mut before = 0i32;
    let mut total = 0i32;
    for w in 0..8 {
        let x = work[w];
        if w < warp {
            before += x;
        }
        total += x;
    }
    sync_cube();
    (scan + before, total)
}
#[cube(launch_unchecked)]
pub fn hits(meta: &KT<i32>, positions: &KT<f32>, protein: &KT<f32>, out: &mut [i32], r2: f32) {
    let pose = CUBE_POS_Y as usize;
    let p = CUBE_POS_X as usize * 256 + UNIT_POS as usize;
    let l = field(meta, pose, 1usize);
    let np = field(meta, pose, 3usize);
    if p < np {
        let lo = field(meta, pose, 0usize);
        let po = field(meta, pose, 2usize);
        let ho = field(meta, pose, 4usize);
        for i in 0..l {
            out[ho + i * np + p] = i32::cast_from(near(positions, lo + i, protein, po + p, r2));
        }
    }
}
#[cube(launch_unchecked)]
pub fn limit_hits(meta: &KT<i32>, query_pose: &KT<i32>, hits: &mut [i32], cap: i32) {
    let q = CUBE_POS_X as usize;
    let pose = query_pose[q] as usize;
    let local = q - field(meta, pose, 0usize);
    let np = field(meta, pose, 3usize);
    let ho = field(meta, pose, 4usize) + local * np;
    let mut work = Shared::<[i32]>::new_aligned_slice(8usize, 32usize);
    let mut carry = 0i32;
    for tile in 0..(np + 255) / 256 {
        let p = tile * 256 + UNIT_POS as usize;
        let mut v = 0i32;
        if p < np {
            v = hits[ho + p];
        }
        let (rank, total) = prefix(v, &mut work);
        if p < np && v != 0 && carry + rank > cap {
            hits[ho + p] = 0;
        }
        carry += total;
    }
}
#[cube(launch_unchecked)]
pub fn select(meta: &KT<i32>, hits: &KT<i32>, map: &mut [i32], counts: &mut [i32]) {
    let pose = CUBE_POS_X as usize;
    let l = field(meta, pose, 1usize);
    let np = field(meta, pose, 3usize);
    let ho = field(meta, pose, 4usize);
    let mo = field(meta, pose, 5usize);
    let mut work = Shared::<[i32]>::new_aligned_slice(8usize, 32usize);
    let mut carry = 0i32;
    for tile in 0..(np + 255) / 256 {
        let p = tile * 256 + UNIT_POS as usize;
        let mut v = 0i32;
        if p < np {
            for i in 0..l {
                if hits[ho + i * np + p] != 0 {
                    v = 1;
                }
            }
        }
        let (rank, total) = prefix(v, &mut work);
        if p < np {
            let mut value = i32::new(-1);
            if v != 0 {
                value = l as i32 + carry + rank - 1;
            }
            map[mo + p] = value;
        }
        carry += total;
    }
    if UNIT_POS == 0 {
        counts[pose] = l as i32 + carry;
    }
}
#[cube(launch_unchecked)]
pub fn ligand_degrees(
    meta: &KT<i32>,
    query_pose: &KT<i32>,
    positions: &KT<f32>,
    hits: &KT<i32>,
    bonds: &KT<i32>,
    degrees: &mut [i32],
    r2: f32,
) {
    let q = CUBE_POS_X as usize;
    let pose = query_pose[q] as usize;
    let lo = field(meta, pose, 0usize);
    let d = q - lo;
    let l = field(meta, pose, 1usize);
    let np = field(meta, pose, 3usize);
    let mut count = 0i32;
    for tile in 0..(l + 255) / 256 {
        let s = tile * 256 + UNIT_POS as usize;
        if s < l {
            let chem = bonds[field(meta, pose, 8usize) + d * l + s];
            if chem >= 0 || (s != d && near(positions, lo + s, positions, q, r2)) {
                count += 1;
            }
        }
    }
    for tile in 0..(np + 255) / 256 {
        let p = tile * 256 + UNIT_POS as usize;
        if p < np {
            count += hits[field(meta, pose, 4usize) + d * np + p];
        }
    }
    let mut work = Shared::<[i32]>::new_aligned_slice(8usize, 32usize);
    let (_, total) = prefix(count, &mut work);
    if UNIT_POS == 0 {
        degrees[field(meta, pose, 6usize) + d] = total;
    }
}
#[cube(launch_unchecked)]
pub fn protein_degrees(
    meta: &KT<i32>,
    hits: &KT<i32>,
    map: &KT<i32>,
    pbptr: &KT<i32>,
    pbsrc: &KT<i32>,
    degrees: &mut [i32],
) {
    let pose = CUBE_POS_Y as usize;
    let j = CUBE_POS_X as usize * 256 + UNIT_POS as usize;
    let np = field(meta, pose, 3usize);
    if j < np {
        let mo = field(meta, pose, 5usize);
        let local = map[mo + j];
        if local >= 0 {
            let mut count = 0i32;
            for i in 0..field(meta, pose, 1usize) {
                count += hits[field(meta, pose, 4usize) + i * np + j];
            }
            let p = field(meta, pose, 2usize) + j;
            for e in pbptr[p] as usize..pbptr[p + 1] as usize {
                if map[mo + pbsrc[e] as usize] >= 0 {
                    count += 1;
                }
            }
            degrees[field(meta, pose, 6usize) + local as usize] = count;
        }
    }
}
#[cube(launch_unchecked)]
pub fn row_prefix(
    meta: &KT<i32>,
    degrees: &KT<i32>,
    counts: &KT<i32>,
    rowptr: &mut [i32],
    edge_counts: &mut [i32],
) {
    let pose = CUBE_POS_X as usize;
    let n = counts[pose] as usize;
    let ro = field(meta, pose, 6usize);
    let mut carry = 0i32;
    let mut work = Shared::<[i32]>::new_aligned_slice(8usize, 32usize);
    for tile in 0..(n + 255) / 256 {
        let i = tile * 256 + UNIT_POS as usize;
        let mut v = 0i32;
        if i < n {
            v = degrees[ro + i];
        }
        let (rank, total) = prefix(v, &mut work);
        if i < n {
            rowptr[ro + i] = carry + rank - v;
        }
        carry += total;
    }
    if UNIT_POS == 0 {
        rowptr[ro + n] = carry;
        edge_counts[pose] = carry;
    }
}
#[cube(launch_unchecked)]
pub fn batch_prefix(
    counts: &KT<i32>,
    edge_counts: &KT<i32>,
    offsets: &mut [i32],
    totals: &mut [i32],
    #[comptime] poses: usize,
) {
    if UNIT_POS == 0 {
        let mut n = 0i32;
        let mut e = 0i32;
        for p in 0..poses {
            offsets[p * 2] = n;
            offsets[p * 2 + 1] = e;
            n += counts[p];
            e += edge_counts[p];
        }
        totals[0] = n;
        totals[1] = e;
    }
}
#[cube(launch_unchecked)]
pub fn nodes(
    meta: &KT<i32>,
    positions: &KT<f32>,
    protein: &KT<f32>,
    map: &KT<i32>,
    offsets: &KT<i32>,
    rowptr: &KT<i32>,
    counts: &KT<i32>,
    le: &KT<i32>,
    lc: &KT<i32>,
    pe: &KT<i32>,
    elements: &mut [i32],
    chiral: &mut [i32],
    mask: &mut [i32],
    global_ptr: &mut [i32],
    ligand: &mut [i32],
    node_pos: &mut [f32],
    node_pose: &mut [i32],
    original: &mut [i32],
) {
    let pose = CUBE_POS_Y as usize;
    let k = CUBE_POS_X as usize * 256 + UNIT_POS as usize;
    let l = field(meta, pose, 1usize);
    let np = field(meta, pose, 3usize);
    let mut local = i32::new(-1);
    let mut pos = 0usize;
    let mut elem = 0i32;
    let mut chir = 0i32;
    let mut lig = 0i32;
    let mut orig = 0i32;
    if k < l {
        local = k as i32;
        pos = field(meta, pose, 0usize) + k;
        elem = le[field(meta, pose, 7usize) + k];
        chir = lc[field(meta, pose, 7usize) + k];
        lig = 1;
        orig = -(k as i32) - 1;
    } else if k < l + np {
        local = map[field(meta, pose, 5usize) + k - l];
        pos = field(meta, pose, 2usize) + k - l;
        elem = pe[pos];
        orig = (k - l) as i32;
    }
    if local >= 0 {
        let n = offsets[pose * 2] as usize + local as usize;
        elements[n] = elem;
        chiral[n] = chir;
        mask[n] = lig;
        node_pose[n] = pose as i32;
        original[n] = orig;
        global_ptr[n] = offsets[pose * 2 + 1] + rowptr[field(meta, pose, 6usize) + local as usize];
        if pose + 1 == CUBE_COUNT_Y as usize && local + 1 == counts[pose] {
            global_ptr[n + 1] =
                offsets[pose * 2 + 1] + rowptr[field(meta, pose, 6usize) + local as usize + 1];
        }
        if lig != 0 {
            ligand[pos] = n as i32;
        }
        for axis in 0..3 {
            let value = if lig != 0 {
                positions[pos * 3 + axis]
            } else {
                protein[pos * 3 + axis]
            };
            node_pos[n * 3 + axis] = value;
        }
    }
}
#[cube]
fn edge(
    at: usize,
    s: usize,
    d: usize,
    kind: i32,
    chir: i32,
    node_pos: &KT<f32>,
    src: &mut [i32],
    dst: &mut [i32],
    types: &mut [i32],
    chiral: &mut [i32],
    vectors: &mut [f16],
) {
    src[at] = s as i32;
    dst[at] = d as i32;
    types[at] = kind;
    chiral[at] = chir;
    for a in 0..3 {
        vectors[at * 3 + a] = f16::cast_from(node_pos[s * 3 + a] - node_pos[d * 3 + a]);
    }
}
#[cube(launch_unchecked)]
pub fn ligand_edges(
    meta: &KT<i32>,
    query_pose: &KT<i32>,
    positions: &KT<f32>,
    hits: &KT<i32>,
    map: &KT<i32>,
    offsets: &KT<i32>,
    rowptr: &KT<i32>,
    bonds: &KT<i32>,
    centers: &KT<i32>,
    node_pos: &KT<f32>,
    src: &mut [i32],
    dst: &mut [i32],
    types: &mut [i32],
    chiral: &mut [i32],
    vectors: &mut [f16],
    r2: f32,
) {
    let q = CUBE_POS_X as usize;
    let pose = query_pose[q] as usize;
    let lo = field(meta, pose, 0usize);
    let d = q - lo;
    let l = field(meta, pose, 1usize);
    let np = field(meta, pose, 3usize);
    let nb = offsets[pose * 2] as usize;
    let mut carry = offsets[pose * 2 + 1] + rowptr[field(meta, pose, 6usize) + d];
    let mut work = Shared::<[i32]>::new_aligned_slice(8usize, 32usize);
    for tile in 0..(l + 255) / 256 {
        let s = tile * 256 + UNIT_POS as usize;
        let mut present = 0i32;
        let mut kind = 22i32;
        let mut chir = 0i32;
        if s < l {
            let chem = bonds[field(meta, pose, 8usize) + d * l + s];
            if chem >= 0 {
                present = 1;
                kind = chem;
            } else if s != d && near(positions, lo + s, positions, q, r2) {
                present = 1;
            }
            for k in 0..3 {
                if chir == 0 && centers[field(meta, pose, 9usize) + d * 3 + k] == s as i32 {
                    chir = k as i32 + 1;
                }
            }
        }
        let (rank, total) = prefix(present, &mut work);
        if present != 0 {
            edge(
                (carry + rank - 1) as usize,
                nb + s,
                nb + d,
                kind,
                chir,
                node_pos,
                src,
                dst,
                types,
                chiral,
                vectors,
            );
        }
        carry += total;
    }
    for tile in 0..(np + 255) / 256 {
        let p = tile * 256 + UNIT_POS as usize;
        let mut present = 0i32;
        if p < np {
            present = hits[field(meta, pose, 4usize) + d * np + p];
        }
        let (rank, total) = prefix(present, &mut work);
        if present != 0 {
            edge(
                (carry + rank - 1) as usize,
                nb + map[field(meta, pose, 5usize) + p] as usize,
                nb + d,
                22i32,
                0i32,
                node_pos,
                src,
                dst,
                types,
                chiral,
                vectors,
            );
        }
        carry += total;
    }
}
#[cube(launch_unchecked)]
pub fn protein_edges(
    meta: &KT<i32>,
    hits: &KT<i32>,
    map: &KT<i32>,
    offsets: &KT<i32>,
    rowptr: &KT<i32>,
    pbptr: &KT<i32>,
    pbsrc: &KT<i32>,
    pbkind: &KT<i32>,
    node_pos: &KT<f32>,
    node_pose: &KT<i32>,
    original: &KT<i32>,
    totals: &KT<i32>,
    src: &mut [i32],
    dst: &mut [i32],
    types: &mut [i32],
    chiral: &mut [i32],
    vectors: &mut [f16],
) {
    let nodes = totals[0] as usize;
    let node = ABSOLUTE_POS as usize / 32;
    let lane = UNIT_POS_PLANE as usize;
    if node < nodes && original[node] >= 0 {
        let j = original[node] as usize;
        let pose = node_pose[node] as usize;
        let l = field(meta, pose, 1usize);
        let np = field(meta, pose, 3usize);
        let mo = field(meta, pose, 5usize);
        let nb = offsets[pose * 2] as usize;
        let mut carry =
            offsets[pose * 2 + 1] + rowptr[field(meta, pose, 6usize) + map[mo + j] as usize];
        for tile in 0..(l + 31) / 32 {
            let i = tile * 32 + lane;
            let mut present = 0i32;
            if i < l {
                present = hits[field(meta, pose, 4usize) + i * np + j];
            }
            let rank = plane_inclusive_sum(present);
            let total = plane_sum(present);
            if present != 0 {
                edge(
                    (carry + rank - 1) as usize,
                    nb + i,
                    node,
                    22i32,
                    0i32,
                    node_pos,
                    src,
                    dst,
                    types,
                    chiral,
                    vectors,
                );
            }
            carry += total;
        }
        let p = field(meta, pose, 2usize) + j;
        let begin = pbptr[p] as usize;
        let end = pbptr[p + 1] as usize;
        for tile in 0..(end - begin + 31) / 32 {
            let e = begin + tile * 32 + lane;
            let mut present = 0i32;
            let mut s = 0usize;
            let mut kind = 0i32;
            if e < end {
                let mapped = map[mo + pbsrc[e] as usize];
                if mapped >= 0 {
                    present = 1;
                    s = nb + mapped as usize;
                    kind = pbkind[e];
                }
            }
            let rank = plane_inclusive_sum(present);
            let total = plane_sum(present);
            if present != 0 {
                edge(
                    (carry + rank - 1) as usize,
                    s,
                    node,
                    kind,
                    0i32,
                    node_pos,
                    src,
                    dst,
                    types,
                    chiral,
                    vectors,
                );
            }
            carry += total;
        }
    }
}

/// Reconstruct from original FP32 node coordinates, never upcast rounded half vectors.
#[cube(launch_unchecked)]
pub fn full_precision_vectors(positions: &KT<f32>, src: &KT<i32>, dst: &KT<i32>, out: &mut [f32]) {
    let i = ABSOLUTE_POS as usize;
    if i < out.len() {
        let e = i / 3;
        let a = i % 3;
        out[i] = positions[src[e] as usize * 3 + a] - positions[dst[e] as usize * 3 + a];
    }
}
