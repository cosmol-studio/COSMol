//! Python-compatible, compressed NumPy archives without Python or ndarray copies.
use crate::{Point, PreparedLigand, UnboundLigand};
use anyhow::{Result, ensure};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
};
use zip::{CompressionMethod, ZipWriter, write::SimpleFileOptions};
const FIELDS: &[&str] = &[
    "mol_id",
    "smiles",
    "atomic_numbers",
    "bond_index",
    "docking_coords",
    "ranker_scores",
    "free_heavy_coords",
    "free_coords",
    "free_atomic_numbers",
];
fn array(
    zip: &mut ZipWriter<BufWriter<File>>,
    name: &str,
    dtype: &str,
    shape: &[usize],
    write: impl FnOnce(&mut BufWriter<&mut ZipWriter<BufWriter<File>>>) -> Result<()>,
) -> Result<()> {
    zip.start_file(
        format!("{name}.npy"),
        SimpleFileOptions::default()
            .compression_method(CompressionMethod::Deflated)
            .compression_level(Some(3)),
    )?;
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let mut header = format!(
        "{{'descr': '{dtype}', 'fortran_order': False, 'shape': ({dims}{}), }}",
        if shape.len() == 1 { "," } else { "" }
    );
    let padding = (64 - (10 + header.len() + 1) % 64) % 64;
    header.extend(std::iter::repeat_n(' ', padding));
    header.push('\n');
    ensure!(header.len() <= u16::MAX as usize, "NPY header overflow");
    zip.write_all(b"\x93NUMPY\x01\x00")?;
    zip.write_all(&(header.len() as u16).to_le_bytes())?;
    zip.write_all(header.as_bytes())?;
    let mut writer = BufWriter::with_capacity(65536, zip);
    write(&mut writer)?;
    writer.flush()?;
    Ok(())
}
fn string(zip: &mut ZipWriter<BufWriter<File>>, name: &str, value: &str) -> Result<()> {
    array(
        zip,
        name,
        &format!("<U{}", value.chars().count().max(1)),
        &[],
        |w| {
            if value.is_empty() {
                w.write_all(&0u32.to_le_bytes())?;
            }
            for c in value.chars() {
                w.write_all(&(c as u32).to_le_bytes())?;
            }
            Ok(())
        },
    )
}
pub struct Archive<'a> {
    pub mol_id: &'a str,
    pub smiles: &'a str,
    pub docking: &'a PreparedLigand,
    pub docking_coords: &'a [Vec<Point>],
    pub scores: &'a [f32],
    pub free: &'a UnboundLigand,
    pub free_coords: &'a [Vec<Point>],
}
pub fn write(path: &Path, data: Archive<'_>) -> Result<()> {
    let n = data.docking.nodes().graph.elements.len();
    let nf = data.free.ligand.nodes().graph.elements.len();
    ensure!(
        data.docking_coords.len() == data.scores.len()
            && data.docking_coords.iter().all(|x| x.len() == n)
            && !data.free_coords.is_empty()
            && data.free_coords.iter().all(|x| x.len() == nf)
            && data.free.heavy_indices.len() == n
            && data.free.heavy_indices.iter().all(|&i| i < nf)
            && data
                .docking_coords
                .iter()
                .chain(data.free_coords)
                .flatten()
                .flatten()
                .all(|x| x.is_finite())
            && data.scores.iter().all(|x| x.is_finite()),
        "invalid conformation archive shape/values"
    );
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension("npz.tmp");
    let mut zip = ZipWriter::new(BufWriter::new(File::create(&temp)?));
    string(&mut zip, "mol_id", data.mol_id)?;
    string(&mut zip, "smiles", data.smiles)?;
    array(&mut zip, "atomic_numbers", "<i8", &[n], |w| {
        for &x in &data.docking.nodes().graph.elements {
            w.write_all(&(x as i64).to_le_bytes())?;
        }
        Ok(())
    })?;
    let bonds = data.docking.bonds();
    array(
        &mut zip,
        "bond_index",
        "<i8",
        &[2, bonds.rows.src.len()],
        |w| {
            for b in bonds.edges() {
                w.write_all(&(b.src as i64).to_le_bytes())?;
            }
            for b in bonds.edges() {
                w.write_all(&(b.dst as i64).to_le_bytes())?;
            }
            Ok(())
        },
    )?;
    array(
        &mut zip,
        "ranker_scores",
        "<f8",
        &[data.scores.len()],
        |w| {
            for &x in data.scores {
                w.write_all(&(x as f64).to_le_bytes())?;
            }
            Ok(())
        },
    )?;
    for (name, coords, atoms) in [
        ("docking_coords", data.docking_coords, n),
        ("free_coords", data.free_coords, nf),
    ] {
        array(&mut zip, name, "<f4", &[coords.len(), atoms, 3], |w| {
            for &x in coords.iter().flatten().flatten() {
                w.write_all(&x.to_le_bytes())?;
            }
            Ok(())
        })?;
    }
    array(
        &mut zip,
        "free_heavy_coords",
        "<f4",
        &[data.free_coords.len(), n, 3],
        |w| {
            for p in data.free_coords {
                for &i in &data.free.heavy_indices {
                    for &x in &p[i] {
                        w.write_all(&x.to_le_bytes())?;
                    }
                }
            }
            Ok(())
        },
    )?;
    array(&mut zip, "free_atomic_numbers", "<i8", &[nf], |w| {
        for &x in &data.free.ligand.nodes().graph.elements {
            w.write_all(&(x as i64).to_le_bytes())?;
        }
        Ok(())
    })?;
    let mut file = zip.finish()?;
    file.flush()?;
    drop(file);
    fs::rename(&temp, path)?;
    Ok(())
}
/// Central-directory validation is cheap and does not decompress large ensembles.
pub fn complete(path: &Path) -> bool {
    (|| -> Result<bool> {
        let mut zip = zip::ZipArchive::new(File::open(path)?)?;
        Ok(FIELDS
            .iter()
            .all(|name| zip.by_name(&format!("{name}.npy")).is_ok()))
    })()
    .unwrap_or(false)
}
