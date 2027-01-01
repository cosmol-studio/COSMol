use crate::*;
use anyhow::{Context, Result, ensure};
use cosmolkit::{BioStructure, Molecule, Protein as BioProtein};
use std::{
    fs,
    path::{Path, PathBuf},
};
const BONDS: &[&str] = &[
    "UNSPECIFIED",
    "SINGLE",
    "DOUBLE",
    "TRIPLE",
    "QUADRUPLE",
    "QUINTUPLE",
    "HEXTUPLE",
    "ONEANDAHALF",
    "TWOANDAHALF",
    "THREEANDAHALF",
    "FOURANDAHALF",
    "FIVEANDAHALF",
    "AROMATIC",
    "IONIC",
    "HYDROGEN",
    "THREECENTER",
    "DATIVEONE",
    "DATIVE",
    "DATIVEL",
    "DATIVER",
    "OTHER",
    "ZERO",
];

fn heavy_graph(mol: &Molecule, stereo: bool) -> Result<AtomGraph> {
    heavy_graph_mode(mol, stereo, true)
}
fn heavy_graph_mode(mol: &Molecule, stereo: bool, require_coords: bool) -> Result<AtomGraph> {
    atom_graph_mode(mol, stereo, require_coords, false)
}
fn atom_graph_mode(
    mol: &Molecule,
    stereo: bool,
    require_coords: bool,
    hydrogens: bool,
) -> Result<AtomGraph> {
    let elements = mol.atomic_numbers();
    let zeros;
    let coords = match mol.coordinates_3d(0) {
        Ok(v) => v,
        Err(_) if !require_coords => {
            zeros = vec![[0.0; 3]; elements.len()];
            zeros.as_slice()
        }
        Err(e) => return Err(e).context("input molecule needs 3D coordinates"),
    };
    let mut map = vec![-1; elements.len()];
    let mut x = Vec::new();
    let mut pos = Vec::new();
    for (i, &z) in elements.iter().enumerate() {
        if hydrogens || z != 1 {
            map[i] = x.len() as i32;
            x.push(z as i32);
            pos.push(coords[i].map(|v| v as f32));
        }
    }
    ensure!(!x.is_empty(), "molecule has no heavy atoms");
    let mut bonds = Vec::with_capacity(mol.num_bonds() * 2);
    for b in mol.bonds() {
        let s = map[b.begin().index()];
        let d = map[b.end().index()];
        if s < 0 || d < 0 {
            continue;
        }
        let kind = BONDS
            .iter()
            .position(|&v| v == b.order().rdkit_name())
            .context("unsupported bond type")? as i32;
        bonds.push(Bond {
            src: s as u32,
            dst: d as u32,
            kind,
        });
        bonds.push(Bond {
            src: d as u32,
            dst: s as u32,
            kind,
        });
    }
    let mut chirality = vec![0; x.len()];
    let mut centers = Vec::new();
    if stereo {
        for c in mol.tetrahedral_stereo(false)? {
            if let Some(ligands) = c.ligands {
                let center = map[c.center.index()];
                if center < 0 {
                    continue;
                }
                let neighbors: Vec<_> = ligands
                    .iter()
                    .filter_map(|l| match l {
                        cosmolkit::LigandRef::Atom(a) => Some(map[a.index()]),
                        _ => None,
                    })
                    .collect();
                ensure!(
                    neighbors.len() >= 3,
                    "assigned stereo center has fewer than 3 explicit neighbors"
                );
                chirality[center as usize] = 1;
                centers.push((center as u32, [neighbors[0], neighbors[1], neighbors[2]]));
            }
        }
        centers.sort_by_key(|v| v.0);
    }
    Ok(AtomGraph {
        elements: x,
        positions: pos,
        bonds,
        chirality,
        centers,
    })
}

/// SMILES topology for harmonic-prior docking. Placeholder positions are never
/// used as a starting conformation; no expensive 3D embedding is necessary.
/// This lightweight input deliberately has no SDF export template.
pub fn ligand_smiles(smiles: &str) -> Result<Ligand> {
    let mol = Molecule::from_smiles(smiles)?.without_hydrogens()?;
    Ok(Ligand {
        graph: heavy_graph_mode(&mol, true, false)?,
        sdf_template: String::new(),
    })
}

/// Explicit-H conformation input. Heavy atoms retain the docking SMILES order;
/// mapping is checked against its full directed chemical-bond topology.
pub fn unbound_smiles(smiles: &str, docking: &Ligand) -> Result<crate::UnboundLigand> {
    let heavy = Molecule::from_smiles(smiles)?.without_hydrogens()?;
    let mol = heavy.with_hydrogens()?.sanitize()?;
    let graph = atom_graph_mode(&mol, true, false, true)?;
    let heavy_indices: Vec<_> = graph
        .elements
        .iter()
        .enumerate()
        .filter_map(|(i, &z)| (z != 1).then_some(i))
        .collect();
    ensure!(
        heavy_indices
            .iter()
            .map(|&i| graph.elements[i])
            .eq(docking.graph.elements.iter().copied()),
        "unbound/docking heavy atom order mismatch"
    );
    let mut reverse = vec![None; graph.elements.len()];
    for (i, &j) in heavy_indices.iter().enumerate() {
        reverse[j] = Some(i as u32);
    }
    let mut mapped: Vec<_> = graph
        .bonds
        .iter()
        .filter_map(|b| Some((reverse[b.src as usize]?, reverse[b.dst as usize]?, b.kind)))
        .collect();
    let mut expected: Vec<_> = docking
        .graph
        .bonds
        .iter()
        .map(|b| (b.src, b.dst, b.kind))
        .collect();
    mapped.sort_unstable();
    expected.sort_unstable();
    ensure!(
        mapped == expected,
        "unbound/docking heavy bond mapping mismatch"
    );
    Ok(crate::UnboundLigand {
        ligand: std::sync::Arc::new(PreparedLigand::deferred(Ligand {
            graph,
            sdf_template: String::new(),
        })?),
        heavy_indices,
    })
}

/// Standalone generation uses a matching full-atom SDF template.
/// H is added by default; `no_add_hydrogens` skips both removal and addition.
/// Existing coordinates are not used by the harmonic prior.
pub fn unbound_description(
    root: &Path,
    description: &str,
    no_add_hydrogens: bool,
) -> Result<crate::UnboundLigand> {
    let mol = match LigandDescription::resolve(root, description)? {
        LigandDescription::Smiles(smiles) => Molecule::from_smiles_with_params(
            &smiles,
            &cosmolkit::SmilesParseParams {
                remove_hs: !no_add_hydrogens,
                ..Default::default()
            },
        )?,
        LigandDescription::File(path) => {
            let path = path.to_str().context("non-UTF8 ligand path")?;
            if path
                .rsplit_once('.')
                .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("mol2"))
            {
                Molecule::read_mol2_with_params(
                    path,
                    &cosmolkit::Mol2ReadParams {
                        remove_hs: !no_add_hydrogens,
                        ..Default::default()
                    },
                )?
            } else {
                Molecule::read_sdf_with_params(
                    path,
                    &cosmolkit::SdfReadParams {
                        remove_hs: !no_add_hydrogens,
                        ..Default::default()
                    },
                )?
            }
        }
    };
    let mol = if no_add_hydrogens {
        mol
    } else {
        mol.with_hydrogens()?
    }
    .sanitize()?;
    let graph = atom_graph_mode(&mol, true, false, true)?;
    let heavy_indices = graph
        .elements
        .iter()
        .enumerate()
        .filter_map(|(i, &z)| (z != 1).then_some(i))
        .collect();
    let mol = if mol.coordinates_3d(0).is_err() {
        mol.with_only_3d_conformer(vec![[0.0; 3]; graph.elements.len()])?
    } else {
        mol
    };
    Ok(crate::UnboundLigand {
        ligand: std::sync::Arc::new(PreparedLigand::deferred(Ligand {
            graph,
            sdf_template: mol.to_sdf_3d()?,
        })?),
        heavy_indices,
    })
}

/// Match official's all-atom alignment to the first conformer. Proper rotations
/// preserve distances and chirality; no reflection or atom remapping is allowed.
pub fn align_conformers(conformers: &mut [Vec<Point>]) -> Result<()> {
    use nalgebra::{Matrix3, Vector3};
    let (reference, rest) = conformers
        .split_first_mut()
        .context("no conformers to align")?;
    ensure!(!reference.is_empty(), "empty reference conformer");
    let center = |points: &[Point]| {
        points.iter().fold(Vector3::zeros(), |sum, p| {
            sum + Vector3::from(p.map(f64::from))
        }) / points.len() as f64
    };
    ensure!(
        reference.iter().flatten().all(|x| x.is_finite()),
        "invalid reference coordinates"
    );
    let target_center = center(reference);
    for points in rest {
        ensure!(
            points.len() == reference.len() && points.iter().flatten().all(|x| x.is_finite()),
            "invalid conformer coordinates"
        );
        let source_center = center(points);
        let mut covariance = Matrix3::zeros();
        for (source, target) in points.iter().zip(reference.iter()) {
            covariance += (Vector3::from(source.map(f64::from)) - source_center)
                * (Vector3::from(target.map(f64::from)) - target_center).transpose();
        }
        let svd = covariance.svd(true, true);
        let u = svd.u.context("alignment SVD missing U")?;
        let v = svd.v_t.context("alignment SVD missing V")?.transpose();
        let mut handedness = Matrix3::identity();
        if (v * u.transpose()).determinant() < 0.0 {
            handedness[(2, 2)] = -1.0;
        }
        let rotation = v * handedness * u.transpose();
        for point in points {
            let aligned =
                rotation * (Vector3::from(point.map(f64::from)) - source_center) + target_center;
            *point = [aligned.x as f32, aligned.y as f32, aligned.z as f32];
        }
    }
    Ok(())
}

/// The original dock.py ligand_description protocol. Only file descriptions
/// participate in path expansion/resolution; SMILES (including /, \ and dots)
/// remain intact and are cached by their exact string.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LigandDescription {
    File(PathBuf),
    Smiles(String),
}
impl LigandDescription {
    pub fn resolve(root: &Path, description: &str) -> Result<Self> {
        if Self::is_file_description(description) {
            let path = if let Some(p) = description.strip_prefix("~/") {
                PathBuf::from(std::env::var("HOME").context("HOME missing for ~/ ligand path")?)
                    .join(p)
            } else {
                PathBuf::from(description)
            };
            let path = if path.is_absolute() || path.exists() {
                path
            } else {
                root.join(path)
            };
            ensure!(path.is_file(), "missing ligand file {}", path.display());
            Ok(Self::File(path.canonicalize()?))
        } else {
            ensure!(!description.trim().is_empty(), "empty ligand SMILES");
            Ok(Self::Smiles(description.to_owned()))
        }
    }
    pub fn is_file_description(description: &str) -> bool {
        description.rsplit_once('.').is_some_and(|(_, extension)| {
            extension.eq_ignore_ascii_case("sdf") || extension.eq_ignore_ascii_case("mol2")
        })
    }
    pub fn has_reference_coordinates(&self) -> bool {
        matches!(self, Self::File(_))
    }
    pub fn read(&self) -> Result<Ligand> {
        match self {
            Self::File(path) => ligand(path),
            Self::Smiles(smiles) => ligand_with_template(&Molecule::from_smiles(smiles)?, false),
        }
    }
}
/// Match dock.py::read_ligand: use both native readers' default sanitization
/// and hydrogen removal before extracting atom/stereo features.
pub fn ligand(path: &Path) -> Result<Ligand> {
    let path_text = path.to_str().context("non-UTF8 ligand path")?;
    let mol = if path_text
        .rsplit_once('.')
        .is_some_and(|(_, s)| s.eq_ignore_ascii_case("mol2"))
    {
        Molecule::read_mol2(path_text)?
    } else {
        Molecule::read_sdf(path_text)?
    };
    ligand_with_template(&mol, true)
}
/// Prepare a docking ligand directly from an SDF record.
pub fn ligand_from_sdf(text: &str) -> Result<Ligand> {
    ligand_with_template(&Molecule::from_sdf(text)?, true)
}

fn ligand_with_template(mol: &Molecule, require_coords: bool) -> Result<Ligand> {
    let graph = heavy_graph_mode(mol, true, require_coords)?;
    let params = cosmolkit::RemoveHsParams {
        remove_degree_zero: true,
        remove_higher_degrees: true,
        remove_only_h_neighbors: true,
        remove_isotopes: true,
        remove_dummy_neighbors: true,
        remove_defining_bond_stereo: true,
        remove_with_wedged_bond: true,
        remove_with_query: true,
        remove_mapped: true,
        remove_in_sgroups: true,
        remove_nonimplicit: true,
        remove_hydrides: true,
        remove_nontetrahedral_neighbors: true,
        show_warnings: false,
        ..Default::default()
    };
    let heavy = mol.without_hydrogens_with_params(&params)?;
    ensure!(
        heavy
            .atomic_numbers()
            .iter()
            .map(|&z| z as i32)
            .eq(graph.elements.iter().copied()),
        "SDF template/graph atom order mismatch"
    );
    // SMILES needs a serialization template, not an embedded conformation.
    // The harmonic prior generates the actual starting coordinates at inference.
    let heavy = if !require_coords && heavy.coordinates_3d(0).is_err() {
        heavy.with_only_3d_conformer(vec![[0.0; 3]; graph.elements.len()])?
    } else {
        heavy
    };
    Ok(Ligand {
        graph,
        sdf_template: heavy.to_sdf_3d()?,
    })
}

/// Coordinates only: a pocket MOL2/SDF need not be sanitizable model chemistry.
pub fn pocket_center(path: &Path) -> Result<Point> {
    let text = path.to_str().context("non-UTF8 pocket path")?;
    let mol = if text
        .rsplit_once('.')
        .is_some_and(|(_, e)| e.eq_ignore_ascii_case("mol2"))
    {
        Molecule::read_mol2_with_params(
            text,
            &cosmolkit::Mol2ReadParams {
                sanitize: false,
                remove_hs: false,
                ..Default::default()
            },
        )?
    } else if text
        .rsplit_once('.')
        .is_some_and(|(_, e)| e.eq_ignore_ascii_case("sdf"))
    {
        Molecule::read_sdf_with_params(
            text,
            &cosmolkit::SdfReadParams {
                sanitize: false,
                remove_hs: false,
                ..Default::default()
            },
        )?
    } else if text
        .rsplit_once('.')
        .is_some_and(|(_, e)| e.eq_ignore_ascii_case("pdb"))
    {
        let raw = fs::read_to_string(path)?;
        let without_waters = raw
            .lines()
            .filter(|l| {
                !((l.starts_with("ATOM  ") || l.starts_with("HETATM"))
                    && l.get(17..20).is_some_and(|s| s == "HOH"))
            })
            .collect::<Vec<_>>()
            .join("\n");
        return crate::screening::pdb_center(&without_waters);
    } else {
        anyhow::bail!("pocket reference must be PDB, SDF or MOL2")
    };
    let numbers = mol.atomic_numbers();
    let xyz = mol.coordinates_3d(0)?;
    let heavy: Vec<_> = numbers
        .iter()
        .zip(xyz)
        .filter(|(z, _)| **z != 1)
        .map(|(_, p)| p.map(|x| x as f32))
        .collect();
    ensure!(
        !heavy.is_empty() && heavy.iter().flatten().all(|x| x.is_finite()),
        "pocket reference needs finite heavy-atom coordinates"
    );
    Ok(mean(&heavy))
}

pub fn protein(path: &Path) -> Result<Protein> {
    let raw = fs::read_to_string(path)?;
    let is_cif = path
        .extension()
        .is_some_and(|v| v.eq_ignore_ascii_case("cif") || v.eq_ignore_ascii_case("mmcif"));
    protein_from_text(&raw, is_cif)
}

fn normalize_pdb(raw: &str) -> String {
    let mut text = String::with_capacity(raw.len());
    for line in raw.lines() {
        if line.starts_with("HETATM") && line.contains("HOH") {
            continue;
        }
        if (line.starts_with("ATOM  ") || line.starts_with("HETATM")) && line.len() >= 78 {
            let e = line.get(76..78).unwrap_or_default().trim();
            if e.len() == 2 && e.bytes().all(|c| c.is_ascii_uppercase()) {
                text.push_str(&line[..76]);
                let mut chars = e.chars();
                text.push(chars.next().unwrap());
                text.push(chars.next().unwrap().to_ascii_lowercase());
                text.push_str(&line[78..]);
                text.push('\n');
                continue;
            }
        }
        text.push_str(line);
        text.push('\n');
    }
    text
}

/// A receptor before featurization. The molecule retains residue annotations
/// and non-protein components. The amino-acid projection supplies backbone nodes.
pub struct ParsedReceptor {
    pub molecule: Molecule,
    pub backbone: BioProtein,
}

/// Parse once for both structural inspection and receptor graph construction.
pub fn parse_receptor(raw: &str, is_cif: bool) -> Result<ParsedReceptor> {
    let (structure, bio) = if is_cif {
        // mmCIF columns are named fields and may appear in any order.
        let structure = BioStructure::from_mmcif(raw)?
            .with_selection(&cosmolkit::BioSelection::from_cid("//*/(!HOH)")?)?;
        let bio = structure.protein()?;
        (structure, bio)
    } else {
        let text = normalize_pdb(raw);
        let atom_text = text
            .lines()
            .filter(|l| l.starts_with("ATOM  "))
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        (
            BioStructure::from_pdb(&text)?,
            BioProtein::from_pdb(&atom_text)?,
        )
    };
    let molecule = structure.to_molecule_with_params(&cosmolkit::BioMoleculeParams {
        sanitize: false,
        remove_hs: false,
        proximity_bonding: true,
        ..Default::default()
    })?;
    Ok(ParsedReceptor {
        molecule,
        backbone: bio,
    })
}

impl ParsedReceptor {
    /// Build the heavy-atom graph and backbone features from this receptor.
    pub fn to_protein(&self) -> Result<Protein> {
        let mut bp = Vec::new();
        let mut ba = Vec::new();
        let mut br = Vec::new();
        for residue in self.backbone.residues() {
            let Some(id) = "ACDEFGHIKLMNPQRSTVWYXBZUO"
                .chars()
                .position(|c| c == residue.one_letter_code())
            else {
                continue;
            };
            if !residue.is_standard() {
                continue;
            }
            for atom in residue.atoms() {
                let kind = match atom.name().as_str().trim() {
                    "CA" => 3,
                    "CB" => 4,
                    _ => continue,
                };
                bp.push(atom.position().map(|v| v as f32));
                ba.push(kind);
                br.push(id as i32);
            }
        }
        ensure!(!bp.is_empty(), "protein contains no CA/CB backbone atoms");
        Ok(Protein {
            graph: heavy_graph(&self.molecule, false)?,
            backbone_positions: bp,
            backbone_atom_types: ba,
            backbone_residue_types: br,
        })
    }
}

/// Prepare a receptor from PDB or mmCIF text.
pub fn protein_from_text(raw: &str, is_cif: bool) -> Result<Protein> {
    parse_receptor(raw, is_cif)?.to_protein()
}

pub fn prepare(name: String, pdb: &Path, sdf: &Path) -> Result<PreparedDocking> {
    prepare_description(
        name,
        pdb,
        sdf.to_str().context("non-UTF8 ligand description")?,
    )
}
pub fn prepare_description(name: String, pdb: &Path, description: &str) -> Result<PreparedDocking> {
    let input = LigandDescription::resolve(Path::new("."), description)?;
    let (p, l) = rayon::join(|| protein(pdb), || input.read());
    Ok(PreparedDocking {
        seed: None,
        name,
        ligand: Arc::new(PreparedLigand::new(l?)?),
        protein: Arc::new(PreparedProtein::new(p?)?),
        pocket_center: None,
    })
}

/// Preserve chemistry and atom ordering; only replace the coordinate columns.
pub fn write_pose(ligand: &Ligand, points: &[Point], path: &Path) -> Result<()> {
    ensure!(
        ligand
            .sdf_template
            .lines()
            .nth(3)
            .is_some_and(|s| s.contains("V2000")),
        "only V2000 SDF templates supported"
    );
    ensure!(
        points
            .iter()
            .flatten()
            .all(|v| v.is_finite() && v.abs() < 9999.0),
        "invalid output coordinates"
    );
    ensure!(
        points.len() == ligand.graph.elements.len(),
        "pose atom count mismatch"
    );
    let mut out = String::with_capacity(ligand.sdf_template.len());
    for (i, line) in ligand.sdf_template.lines().enumerate() {
        if i >= 4 && i < 4 + points.len() {
            ensure!(line.len() >= 30, "only V2000 templates supported");
            let p = points[i - 4];
            let xyz = format!("{:10.4}{:10.4}{:10.4}", p[0], p[1], p[2]);
            ensure!(xyz.len() == 30, "pose coordinates exceed V2000 field width");
            out.push_str(&xyz);
            out.push_str(&line[30..]);
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    fs::write(path, out)?;
    Ok(())
}
