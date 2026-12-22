//! This binary links only the CPU preprocessing crate, not Burn/CUDA.
use anyhow::{Context, Result};
use cosmol_dock_utils::{PreparedBatch, chemistry};
use std::path::Path;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 4 {
        anyhow::bail!(
            "usage: cosmol-prepare NAME PROTEIN.pdb LIGAND.sdf|LIGAND.mol2|SMILES OUTPUT.csm[or .json]"
        );
    }
    let c = chemistry::prepare_description(args[0].clone(), Path::new(&args[1]), &args[2])
        .context("chemical preprocessing")?;
    c.validate()?;
    eprintln!(
        "{} ligand atoms, {} protein atoms",
        c.ligand.nodes().graph.elements.len(),
        c.protein.nodes().graph.elements.len()
    );
    PreparedBatch::new(&[c]).write(Path::new(&args[3]))?;
    Ok(())
}
