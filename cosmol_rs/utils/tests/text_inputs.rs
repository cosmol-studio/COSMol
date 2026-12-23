use cosmol_dock_utils::{LigandFeatures, PreparedProtein, chemistry};
use std::{fs, path::Path};

#[test]
fn text_and_file_inputs_encode_identically() -> anyhow::Result<()> {
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/data");
    let p = data.join("6fe5_protein.pdb");
    let l = data.join("6fe5_ligand.sdf");
    let protein = chemistry::protein_from_text(&fs::read_to_string(&p)?, false)?;
    let ligand = chemistry::ligand_from_sdf(&fs::read_to_string(&l)?)?;
    assert!(
        PreparedProtein::new(protein)?.to_bytes()?
            == PreparedProtein::new(chemistry::protein(&p)?)?.to_bytes()?
    );
    assert!(
        LigandFeatures::new(ligand)?.to_bytes()?
            == LigandFeatures::new(chemistry::ligand(&l)?)?.to_bytes()?
    );
    Ok(())
}

#[test]
fn mmcif_atom_names_do_not_depend_on_column_alignment() -> anyhow::Result<()> {
    let mut header = String::from("data_sample\n#\nloop_\n");
    for field in "group_PDB id type_symbol label_alt_id label_comp_id label_asym_id \
        label_entity_id label_seq_id pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy \
        B_iso_or_equiv auth_seq_id auth_comp_id auth_asym_id pdbx_PDB_model_num \
        label_atom_id auth_atom_id"
        .split_whitespace()
    {
        header.push_str(&format!("_atom_site.{field}\n"));
    }
    let make_cif = |width| {
        let mut text = header.clone();
        for (i, (atom, xyz)) in [
            ("N", "0 0 0"),
            ("CA", "1.45 0 0"),
            ("C", "2 1.4 0"),
            ("O", "1.45 2.4 0"),
            ("CB", "1.9 -0.7 1.2"),
        ]
        .into_iter()
        .enumerate()
        {
            let row = format!(
                "ATOM  {} {} . ALA A 1 1 ? {xyz} 1 10 1 ALA A 1 {atom}",
                i + 1,
                &atom[..1]
            );
            text.push_str(&format!("{row:<width$}{atom}\n"));
        }
        text.push_str("HETATM 6 O . HOH W 2 . ? 10 10 10 1 10 2 HOH W 1 O O\n#\n");
        text
    };
    // At width 76 the atom name overlaps the PDB element field.
    let reference = chemistry::protein_from_text(&make_cif(80), true)?;
    assert_eq!(reference.backbone_atom_types, [3, 4]);
    assert_eq!(reference.graph.elements.len(), 5);
    let actual = chemistry::protein_from_text(&make_cif(76), true)?;
    assert_eq!(
        PreparedProtein::new(actual)?.to_bytes()?,
        PreparedProtein::new(reference)?.to_bytes()?
    );
    Ok(())
}
