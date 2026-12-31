<h1 align="center">
  <a href="https://platform.cosmol.net/">
    <img src="https://obj.cosmol.net/cosmol/readme/banner.png" alt="COSMol — molecular docking, conformer generation and virtual screening" width="100%">
  </a>
</h1>

<p align="center">
  <strong>Predict where a ligand binds, how it fits and which compounds to prioritize.</strong>
</p>

<p align="center">
  <strong><a href="https://platform.cosmol.net/">Try COSMol online ↗</a></strong> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#installation">Install</a> ·
  <a href="#supplied-pocket-docking">Supplied-pocket docking</a> ·
  <a href="#blind-docking">Blind docking</a> ·
  <a href="#virtual-screening">Virtual screening</a> ·
  <a href="#documentation">Docs</a>
  <!-- · <a href="#citation">Citation</a> -->
</p>

Dock a ligand in a known pocket, search the entire protein with blind docking, or screen a compound library against a target. COSMol’s generator and pose ranker have **5.37 million parameters** in total. [Try it online](https://platform.cosmol.net/) or download the [standalone Rust executable](https://github.com/cosmol-studio/COSMol/releases) for Linux.

## Benchmarks

In blind docking, COSMol’s top-ranked pose passed all PoseBusters checks **18–22 percentage points more often** than P2Rank + GNINA, the strongest comparator for joint success across the three benchmarks in the study.

<a href="https://obj.cosmol.net/cosmol/readme/benchmark-docking.png">
  <picture>
    <source media="(max-width: 600px)" srcset="https://obj.cosmol.net/cosmol/readme/benchmark-docking-mobile.png">
    <img src="https://obj.cosmol.net/cosmol/readme/benchmark-docking.png" width="100%" alt="Docking success across three runs. Supplied and blind joint success was 60.15% and 49.95% on PDBbind2020, 79.76% and 56.39% on PoseBusters, and 89.02% and 67.84% on ASTEX Diverse.">
  </picture>
</a>

**Supplied pocket** uses the crystal ligand’s heavy-atom centroid. **Blind docking** predicts binding sites from the protein. Blue bars show symmetry-corrected heavy-atom RMSD ≤ 2 Å. Orange bars require all PoseBusters checks, including its own RMSD test. No energy minimization was applied.

<a href="https://obj.cosmol.net/cosmol/readme/benchmark-screening.png">
  <picture>
    <source media="(max-width: 600px)" srcset="https://obj.cosmol.net/cosmol/readme/benchmark-screening-mobile.png">
    <img src="https://obj.cosmol.net/cosmol/readme/benchmark-screening.png" width="100%" alt="Virtual screening. Mean enrichment at 1% was 20.59× on DEKOIS2.0 and 28.30× on DUDE-Z. After warmup, COSMol processed 6,381 ligands per hour in Rust and 1,459 in Python.">
  </picture>
</a>

**Enrichment** compares the active fraction in the top 1% with that in the full library. We averaged three runs per target, weighting targets equally. **Throughput** uses a supplied pocket and batches of 10 ligands. The Rust executable screened 100 ligands in 56.42 s after warmup.

See [benchmark protocols](reproduce/README.md) for dataset preparation and evaluation.

## Installation

The Linux packages run without Python, PyTorch or a Rust toolchain. You need an NVIDIA GPU, a compatible driver and the CUDA Toolkit’s `libdevice.10.bc`. See the [Linux requirements](cosmol_rs/README.md#install-on-linux) for system libraries and ARM64 support.

**1. Download the executable.** Run these commands in a fresh directory.

<!-- linux-release:start -->
```bash
curl -fL https://github.com/cosmol-studio/COSMol/releases/download/v0.1.0-rc.7/cosmol-v0.1.0-rc.7-linux-$(uname -m).tar.gz \
  -o cosmol.tar.gz &&
tar -xzf cosmol.tar.gz &&
cd cosmol &&
./cosmol -V | grep -Fx "cosmol 0.1.0-rc.7"
```

The last command prints the expected version on success. To verify the archive before extraction, compare `sha256sum cosmol.tar.gz` with the entry for your architecture in [SHA256SUMS](https://github.com/cosmol-studio/COSMol/releases/download/v0.1.0-rc.7/SHA256SUMS).
<!-- linux-release:end -->

**2. Download and verify the model weights.** Run these commands inside the extracted `cosmol/` directory.

```bash
curl -fL https://obj.cosmol.net/cosmol/checkpoints_v6.2.gz \
  -o ckpt/checkpoints_v6.2.gz

printf '%s\n' '9939c703ea76a4e315b9946c04f5d229c65ec5152b84e445d8f9d249c70a550d  ckpt/checkpoints_v6.2.gz' | sha256sum -c - &&
  tar -xzf ckpt/checkpoints_v6.2.gz -C ckpt
```

The first run can take several minutes while GPU kernels compile. COSMol caches them in `cache/<version>/` next to the executable.

**Before docking**, remove all water molecules and any ligands bound in the pocket from the receptor file.

## Supplied-pocket docking

If you know the binding site, supply its center in ångströms in the receptor’s coordinate frame. This example docks the bundled 6FE5 ligand at a specified center.

```bash
./cosmol dock \
  --protein_path examples/6fe5_protein.pdb \
  --ligand_description examples/6fe5_ligand.sdf \
  --use_pocket --pocket_description '[18.167,45.804,42.675]' \
  --out_dir output/supplied
```

To define the pocket from a reference ligand, replace the coordinates with a PDB, SDF or MOL2 file. COSMol uses its heavy-atom centroid. If the input ligand already has reference coordinates, replace both pocket flags with `--use_ligand_center_as_pocket`.

## Blind docking

If the binding site is unknown, provide just the receptor and ligand. COSMol predicts candidate pockets across the protein, samples 40 poses across those sites and ranks all poses together.

```bash
./cosmol dock \
  --protein_path examples/6fe5_protein.pdb \
  --ligand_description examples/6fe5_ligand.sdf \
  --out_dir output/blind
```

Both modes write ranked SDF files and `scores.csv` under `<out_dir>/complex_0/`. Open the file starting with `rank01_` to inspect the top pose. Settings and timings are in `<out_dir>/run.json`.

<details>
<summary>Batch docking in either mode</summary>

Use one row per complex in `examples/batch_example.csv`. The command below runs blind docking. Add `--use_pocket` to dock at the sites in the `pocket_description` column. For two GPUs, add `--gpus 0,1 --batch_size 4`.

```bash
./cosmol dock --protein_ligand_csv examples/batch_example.csv \
  --out_dir output/batch
```

</details>

## Virtual screening

Screen a SMILES library against a receptor. Create one folder per target using the DEKOIS2 file layout. Put each compound on a separate line in `active_decoys.smi` as `SMILES compound_id`. You can use your own identifiers for screening.

```text
library/
└── kinase/
    ├── active_decoys.smi
    └── protein/
        ├── kinase_protein.pdb
        └── kinase_ligand.mol2
```

The reference ligand defines the pocket and must be in the receptor’s coordinate frame.

```bash
./cosmol screen -c config/dock_config.toml \
  --data-root library --input-format dekois \
  --out_dir output/screening
```

Open `output/screening/kinase/scores.csv` for ranked compounds and individual pose scores. By default, COSMol averages the 15 best scores per compound. Add `--unbound-support` to save free conformers for optional [torsional rescoring of labeled libraries](docs/python.md#virtual-screening). See the [screening guide](cosmol_rs/README.md#virtual-screening) for DUDE-Z inputs and multi-GPU options.

## Conformer generation

Generate free conformers from a SMILES string, SDF or MOL2 file. The command writes numbered SDF files to the output directory.

```bash
./cosmol conformer --ligand_description 'N[C@@H](C)C(=O)O' \
  --num_conformations 40 --out_dir output/conformers
```

For a library, replace `--ligand_description` and its value with `--ligand_csv ligands.csv`. Use a `ligand_description` column and an optional `ligand_name` column. Use `--flow_temperature` to adjust the coordinate update scale (default 1.0).

## Documentation

| Guide | Contents |
|:--|:--|
| [Rust CLI](cosmol_rs/README.md) | Configuration, GPU warmup, diagnostics and building from source |
| [Python inference](docs/python.md) | Python installation, inference scripts and screening evaluation |
| [Reproducing experiments](reproduce/README.md) | Benchmark datasets, manifests and evaluation protocols |
| [Training](data/README.md) | Data preparation, caches and training commands |

## License

COSMol source code is available under the [MIT License](LICENSE). Third-party components retain their respective licenses.

<!--
## Citation
-->
