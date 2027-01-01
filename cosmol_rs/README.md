# COSMol

Use COSMol to dock ligands, generate free conformers and screen molecular libraries. The Linux packages run without Python, PyTorch or a Rust toolchain.

## Install on Linux

Choose a package using `uname -m`. Both builds target glibc 2.35 or newer and require a compatible libstdc++ (GLIBCXX_3.4.30).

<!-- linux-release:start -->
| Architecture | Download | Validation |
|---|---|---|
| x86_64 | [Linux x86-64](https://github.com/cosmol-studio/COSMol/releases/download/v0.1.0-rc.8/cosmol-v0.1.0-rc.8-linux-x86_64.tar.gz) | GPU inference tested on NVIDIA A100 and RTX 4090 |
| aarch64 | [Linux ARM64](https://github.com/cosmol-studio/COSMol/releases/download/v0.1.0-rc.8/cosmol-v0.1.0-rc.8-linux-aarch64.tar.gz) | Experimental. CPU preprocessing tested under emulation. GPU inference on ARM64 hardware remains unverified. |

Inference requires an NVIDIA GPU, a compatible driver and the CUDA Toolkit's `nvvm/libdevice/libdevice.10.bc`. If COSMol cannot locate the toolkit, set `CUDA_PATH` to its installation directory.

### Download the executable

Run these commands in a fresh directory. `uname -m` selects the package for your CPU.

```bash
curl -fL https://github.com/cosmol-studio/COSMol/releases/download/v0.1.0-rc.8/cosmol-v0.1.0-rc.8-linux-$(uname -m).tar.gz \
  -o cosmol.tar.gz &&
tar -xzf cosmol.tar.gz &&
cd cosmol &&
./cosmol -V | grep -Fx "cosmol 0.1.0-rc.8"
```

The last command prints the expected version on success. To verify the archive before extraction, compare `sha256sum cosmol.tar.gz` with the entry for your architecture in [SHA256SUMS](https://github.com/cosmol-studio/COSMol/releases/download/v0.1.0-rc.8/SHA256SUMS).
<!-- linux-release:end -->

### Download the model weights

Run this and the remaining commands from the extracted `cosmol/` directory. The package includes an empty `ckpt/` directory.

```bash
curl -fL https://obj.cosmol.net/cosmol/checkpoints_v6.2.gz \
  -o ckpt/checkpoints_v6.2.gz

printf '%s\n' '9939c703ea76a4e315b9946c04f5d229c65ec5152b84e445d8f9d249c70a550d  ckpt/checkpoints_v6.2.gz' | sha256sum -c - &&
  tar -xzf ckpt/checkpoints_v6.2.gz -C ckpt
```

## Dock a ligand

```bash
./cosmol dock \
  --protein_path examples/6fe5_protein.pdb \
  --ligand_description examples/6fe5_ligand.sdf \
  --out_dir output
```

COSMol predicts the binding site, generates 40 poses over 50 steps and ranks the poses. Open `output/complex_0/` for the ranked SDF files and `scores.csv`. The file `output/run.json` records the settings and timings.

GPU kernels compile on demand by default. Later runs reuse compatible cached kernels. Use `--gpu 1` to change the default device from GPU 0, or edit `config/dock_config.toml`. Docking and conformer generation use FP16 by default. Pocket center prediction, pocket scoring and pose ranking use FP32 with TF32 disabled. Use `--precision fp32` for FP32 throughout `dock`, `screen` or `conformer`, or set `precision = "fp32"` in the configuration file.

GPU graph construction supports up to 1,000 atoms per ligand, including explicit hydrogens when present.

### Supply a binding site

Ligands can be SDF files, MOL2 files or SMILES strings. To supply a pocket center directly, pass three coordinates in angstroms in the receptor's coordinate frame.

```bash
./cosmol dock \
  --protein_path examples/6fe5_protein.pdb \
  --ligand_description 'N[C@@H](C)C(=O)O' \
  --use_pocket --pocket_description '[18.167,45.804,42.675]' \
  --out_dir output/supplied
```

You can also pass a PDB, SDF or MOL2 file, for example `--use_pocket --pocket_description examples/6fe5_ligand.sdf`. COSMol uses its heavy-atom centroid. If the input ligand itself contains the reference coordinates, use `--use_ligand_center_as_pocket`.

### Dock multiple complexes

```bash
./cosmol dock \
  --protein_ligand_csv examples/batch_example.csv \
  --out_dir output/batch
```

Use one row per complex with columns `complex_name`, `protein_path`, `ligand_description` and optional `pocket_description`. With `--use_pocket`, each row can supply a reference file or a quoted coordinate array such as `"[18.167,45.804,42.675]"`. COSMol writes a separate directory for each complex.

For parallel docking, add `--gpus 0,1 --batch_size 4 --threads 8`. CPU workers prepare samples concurrently. Samples enter batches as soon as they are ready. Each GPU takes the next available batch. Set `[device].gpus` in the TOML file for a persistent default. Either `--gpu` or `--gpus` overrides that list.

- `--threads` sets the number of CPU preparation workers (default 8).
- `--batch_size` limits the number of complexes per batch (default 1). The effective size is the smaller of this limit and the number of complexes divided by the number of GPUs, rounded up. For example, 10 complexes on four GPUs with a limit of 8 produce batches of 3, 3, 3 and 1.
- `--pose_batch_size` limits the number of poses processed together on each GPU (default 40).

Docking assigns each task a seed before preprocessing. The seed is `--seed` (default 42) plus the zero-based input row index. Keep the input order fixed to reproduce the initial samples. GPU numerical results can vary slightly with batch composition. In `run.json`, `complexes` and `task_seeds` follow input order. Each entry in `batch_rows` lists the zero-based rows processed together on the corresponding GPU in `batch_gpus`.

## Generate free conformers

```bash
./cosmol conformer \
  --ligand_description 'N[C@@H](C)C(=O)O' \
  --out_dir output/conformers
```

The defaults are 40 conformers, 50 steps, `--flow_temperature 1.0` and seed 42. Initial coordinates are sampled from a harmonic prior. Output conformers are aligned to the first conformer by a proper rotation and translation and saved as numbered SDF files.

For a ligand that already contains explicit hydrogens, preserve the supplied atoms and their order with `--no-add-hydrogens`.

```bash
./cosmol conformer \
  --ligand_description examples/6fe5_ligand.sdf \
  --no-add-hydrogens --out_dir output/conformers_6fe5
```

For multiple ligands, use `--ligand_csv ligands.csv` with a required `ligand_description` column and an optional `ligand_name` column. Use a different output directory for each run to avoid overwriting files.

## Virtual screening

Create a directory for each target under your data root. Choose one layout per run.

```text
DEKOIS2/
└── TARGET/
    ├── active_decoys.smi
    └── protein/
        ├── TARGET_protein.pdb
        └── TARGET_ligand.mol2

DUDE-Z/
└── TARGET/
    ├── rec.crg.pdb
    ├── xtal-lig.pdb
    ├── ligands.smi
    └── decoys.smi
```

Use one `SMILES molecule_id` pair per line. The reference ligand defines the pocket and must share the receptor's coordinate frame.

```bash
./cosmol screen -c config/dock_config.toml \
  --data-root /path/to/DEKOIS2 --input-format dekois \
  --out_dir output/screening
```

For DUDE-Z, use `--data-root /path/to/DUDE-Z --input-format dudez`. Add `--target NAME` to screen one target or `--gpus 0,1` to use two GPUs.

Each target's `scores.csv` contains individual pose scores and the mean of the best 15 scores, or all scores if fewer than 15 poses were generated. To use the maximum score, set `aggregation = "max"` in the `[score]` section of `config/dock_config.toml`.

Add `--unbound-support` to generate and save free conformers in NPZ archives. Screening defaults to 20 free conformers per ligand and a temperature of 2.0. Rerunning the same command resumes compatible batches. Use a fresh output directory after changing the inputs, weights or scoring settings.

## Optional GPU warmup and timing

Each release stores GPU kernels, tuning results and warmup records in `cache/<version>/` next to the executable. Running COSMol from another working directory reuses the same cache. If the installation directory is read-only, COSMol prints the fallback location in your user cache.

To rebuild the cache, stop all COSMol processes using it and delete the folder for that version. The next run recreates it automatically. You can remove unused versions the same way.

Add `--warmup` to `dock`, `screen` or `conformer` to run the full synthetic warmup before processing your inputs. This can take several minutes. COSMol skips the warmup when a compatible warmup cache is available.

```bash
./cosmol dock --warmup \
  --protein_path examples/6fe5_protein.pdb \
  --ligand_description examples/6fe5_ligand.sdf \
  --out_dir output/warmup
```

**Reported steady-state inference times and throughput are measured after model warmup.** For a comparable measurement, repeat the same workload with the same settings in a fresh output directory. Check standard error for `COMPILATION_STARTED` during the timed run. Changing input shapes can trigger additional compilation. Report cold-start latency separately.

## Diagnostics

Check the installed files and test input preparation without a GPU.

```bash
sha256sum -c SHA256SUMS
./cosmol prepare --protein_ligand_csv examples/batch_example.csv --output example.csm
```

Reuse the prepared inputs with `./cosmol dock --prepared example.csm --out_dir output/batch`. Choose the pocket mode when running `prepare`. The file stores the pocket centers, chemical connectivity, ligand harmonic priors and, for blind docking, protein backbone edges. Regenerate older `.csm` files from the source inputs.

For command options, run `./cosmol dock --help`, `./cosmol conformer --help` or `./cosmol screen --help`.

## Build from source

Developers can build from the repository's `cosmol_rs/` directory with Rust 1.95 or newer and a C/C++ toolchain. Cargo defaults to CUDA 12.4 bindings. Set `CUDARC_CUDA_VERSION` to override this setting.

```bash
cargo build --release --locked -p cosmol_rs
target/release/cosmol_rs --version
cargo test --locked --workspace
```

The source tree uses `../ckpt/` for weights and `examples/data/` for sample inputs. GPU tests require compatible fixtures and are ignored by default. See the [CUDA backend and cache policy](https://github.com/cosmol-studio/COSMol/blob/main/cosmol_rs/docs/cubecl-cuda.md) for details of the pinned CubeCL fork and its licenses.
