# COSMol

Rust research software for molecular docking, virtual screening, and molecular conformation generation. Chemical preparation runs on the CPU; neural inference uses Burn and CUDA. Python, RDKit, and LibTorch are not required at runtime.

## Components

| Crate | Purpose |
|---|---|
| [`cosmol-dock-utils`](utils/README.md) | Molecular parsing, graph preparation, shared data types, serialization, and SDF/CSV/NPZ export. CPU only. |
| [`cosmol-dock-model`](model/README.md) | Model loading, docking, screening, and conformation inference. |
| `cosmol_rs` | Command-line interface to the two libraries. |

## Requirements

- Rust 1.95 or newer and a C/C++ build toolchain.
- Linux x86-64 for the documented CUDA configuration.
- An NVIDIA GPU and a compatible driver for inference. Building the executable does not require a GPU.
- Compatible Joint and PoseRanker checkpoints. Model weights are not included in this source distribution.
- CUDA `libdevice.10.bc` when compiling GPU kernels. Set `CUDA_PATH` to the CUDA Toolkit directory containing `nvvm/libdevice/libdevice.10.bc`.

LLVM build dependencies are supplied through the CubeCL dependency chain. The CUDA backend uses a [pinned CubeCL fork](docs/cubecl-cuda.md), distributed under the upstream [MIT](https://github.com/950288/cubecl/blob/0919d88ba28d5080eb248b54c076400662d51609/LICENSE-MIT) and [Apache-2.0](https://github.com/950288/cubecl/blob/0919d88ba28d5080eb248b54c076400662d51609/LICENSE-APACHE) licenses.

## Build

GitHub Actions builds a Linux x86-64 binary with Rust 1.95.0 in Ubuntu 22.04. Download `cosmol_rs-linux-x86_64` from the workflow's artifacts, then extract its tarball into `cosmol_rs/target/release/`. Run `sha256sum -c SHA256SUMS` from that directory to verify the binary. The commands below use this location. Model weights are downloaded separately.

Run commands from this directory:

```bash
CUDARC_CUDA_VERSION=12040 cargo build --release --locked \
  -p cosmol_rs --bin cosmol_rs --bin cosmol-screen

target/release/cosmol_rs --version
target/release/cosmol_rs --help
```

Download checkpoints to `../ckpt/`.

```bash
mkdir -p ../ckpt
curl -fL "https://obj.cosmol.net/cosmol/checkpoints_v6.2.gz" -o ../ckpt/checkpoints_v6.2.gz &&
  printf '%s\n' '9939c703ea76a4e315b9946c04f5d229c65ec5152b84e445d8f9d249c70a550d  ../ckpt/checkpoints_v6.2.gz' | sha256sum -c - &&
  tar -xzf ../ckpt/checkpoints_v6.2.gz -C ../ckpt
```

## GPU kernel compilation

GPU kernels compile automatically when needed and are cached for subsequent runs. The first run or a new workload may take longer while missing kernels compile. Cache compatibility depends on the executable, GPU architecture, compiler, and CUDA driver.

Compiler entry is printed directly to standard error, without enabling debug logging:

```text
COMPILATION_STARTED stage=cubecl target=... kernel=...
COMPILATION_STARTED stage=cuda-driver target=... kernel=...
```

`cubecl` identifies PTX generation; `cuda-driver` identifies PTX-to-CUBIN compilation. A cache hit does not emit these messages. If only the CUBIN is missing, only the driver stage needs to compile.

## Docking

The default configuration predicts a binding pocket, generates 40 poses over 50 steps, and scores them with PoseRanker V6. Joint inference uses FP16; scoring uses strict FP32 without TF32 matrix multiplication.

```bash
CUDA_PATH=/usr/local/cuda target/release/cosmol_rs dock \
  -c config/dock_config.toml --gpu 0 \
  --complex_name 6fe5 \
  --protein_path examples/data/6fe5_protein.pdb \
  --ligand_description examples/data/6fe5_ligand.sdf \
  --out_dir output/docking
```

Ligands can be SDF, MOL2, or SMILES. To specify a reference pocket, add:

```bash
--use_pocket --pocket_description examples/data/6fe5_ligand.sdf
```

`--use_ligand_center_as_pocket` instead uses the input ligand's heavy-atom coordinate mean; this requires a ligand file with coordinates.

Each complex has a directory containing ranked SDF files and `scores.csv`. `run.json` records model settings, checkpoint paths, and timings. Batch input uses `--protein_ligand_csv config/batch_example.csv`; `complex_name`, `protein_path`, `ligand_description`, and optional `pocket_description` are CSV columns.

Common options include `--num_conformations`, `--steps`, `--seed`, `--batch_size`, `--pose_batch_size`, `--precision fp16|float16|float32`, and `--fusion fused|unfused`. Run `dock --help` for the complete argument list.

## Virtual screening

```bash
CUDA_PATH=/usr/local/cuda target/release/cosmol_rs screen \
  -c config/dock_config.toml --gpu 0 \
  --data-root /path/to/dataset --input-format dekois \
  --out_dir output/screening
```

The source build also produces `cosmol-screen` with the same screening interface. Select multiple GPUs with `--gpus 0,1`; select one target with `--target NAME`.

Supported target layouts:

```text
DEKOIS:
  TARGET/protein/*_protein.pdb
  TARGET/protein/*_ligand.mol2
  TARGET/active_decoys.smi

DUDE-Z:
  TARGET/rec.crg.pdb
  TARGET/xtal-lig.pdb
  TARGET/ligands.smi
  TARGET/decoys.smi
```

SMILES records retain their source identifiers and labels. Results include all pose scores and their aggregate: the mean of the best `min(15, number_of_poses)` scores by default. Set `[score] aggregation = "max"` for maximum-score aggregation.

Completed batches are checkpointed. Repeating the same command reuses compatible completed batches; changes to inputs, weights, or scoring settings require a new output directory. Invalid ligand records are reported individually.

`--unbound-support` additionally generates free-conformer ensembles and writes NPZ archives. Its defaults are 20 free conformations and temperature 2.0, independently of standalone conformation generation.

## Standalone conformation generation

```bash
CUDA_PATH=/usr/local/cuda target/release/cosmol_rs conformer \
  -c config/dock_config.toml --gpu 0 \
  --ligand_description 'N[C@@H](C)C(=O)O' \
  --out_dir output/conformers
```

Defaults are 40 conformations, 50 steps, temperature 1.0, and seed 42. This workflow loads Joint and its conformation head, without PoseRanker or docking scores. Initial coordinates are sampled from the harmonic prior rather than taken from the input pose.

Hydrogens are added by default. For an input that already has the desired explicit atoms, use `--no-add-hydrogens`: hydrogen removal and addition are both skipped, retaining the input atom count and order. Missing hydrogens are not filled in this mode.

```bash
CUDA_PATH=/usr/local/cuda target/release/cosmol_rs conformer \
  -c config/dock_config.toml --gpu 0 \
  --ligand_description examples/data/6fe5_ligand.sdf \
  --no-add-hydrogens --out_dir output/conformers_6fe5
```

SDF, MOL2, SMILES, or `--ligand_csv ligands.csv` are accepted. CSV columns are `ligand_name` (optional) and `ligand_description`. Single-ligand runs write directly to `--out_dir`. CSV runs create a subdirectory for each ligand. Use a new output directory for each run to avoid overwriting numbered SDF files. Poses are aligned to the first conformation using a proper rotation and translation, with no reflection or atom remapping.

Outputs are numbered SDF files and `run.json`. No docking scores are produced. MOL2 follows its explicit-hydrogen/valence semantics; an incomplete MOL2 file is not assigned guessed hydrogens.

## Tests

```bash
cargo test --locked -p cosmol-dock-utils
CUDARC_CUDA_VERSION=12040 cargo test --locked --workspace
```

GPU/checkpoint tests are explicitly ignored by default. To run them, provide `COSMOL_ASSETS` pointing to a directory with `ckpt/` and `input/` subdirectories, including the compatible checkpoints and molecular fixtures. Select a GPU with `COSMOL_TEST_GPU` or the variable documented by each test.
