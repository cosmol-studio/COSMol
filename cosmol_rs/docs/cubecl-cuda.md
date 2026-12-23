# CUDA compilation and cache policy

The CUDA backend is provided by the [CubeCL fork](https://github.com/950288/cubecl), on branch `cosmol-cuda-cache-policy`, pinned to commit [`0919d88ba28d5080eb248b54c076400662d51609`](https://github.com/950288/cubecl/commit/0919d88ba28d5080eb248b54c076400662d51609).

The branch is based on upstream CubeCL 0.11.4, commit `d092bd99b1323d58c3c58c042da237b46bb17dfd`. Other CubeCL crates remain registry dependencies so the CUDA override shares Rust type identities with Burn.

## Behavior

- The CLI enables GPU kernel compilation automatically before inference.
- A PTX cache miss compiles the required kernel through LLVM or NVRTC.
- PTX is linked into ELF CUBIN through the CUDA driver. CUBIN is cached by PTX content and a namespace containing the CubeCL version, GPU architecture, compiler backend, PTX version, and driver API version.
- A CUBIN miss links the cached PTX without regenerating it.
- Module loading accepts ELF CUBIN only. Cached PTX is not passed to `cuModuleLoadData`, avoiding implicit driver JIT on that path.
- Compiler entries emit `COMPILATION_STARTED` with the stage, kernel, and target. Cache hits do not emit these messages.

Kernels compile on demand. Subsequent compatible runs reuse the cached PTX and CUBIN.
The CLI only runs the full synthetic workload when `--warmup` is requested and the
current configuration has no completion marker. The marker depends on the binary,
GPU compute capability, CUDA driver, fusion mode, precision and ranker availability.
The CLI uses a separate model for warmup so its adaptive batch limits do not carry
over into inference. The requested job runs after warmup.

Steady-state inference benchmarks measure the model after warmup. Exclude the
warmup run from timing, keep the workload and configuration fixed and use a
fresh output directory for screening to avoid resuming completed batches. The
first command's wall time includes compilation and any requested warmup.

## Cargo configuration

The application workspace root must select the same override:

```toml
[patch.crates-io]
cubecl-cuda = { git = "https://github.com/950288/cubecl.git", rev = "0919d88ba28d5080eb248b54c076400662d51609" }
```

The source is fetched by Cargo. No copy of the CUDA backend is bundled in this project.

## Testing warmup coverage

The optional workload in `COSMol::warmup()` uses synthetic inputs. It runs the
pocket and ranking projections for different row counts because a single
autotuning key can map to distinct aligned and tail kernels. The CSR prefix
scan takes the active pose count at run time, including when the batch shrinks
and reuses a larger allocation.

Run these checks from the Rust workspace with the checkpoints in
`$COSMOL_ASSETS/ckpt`. Set `COSMOL_TEST_PROTEIN` to an optional additional PDB
or mmCIF file. Test structures are used only in the replay process.

```bash
export COSMOL_GPU=0 COSMOL_ASSETS="$(realpath ..)" CUDA_PATH=/usr/local/cuda
cargo test --locked --release -p cosmol-dock-model --test gpu_graph \
  -- --ignored batch_prefix_uses_active_poses_after_resize
cargo test --locked --release -p cosmol-dock-model --test warmup \
  -- --ignored --nocapture
```

The second test starts two processes using the same executable. The first
builds an empty cache from synthetic workloads and exports it. The second
loads that cache with compilation disabled. A cache miss fails the test.
The replay checks 1–40 poses, all standard pocket chunk tails, and short
conformer batches. Coverage applies to the tested device, precision, fusion
settings and input families. Changing these can require other kernels.
