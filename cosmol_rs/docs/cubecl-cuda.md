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

Kernels compile on first use. Subsequent compatible runs reuse the cached PTX and CUBIN.

## Cargo configuration

The application workspace root must select the same override:

```toml
[patch.crates-io]
cubecl-cuda = { git = "https://github.com/950288/cubecl.git", rev = "0919d88ba28d5080eb248b54c076400662d51609" }
```

The source is fetched by Cargo. No copy of the CUDA backend is bundled in this project.
