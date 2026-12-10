# cosmol-dock-utils

CPU molecular preparation, serializable inputs and results, and SDF/CSV/NPZ export. This crate does not depend on Burn or CUDA.

Preparation supports docking inputs, standalone conformers, and screening datasets. Shared molecular graphs can be serialized to avoid repeated preparation. Screening preserves source identifiers and individual ligand errors, and defaults to top-15 mean score aggregation.

Build the CPU preparation tool from the workspace root:

```bash
cargo build --release --locked -p cosmol-dock-utils --bin cosmol-prepare
```
