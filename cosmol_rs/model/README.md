# cosmol-dock-model

Burn/CUDA inference for molecular docking, virtual screening, and conformation generation.

Docking defaults to FP16 Joint inference and strict FP32 PoseRanker V6 scoring. `.bpk` files contain prepared FP16 weights; `.ckpt` files use the PyTorch checkpoint reader directly.

Standalone conformation generation uses Joint without PoseRanker: 40 conformations, 50 steps, and temperature 1.0. The optional screening support ensemble uses 20 conformations and temperature 2.0.

See the [command-line guide](../README.md) for installation, inputs, outputs, and GPU kernel compilation.
