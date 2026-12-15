# cosmol-dock-model

Burn/CUDA inference for molecular docking, virtual screening, and conformation generation.

Docking defaults to FP16. PoseRanker uses strict FP32.

Standalone conformation generation uses Joint without PoseRanker: 40 conformations, 50 steps, and temperature 1.0. The optional screening support ensemble uses 20 conformations and temperature 2.0.

See the [command-line guide](../README.md) for installation, inputs, outputs, and GPU kernel compilation.
