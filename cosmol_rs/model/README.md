# cosmol-dock-model

Burn/CUDA inference for molecular docking, virtual screening, and conformation generation.

Docking defaults to FP16. PoseRanker uses strict FP32.

Standalone conformation generation uses Joint without PoseRanker: 40 conformations, 50 steps, and temperature 1.0. The optional screening support ensemble uses 20 conformations and temperature 2.0.

Load one `COSMol` per GPU and reuse it across batches. Docking, pocket prediction and conformer generation share the same Joint weights.

```rust,no_run
use cosmol_dock_model::{COSMol, DockingBatch, ConformerOptions, DockingOptions, ModelConfig};
use cosmol_dock_utils::{PreparedDocking, UnboundLigand};

fn predict(complexes: Vec<PreparedDocking>, ligands: &[UnboundLigand]) -> anyhow::Result<()> {
    cosmol_dock_model::allow_compilation();
    let config = ModelConfig::docking("ckpt/Joint_all_v6.2.ckpt", "ckpt/Pose_ranker_v6.ckpt");
    let model = COSMol::load(&config, 0)?;
    let batch = DockingBatch::collate(complexes)?.into_device(0);
    let (poses, _) = model.dock(&batch, &DockingOptions::default())?;
    let (conformers, _) = model.generate_conformers(ligands, &ConformerOptions::standalone())?;
    Ok(())
}
```

For conformer generation alone, use `ModelConfig::conformations("ckpt/Joint_all_v6.2.ckpt")` to skip loading PoseRanker.

See the [command-line guide](../README.md) for installation, inputs, outputs, and GPU kernel compilation.
