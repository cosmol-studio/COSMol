# Training data and caches

Dataset files and training caches use `./datasets/` by default. Set the dataset `path` fields in the model TOML files to use another location. Benchmark CSV inputs and virtual-screening libraries are described in [reproduce/README.md](../reproduce/README.md).

## PDBbind2020

Prepare the original PDBbind2020 files and the supplied benchmark split lists under:

```text
datasets/PDBbind2020/
├── raw/
│   ├── index/
│   │   ├── INDEX_general_PL_name.2020
│   │   └── INDEX_general_PL_data.2020
│   ├── v2020-other-PL/<pdb_id>/
│   │   ├── <pdb_id>_protein.pdb
│   │   ├── <pdb_id>_ligand.sdf
│   │   └── <pdb_id>_ligand.mol2
│   ├── timesplit_no_lig_overlap_val
│   ├── timesplit_test
│   └── timesplit_test_no_rec_overlap
└── processed/
```

Copy the provided [split lists](../reproduce/splits/PDBbind2020) into the raw dataset directory:

```bash
cp reproduce/splits/PDBbind2020/* datasets/PDBbind2020/raw/
```

`data/PDBbind2020.py` and `data/PDBbind2020_pocket.py` build the docking and pocket caches in `processed/` when needed. Both use the `train`, `valid` and `test` splits.

### Pose ranker

When pose-ranker training starts, each dataset automatically builds its missing cache using the docking model and devices in `config/Joint/Joint_all.toml`. Later runs reuse the caches under `processed/pose_ranker/<split>/`.

For each native pair, the positive dataset generates 40 poses each with the ligand centroid, the supplied pocket and blind docking, then adds the crystal pose. The negative dataset randomly selects four other ligands from the same split and docks each ten times in the receptor's supplied pocket. If docking fails, it tries the next ligand in the random permutation.

## GEOM conformers

Place the GEOM/SDEGen raw files `train_data_39k.pkl`, `val_data_5k.pkl`, and `test_data_200.pkl` under `datasets/GEOM_SDEGen/raw/`. Explicit hydrogens are retained for conformer generation. Construct these caches with the cosmolkit version specified in `requirements.in`.

## scPDB and pocket benchmarks

The standalone pocket model uses `datasets/Sc_pdb_pocket/` with splits `train`, `valid`, `coach420`, `holo4k` and `pdbbind2020`.

Pocket evaluation also requires the original receptor files at `raw/<split>/raw/<sample_id>/protein.pdb`. These receptors must share the coordinate frame of the ligands stored in the cache.

## Training

Select GPUs and dataset paths in the configuration before running:

```bash
python scripts/train.py -c config/Joint/Joint_all.toml
python scripts/train.py -c config/PDBbind/Pose_ranker.toml
python scripts/train.py -c config/PDBbind/Sc_pdb_pocket_joint.toml
```

Training logs are written to `./logs/`. Checkpoints are saved every five epochs and all periodic checkpoints are retained. After training, the final checkpoint is exported to `paths.checkpoint`; if that file already exists, the export receives a `-vN` suffix. Set `paths.resume_from` to a checkpoint path to resume training. Use `WANDB_MODE=offline` to save W&B logs locally.
