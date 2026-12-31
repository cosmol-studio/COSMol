# Reproduce COSMol experiments

The [COSMol benchmarks](../README.md#benchmarks) report Rust inference results. The commands below use the Python implementation and the supplied benchmark manifests. Follow the [Python setup guide](../docs/python.md#setup) to install dependencies and download the weights.

Run all commands from the repository root. Select GPUs in [config/dock_config.toml](../config/dock_config.toml). The docking commands use 40 poses, 50 updates and FP16 docking. Pocket center prediction, pocket scoring and pose ranking use FP32 with TF32 disabled.

## Docking datasets

Keep the complex lists in the supplied CSV files and prepare the corresponding receptor and reference-ligand structures.

| Dataset | Manifest | Complexes | Input directory |
| --- | --- | ---: | --- |
| PDBbind2020 test | [PDBBind_test_set.csv](PDBBind_test_set.csv) | 363 | `./datasets/PDBbind2020/raw/v2020-other-PL` |
| Astex Diverse | [astex_diverse_set.csv](astex_diverse_set.csv) | 85 | `./datasets/Astex_Diverse/astex_diverse_set` |
| Astex Diverse (apo) | [astex_diverse_set_apo.csv](astex_diverse_set_apo.csv) | 85 | `./datasets/Astex_Diverse/astex_diverse_set` |
| PoseBusters | [posebusters_test_set.csv](posebusters_test_set.csv) | 308 | `./datasets/PoseBusters/posebusters_benchmark_set` |

The counts describe the manifests supplied in this repository. Paths inside each manifest are relative to its input directory. Each reference ligand must retain its crystallographic coordinates in the receptor's coordinate frame.

Docking evaluation requires a rank-1 prediction for every complex in the input CSV. Missing predictions stop evaluation with an error; success rates use the full CSV size as the denominator.

For **ligand-center docking**, `--use_ligand_center_as_pocket` sets the docking center to the reference ligand's heavy-atom centroid. For **blind docking**, the model predicts candidate sites from the full receptor. Both settings use the pose ranker to order the generated poses.

### PDBbind2020

Generate ligand-center predictions.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/PDBBind_test_set.csv \
  --input_dir ./datasets/PDBbind2020/raw/v2020-other-PL \
  --use_ligand_center_as_pocket --out_dir ./reproduce/results/pdbbind_center
```

Generate blind-docking predictions.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/PDBBind_test_set.csv \
  --input_dir ./datasets/PDBbind2020/raw/v2020-other-PL \
  --out_dir ./reproduce/results/pdbbind_blind
```

Evaluate each output directory.

```bash
python reproduce/evaluate_docking.py \
  --protein_ligand_csv reproduce/PDBBind_test_set.csv \
  --input_dir ./datasets/PDBbind2020/raw/v2020-other-PL \
  --out_dir ./reproduce/results/pdbbind_center

python reproduce/evaluate_docking.py \
  --protein_ligand_csv reproduce/PDBBind_test_set.csv \
  --input_dir ./datasets/PDBbind2020/raw/v2020-other-PL \
  --out_dir ./reproduce/results/pdbbind_blind
```

### Astex Diverse

Generate and evaluate ligand-center predictions.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/astex_diverse_set.csv \
  --input_dir ./datasets/Astex_Diverse/astex_diverse_set \
  --use_ligand_center_as_pocket --out_dir ./reproduce/results/astex_center

python reproduce/evaluate_docking.py \
  --protein_ligand_csv reproduce/astex_diverse_set.csv \
  --input_dir ./datasets/Astex_Diverse/astex_diverse_set \
  --out_dir ./reproduce/results/astex_center
```

Generate and evaluate blind-docking predictions.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/astex_diverse_set.csv \
  --input_dir ./datasets/Astex_Diverse/astex_diverse_set \
  --out_dir ./reproduce/results/astex_blind

python reproduce/evaluate_docking.py \
  --protein_ligand_csv reproduce/astex_diverse_set.csv \
  --input_dir ./datasets/Astex_Diverse/astex_diverse_set \
  --out_dir ./reproduce/results/astex_blind
```

#### COSMol apo docking and evaluation

Use the receptors listed in `astex_diverse_set_apo.csv` for blind docking with COSMol. Place these receptor files under `astex_diverse_predicted_structures/` inside the Astex input directory. The evaluation aligns the receptor and predicted ligand poses to the holo reference before calculating RMSD and PoseBusters validity.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/astex_diverse_set_apo.csv \
  --input_dir ./datasets/Astex_Diverse/astex_diverse_set \
  --out_dir ./reproduce/astex_diverse_set_apo_predictions

python reproduce/evaluate_apo_docking.py \
  --protein_ligand_csv reproduce/astex_diverse_set.csv \
  --protein_ligand_csv_apo reproduce/astex_diverse_set_apo.csv \
  --input_dir ./datasets/Astex_Diverse/astex_diverse_set \
  --out_dir ./reproduce/astex_diverse_set_apo_predictions
```

### PoseBusters

Generate and evaluate ligand-center predictions.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/posebusters_test_set.csv \
  --input_dir ./datasets/PoseBusters/posebusters_benchmark_set \
  --use_ligand_center_as_pocket --out_dir ./reproduce/results/posebusters_center

python reproduce/evaluate_docking.py \
  --protein_ligand_csv reproduce/posebusters_test_set.csv \
  --input_dir ./datasets/PoseBusters/posebusters_benchmark_set \
  --out_dir ./reproduce/results/posebusters_center
```

Generate and evaluate blind-docking predictions.

```bash
python scripts/dock.py -c config/dock_config.toml \
  --protein_ligand_csv reproduce/posebusters_test_set.csv \
  --input_dir ./datasets/PoseBusters/posebusters_benchmark_set \
  --out_dir ./reproduce/results/posebusters_blind

python reproduce/evaluate_docking.py \
  --protein_ligand_csv reproduce/posebusters_test_set.csv \
  --input_dir ./datasets/PoseBusters/posebusters_benchmark_set \
  --out_dir ./reproduce/results/posebusters_blind
```

### Docking evaluation

The evaluator reads the five highest-ranked SDF files per complex. It reports Top-1 and Top-5 success rates for RMSD ≤ 1 Å and RMSD ≤ 2 Å, median RMSD, and the Top-1 PoseBusters pass rate. Review the reported failed-complex count alongside the evaluation denominator. PoseBusters is evaluated using version 0.4.5 with its `redock` configuration.

## Virtual screening

### Screening inputs

Prepare one directory per target under `./datasets/DEKOIS2` or `./datasets/DUDE-Z`.

```text
datasets/
├── DEKOIS2/
│   └── <target>/
│       ├── active_decoys.smi
│       └── protein/
│           ├── <target>_protein.pdb
│           └── <target>_ligand.mol2
└── DUDE-Z/
    └── <target>/
        ├── rec.crg.pdb
        ├── xtal-lig.pdb
        ├── ligands.smi
        └── decoys.smi
```

Each SMILES file contains one molecule per line, followed by its identifier. DEKOIS2 combines actives and decoys in `active_decoys.smi`, with IDs beginning with `BDB` for actives and `ZINC` for decoys. DUDE-Z labels follow the source file, with actives in `ligands.smi` and decoys in `decoys.smi`.

The reference ligand's heavy-atom centroid defines the docking center. Keep its coordinates in the receptor's coordinate frame.

### Generate docking poses and unbound conformers

```bash
python scripts/virtual_screening.py -c config/dock_config.toml \
  --data-root ./datasets/DEKOIS2 --out_dir ./reproduce/results/dekois2 \
  --unbound-support --num_confs 40 --unbound-num-confs 20 --seed 42

python scripts/virtual_screening.py -c config/dock_config.toml \
  --input-format dudez --data-root ./datasets/DUDE-Z \
  --out_dir ./reproduce/results/dudez \
  --unbound-support --num_confs 40 --unbound-num-confs 20 --seed 42
```

These commands generate the pose scores and conformations needed to evaluate the Ranker baseline and torsional support from the same screening run. The unbound update scale defaults to 2.0. Select `--ligand_batch_size` for the available GPU memory. Failed batches are split into smaller batches, and the actual batch sizes and peak memory are recorded per GPU.

### Evaluate the Ranker with and without torsional support

```bash
python scripts/evaluate_virtual_screening.py --vs-dir ./reproduce/results/dekois2 \
  --unbound-support --agg topk_mean --topk 15 \
  --cluster-threshold 3 --bandwidth 5 --support-exponent 0.11 --bedroc-alpha 80.5

python scripts/evaluate_virtual_screening.py --vs-dir ./reproduce/results/dudez \
  --unbound-support --agg topk_mean --topk 15 \
  --cluster-threshold 3 --bandwidth 5 --support-exponent 0.11 --bedroc-alpha 80.5
```

The evaluator reports `Ranker` and `Ranker + Q_T`. The baseline score R is the mean of the 15 highest Ranker scores among 40 poses. The evaluator clusters the top five poses by complete linkage at 3 Å and compares the torsions in the dominant cluster with those of 20 free conformers using a periodic kernel with a 5° bandwidth.

Within each target library, the evaluator ranks negative torsional surprisal in ascending order from 1, assigns ties their mean rank and divides each rank by the library size to obtain Q_T. Ligands without rotatable bonds receive Q_T = 0.5. The `rank` column follows the corrected score `R × max(Q_T, 10⁻⁶)^0.11` in descending order. Both benchmarks use these same defaults.

The reported metrics are AUROC, BEDROC with α = 80.5, and EF at 0.5%, 1%, and 5%. Targets require both active and decoy labels. Failed ligands cause evaluation to stop by default.

| Output under each screening directory | Contents |
| --- | --- |
| `evaluation/<target>/evaluated_scores.csv` | Per-ligand Ranker scores, torsional support and corrected scores |
| `evaluation/per_target_metrics.csv` | Metrics and evaluated ligand counts for each target and method |
| `evaluation/summary.csv` | Mean and median metrics across targets |
| `evaluation/evaluation.json` | Evaluation parameters |

To evaluate the Ranker baseline alone from an existing screening run, use

```bash
python scripts/evaluate_virtual_screening.py --vs-dir ./reproduce/results/dekois2 \
  --agg topk_mean --topk 15 --bedroc-alpha 80.5 \
  --output-dir ./reproduce/results/dekois2/evaluation_ranker
```

## Pocket prediction

Use the model trained on scPDB and the corresponding prepared benchmark caches. See [training data and cache layout](../data/README.md) for input requirements.

```bash
python scripts/pocket_eval.py --config config/PDBbind/Sc_pdb_pocket_joint.toml \
  --data-root ./datasets/Sc_pdb_pocket --split coach420 --device cuda:0
python scripts/pocket_eval.py --config config/PDBbind/Sc_pdb_pocket_joint.toml \
  --data-root ./datasets/Sc_pdb_pocket --split holo4k --device cuda:0
python scripts/pocket_eval.py --config config/PDBbind/Sc_pdb_pocket_joint.toml \
  --data-root ./datasets/Sc_pdb_pocket --split pdbbind2020 --device cuda:0
```

The evaluator reports DCC and DCA under the VN-EGNN-aligned protocol. Results are written under `./output/pocket_eval/`; use `--out-dir` to choose another directory. Model training and required caches are documented in [data/README.md](../data/README.md).
