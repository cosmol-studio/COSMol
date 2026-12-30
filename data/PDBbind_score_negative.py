"""Build and sample docked poses of mismatched protein–ligand pairs."""

import os
import pickle
import sys
import traceback
from typing import List

import lmdb
import torch
from torch_geometric.data import Batch, Data, Dataset
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from data.utils import CPIdata, Molecule, ProteinData, keep_fields, remove_fields
from models.utils import load_toml_cfg
from scripts.docking_utils import pred_confs


def normalize_pred_coords(pred_coords, num_confs: int, num_atoms: int):
    pred_coords = (
        pred_coords.detach().cpu()
        if torch.is_tensor(pred_coords)
        else torch.as_tensor(pred_coords)
    )
    if pred_coords.ndim == 3 and pred_coords.shape == (num_confs, num_atoms, 3):
        return pred_coords.float()
    if pred_coords.ndim == 2 and pred_coords.shape == (num_confs * num_atoms, 3):
        return pred_coords.view(num_confs, num_atoms, 3).float()
    raise ValueError(
        f"Invalid negative pred_coords shape {tuple(pred_coords.shape)}; "
        f"expected ({num_confs}, {num_atoms}, 3) or ({num_confs * num_atoms}, 3)"
    )


class PDBbind_score_negative(Dataset):
    def __init__(
        self,
        root,
        split="train",
        radius_cutoff=4.0,
        force_reload=False,
        excluded_indices=None,
    ) -> None:
        assert split in ["train", "valid", "test"], (
            f"Unsupported split: {split}. Must be 'train', 'valid', or 'test'."
        )
        self.split = split
        self.radius_cutoff = radius_cutoff
        self.excluded_indices = set(excluded_indices or [])

        print(f"Loading PDBbind pose negative {split} dataset.")
        super().__init__(root)

        env = lmdb.open(
            self.processed_paths[0],
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )
        with env.begin() as txn:
            cache_length = int(txn.get(b"__len__").decode())
        self._cache_indices = [
            i for i in range(cache_length) if i not in self.excluded_indices
        ]
        self._length = len(self._cache_indices)
        env.close()

    def len(self):
        return self._length

    @property
    def raw_file_names(self) -> List[str]:
        return ["./"]

    @property
    def processed_file_names(self):
        return [os.path.join("pose_ranker", self.split, "negative.lmdb")]

    def download(self) -> None:
        pass

    def _init_env(self):
        self.env = lmdb.open(
            self.processed_paths[0],
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=512,
        )

    def get(self, idx: int):
        if not hasattr(self, "env"):
            self._init_env()

        with self.env.begin() as txn:
            byteflow = txn.get(f"{self._cache_indices[idx]:08d}".encode())
            data = pickle.loads(byteflow)

        protein_data = ProteinData(**data.protein_data)
        protein_data.remove_hydrogens()

        data_list = []
        subset_size = 10
        candidates = [
            (int(ligand_idx), pose_idx)
            for ligand_idx in data.negative_complex
            if int(ligand_idx) not in self.excluded_indices
            for pose_idx in range(10)
        ]
        if len(candidates) < subset_size:
            raise ValueError(
                "Too few eligible negative poses after configured exclusions"
            )
        for selected in torch.randperm(len(candidates))[:subset_size]:
            ligand_idx, conf_sub_idx = candidates[int(selected)]

            with self.env.begin() as txn:
                byteflow = txn.get(f"{ligand_idx:08d}".encode())
                data_tmp = pickle.loads(byteflow)
                ligand_data_negative = Molecule(**data_tmp.ligand_data)
                ligand_data_negative.remove_hydrogens()
                ligand_data_negative = remove_fields(
                    ligand_data_negative,
                    [
                        "bounds",
                        "chirality",
                        "chirality_ligand",
                        "chiral_neighbors",
                        "chiral_neighbors_ligand",
                    ],
                )

            pred_coords = normalize_pred_coords(
                data.negative_complex[ligand_idx]["pred_coords"],
                num_confs=10,
                num_atoms=int(ligand_data_negative.x.size(0)),
            )
            cpi_data = CPIdata.from_pair(ligand_data_negative, protein_data)
            cpi_data.update_ligand_pos(pred_coords[conf_sub_idx])
            cpi_data.y = torch.tensor(0.0)
            data_list.append(cpi_data)

        batch = Batch.from_data_list(data_list)

        # batch = batch.extract_pocket_and_update_graph(
        #     cutoff=self.radius_cutoff, max_num_neighbors=999
        # )

        batch = keep_fields(
            batch,
            [
                "x",
                "pos",
                "chem_bond_index",
                "chem_bond_attr",
                "edge_index",
                "edge_vector",
                "edge_attr",
                "ligand_mask",
                "batch",
                "y",
            ],
        )

        return batch

    def process(self) -> None:
        import torch.multiprocessing as mp

        mp.set_start_method("spawn", force=True)

        print(f"Processing PDBbind_score {self.split} dataset...")
        print("Note: this dataset is built from PDBbind_2020 dataset!")

        from data.PDBbind2020 import PDBbind2020

        dataset = PDBbind2020(self.root, self.split, mode="inference")

        GPU_IDS = load_toml_cfg("config/Joint/Joint_all.toml").device.gpus

        task_queue = mp.Queue()
        result_queue = mp.Queue()

        # ---------------------------------
        # Start GPU workers
        # ---------------------------------
        gpu_processes = []
        for gpu_id in tqdm(GPU_IDS, desc="Starting GPU workers"):
            p = mp.Process(
                target=gpu_worker, args=(gpu_id, dataset, task_queue, result_queue)
            )
            p.start()
            gpu_processes.append(p)

        for idx in range(len(dataset)):
            task_queue.put(idx)

        for _ in GPU_IDS:
            task_queue.put(None)

        data_list = []
        old_indices_in_new_order = []
        for _ in tqdm(range(len(dataset))):
            item = pickle.loads(result_queue.get())

            if item is None:
                continue

            idx, negative_complex = item
            if "error" in negative_complex:
                print(
                    f"Skip complex idx={idx} because of error {negative_complex['error']}"
                )
                continue

            old_indices_in_new_order.append(idx)

            ligand_data, protein_data = dataset[idx]

            del protein_data.path
            data_new = Data(
                ligand_data=ligand_data,
                protein_data=protein_data,
                negative_complex=negative_complex["negative_complex"],
            )
            data_list.append(data_new)

        # old idx -> new idx
        old_to_new_idx = {
            old_idx: new_idx for new_idx, old_idx in enumerate(old_indices_in_new_order)
        }

        # rewrite negative_complex keys from old idx to new idx
        for data in data_list:
            new_negative_complex = {}
            for old_key, value in data.negative_complex.items():
                if isinstance(old_key, torch.Tensor):
                    old_key = int(old_key.item())
                else:
                    old_key = int(old_key)

                if old_key not in old_to_new_idx:
                    continue

                new_key = old_to_new_idx[old_key]
                new_negative_complex[new_key] = value

            data.negative_complex = new_negative_complex

        for p in gpu_processes:
            p.join()

        # ======================= LMDB 保存 =======================
        os.makedirs(os.path.dirname(self.processed_paths[0]), exist_ok=True)
        env = lmdb.open(self.processed_paths[0], map_size=1024**4)  # 1TB
        with env.begin(write=True) as txn:
            for idx, data in enumerate(tqdm(data_list)):
                txn.put(f"{idx:08d}".encode(), pickle.dumps(data))
            txn.put(b"__len__", str(len(data_list)).encode())
        env.sync()
        env.close()
        print(f"Data saved to {self.processed_paths[0]}")


def gpu_worker(gpu_id, test_dataset, task_queue, result_queue):
    """
    Each GPU worker:
    - loads model once
    - receives index
    - runs inference
    - sends result to CPU queue
    """
    device = torch.device(f"cuda:{gpu_id}")

    while True:
        idx = task_queue.get()
        docking_joint_cfg = load_toml_cfg("config/Joint/Joint_all.toml")

        # stop signal
        if idx is None:
            break

        try:
            ligand_data, protein_data = test_dataset[idx]

            negative_complex = {}

            all_indices = torch.arange(len(test_dataset))
            valid_indices = all_indices[all_indices != idx]
            shuffled_indices = valid_indices[torch.randperm(len(valid_indices))]

            target_num_negatives = 4
            success_count = 0

            for conf_idx in shuffled_indices:
                if success_count >= target_num_negatives:
                    break

                conf_idx = int(conf_idx.item())

                try:
                    ligand_data_negative, _ = test_dataset[conf_idx]
                    data_new = (ligand_data_negative, protein_data)

                    pred_aug = pred_confs(
                        data_new,
                        device,
                        num_confs=10,
                        pocket="pocket_center",
                        docking_cfg=docking_joint_cfg,
                        pocket_cfg=docking_joint_cfg,
                        pocket_ranker_cfg=docking_joint_cfg,
                    )

                    if "pred_coords" not in pred_aug:
                        continue

                    pred_coords = normalize_pred_coords(
                        pred_aug["pred_coords"],
                        num_confs=10,
                        num_atoms=int(ligand_data_negative.x.size(0)),
                    )
                    negative_complex[conf_idx] = {"pred_coords": pred_coords}
                    success_count += 1

                    del pred_aug
                    torch.cuda.empty_cache()

                except Exception as e:
                    print(
                        f"[GPU {gpu_id}] negative sample failed for idx={idx}, conf_idx={conf_idx}: {e}"
                    )
                    traceback.print_exc()
                    torch.cuda.empty_cache()
                    continue

            result_queue.put(
                pickle.dumps((idx, {"negative_complex": negative_complex}))
            )
        except Exception as e:
            traceback.print_exc()
            print(f"Error in GPU worker {gpu_id}: {e}")
            result_queue.put(pickle.dumps((idx, {"error": str(e)})))


if __name__ == "__main__":
    root = load_toml_cfg("config/PDBbind/Pose_ranker.toml").dataset.path
    PDBbind_score_negative(root, "test")
    PDBbind_score_negative(root, "train")
    PDBbind_score_negative(root, "valid")
