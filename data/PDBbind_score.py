"""Build and sample docked poses of native protein–ligand pairs."""

import copy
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
from data.utils import CPIdata, Molecule, ProteinData, get_confs_from_coords, keep_fields
from models.utils import load_toml_cfg
from scripts.docking_utils import pred_confs


class PDBbind_score(Dataset):
    def __init__(
        self,
        root,
        split="train",
        radius_cutoff=4.0,
        excluded_indices=None,
    ) -> None:
        assert split in ["train", "valid", "test"], (
            f"Unsupported split: {split}. Must be 'train', 'valid', or 'test'."
        )
        self.split = split
        self.radius_cutoff = radius_cutoff

        print(f"Loading PDBbind pose ranker {split} dataset.")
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
        excluded = set(excluded_indices or [])
        self._cache_indices = [i for i in range(cache_length) if i not in excluded]
        self._length = len(self._cache_indices)
        if excluded:
            print(f"Excluded {len(excluded)} records from {self.split}")
        env.close()

    def len(self):
        return self._length

    @property
    def raw_file_names(self) -> List[str]:
        return ["./"]

    @property
    def processed_file_names(self):
        return [os.path.join("pose_ranker", self.split, "positive.lmdb")]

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

        ligand_data = Molecule(**data.ligand_data)
        protein_data = ProteinData(**data.protein_data)

        ligand_data.remove_hydrogens()
        protein_data.remove_hydrogens()

        data_list = []
        subset_size = 10
        for conf_idx in torch.randperm(121)[:subset_size]:
            cpi_data = CPIdata.from_pair(ligand_data, protein_data)
            cpi_data.update_ligand_pos(ligand_data.confs_pos[conf_idx])
            cpi_data.y = 1 - torch.tanh(data.rmsds[conf_idx].unsqueeze(-1) / 3)
            cpi_data.y = torch.nan_to_num(cpi_data.y, nan=0.0)
            data_list.append(copy.copy(cpi_data))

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
        from scripts.docking_utils import calc_rmsd

        print(f"Processing PDBbind pose ranker {self.split} dataset...")
        print("Note: this dataset is built from PDBbind2020 dataset!")

        from data.PDBbind2020 import PDBbind2020

        test_dataset = PDBbind2020(
            self.root, self.split, mode="inference"
        )

        GPU_IDS = load_toml_cfg("config/Joint/Joint_all.toml").device.gpus

        task_queue = mp.Queue()
        result_queue = mp.Queue()

        # ---------------------------------
        # Start GPU workers
        # ---------------------------------
        gpu_processes = []
        for gpu_id in tqdm(GPU_IDS, desc="Starting GPU workers"):
            p = mp.Process(
                target=gpu_worker, args=(gpu_id, test_dataset, task_queue, result_queue)
            )
            p.start()
            gpu_processes.append(p)

        for idx in range(len(test_dataset)):
            task_queue.put(idx)

        for _ in GPU_IDS:
            task_queue.put(None)

        data_list = []
        for _ in tqdm(range(len(test_dataset))):
            item = pickle.loads(result_queue.get())

            if item is None:
                continue

            idx, pred = item
            if pred is None or "pred_coords" not in pred:
                print(
                    f"Skip complex idx={idx} because pred_coords is missing. pred keys: {list(pred.keys()) if isinstance(pred, dict) else pred}"
                )
                continue

            ligand_data, protein_data = test_dataset[idx]
            gt_mol = ligand_data.mol

            pred_coords = pred["pred_coords"].view(120, -1, 3)
            pred_mols = get_confs_from_coords(ligand_data.mol, pred_coords)
            rmsds = [
                calc_rmsd(pred_mols[i], gt_mol, remove_Hs=True)
                for i in range(len(pred_mols))
            ]
            confs_pos = torch.cat([pred_coords, ligand_data.pos.unsqueeze(0)], dim=0)
            rmsds.append(0.0)
            ligand_data.confs_pos = confs_pos
            rmsds = torch.tensor(rmsds)

            del protein_data.path
            data_new = Data(
                ligand_data=ligand_data, protein_data=protein_data, rmsds=rmsds
            )
            data_list.append(data_new)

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
            data = test_dataset[idx]

            pred_coords = []

            pred_ligand_center_0 = pred_confs(
                data,
                device,
                num_confs=40,
                pocket="ligand_center",
                docking_cfg=docking_joint_cfg,
            )
            pred_coords.append(pred_ligand_center_0["pred_coords"].detach().cpu())
            del pred_ligand_center_0
            torch.cuda.empty_cache()

            pred_pocket_center_0 = pred_confs(
                data,
                device,
                num_confs=40,
                pocket="pocket_center",
                docking_cfg=docking_joint_cfg,
            )
            pred_coords.append(pred_pocket_center_0["pred_coords"].detach().cpu())
            del pred_pocket_center_0
            torch.cuda.empty_cache()

            pred_blind_0 = pred_confs(
                data,
                device,
                num_confs=40,
                pocket="blind",
                docking_cfg=docking_joint_cfg,
                pocket_cfg=docking_joint_cfg,
                pocket_ranker_cfg=docking_joint_cfg,
            )
            pred_coords.append(pred_blind_0["pred_coords"].detach().cpu())
            del pred_blind_0
            torch.cuda.empty_cache()

            pred_coords = torch.cat(pred_coords, dim=0)

            result_queue.put(pickle.dumps((idx, {"pred_coords": pred_coords})))

        except Exception as e:
            traceback.print_exc()
            print(f"Error in GPU worker {gpu_id}: {e}")
            result_queue.put(pickle.dumps((idx, {"error": str(e)})))


if __name__ == "__main__":
    root = load_toml_cfg("config/PDBbind/Pose_ranker.toml").dataset.path
    PDBbind_score(root, "test")
    PDBbind_score(root, "train")
    PDBbind_score(root, "valid")
