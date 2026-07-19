"""Data ingestion for the PathoCell (phenocell) H&E dataset.

The dataset is stored as an LMDB database of tiles; each tile is a dict with
keys: ``tile_name``, ``sample_name``, ``image`` (3, 224, 224), ``semantic_mask``
(224, 224) and ``instance_mask`` (224, 224).
"""
import json
import os
import pickle

import lmdb
import pandas as pd
from torch.utils.data import Dataset

DEFAULT_BASE_PATH = "./PathoCell/data/phenocell"


class LMDBDataset(Dataset):
    """Read-only view over the tiles of one split, filtered by sample name."""

    def __init__(self, env, path, include_sample_names=None, include_tile_names=None):
        self.lmdb_path = path
        self.include_sample_names = include_sample_names
        self.include_tile_names = include_tile_names
        self.env = env
        self._filter_lmdb_indices()

    def _filter_lmdb_indices(self):
        with self.env.begin(write=False) as txn:
            include_keys = []
            cursor = txn.cursor()
            for key, value in cursor:
                data = pickle.loads(value)
                if self.include_tile_names is not None:
                    if data["tile_name"] in self.include_tile_names:
                        include_keys.append(key)
                        continue
                elif self.include_sample_names is not None:
                    if data["sample_name"] in self.include_sample_names:
                        include_keys.append(key)
                        continue
                else:
                    include_keys.append(key)
        self.lmdb_key_list = include_keys

    def __len__(self):
        return len(self.lmdb_key_list)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.lmdb_key_list):
            raise IndexError("Index out of range.")
        key = self.lmdb_key_list[idx]
        with self.env.begin(write=False) as txn:
            value = txn.get(key)
            if value is None:
                raise ValueError(f"No data found for key {key}")
            data = pickle.loads(value)
        # Normalize the image to [0, 1] if it isn't already.
        if data.get("image") is not None and data["image"].max() > 1:
            data["image"] = data["image"] / data["image"].max()
        return data


def load_datasets(base_path=DEFAULT_BASE_PATH):
    """Open the LMDB and return the train/valid/test splits.

    Returns
    -------
    datasets : dict[str, LMDBDataset]
        One LMDBDataset per split ("train", "valid", "test").
    label_dict : dict[int, str]
        Mapping from semantic-mask value to cell-type name.
    split_df : pandas.DataFrame
        The split table (sample_name -> train_test_val_split).
    """
    ds_path = os.path.join(base_path, "phenocell_lmdb")
    split_df = pd.read_csv(os.path.join(base_path, "splits", "phenocell_dataset_split.csv"))
    with open(os.path.join(base_path, "label_dict.json")) as f:
        label_dict = {int(k): v for k, v in json.load(f).items()}

    env = lmdb.open(ds_path, readonly=True, lock=False, readahead=False, meminit=False)

    datasets = {}
    for split in ("train", "valid", "test"):
        fovs = split_df[split_df["train_test_val_split"] == split]["sample_name"].tolist()
        datasets[split] = LMDBDataset(env=env, path=ds_path, include_sample_names=fovs)
    return datasets, label_dict, split_df
