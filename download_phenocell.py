"""Download the PhenoCell subset of the (gated) Kainmueller-Lab/PathoCell dataset
into ./PathoCell/data/phenocell/ so the notebook's relative paths resolve.

PREREQUISITES (one time, done by you in a terminal):
  1. Create/sign in to a HuggingFace account: https://huggingface.co/join
  2. Open https://huggingface.co/datasets/Kainmueller-Lab/PathoCell and click
     "Agree and access repository" to accept the gated-dataset terms.
  3. Authenticate this machine:  .venv/bin/hf auth login
     (paste a token from https://huggingface.co/settings/tokens - "read" scope)

Then run:  .venv/bin/python download_phenocell.py
"""
import os

# The Xet transfer backend currently errors on this repo
# ("Unable to parse string as hex hash value"); force the classic downloader.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download

REPO_ID = "Kainmueller-Lab/PathoCell"

# Only the phenocell subset -- everything the notebook loads lives under here.
ALLOW = [
    "data/phenocell/phenocell_lmdb/*",              # the LMDB database
    "data/phenocell/splits/phenocell_dataset_split.csv",
    "data/phenocell/label_dict.json",
    "data/phenocell/phenocell_info.csv",
]

if __name__ == "__main__":
    path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=ALLOW,
        local_dir="PathoCell",          # -> PathoCell/data/phenocell/...
    )
    print("Downloaded to:", path)
    print("Notebook expects: ./PathoCell/data/phenocell/phenocell_lmdb")
