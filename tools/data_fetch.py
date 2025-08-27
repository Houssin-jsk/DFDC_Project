"""
data_fetch.py
----------------

Utility functions to fetch DFDC‑style datasets from multiple public sources
and unpack them into a local `data_dir`.  This module can be used
directly from notebooks to download a small sample, individual Kaggle
parts, or alternative deepfake datasets hosted on Hugging Face or
Zenodo.  It supports both API‑token and environment variable
authentication for Kaggle and requires no manual file uploads when
running on Google Colab.

Example usage in a Colab notebook:

```python
from tools.data_fetch import fetch_dataset

# choose the source and optionally a part index for Kaggle parts
VIDEO_ROOT = fetch_dataset(
    source="kaggle_train_sample",        # or: kaggle_part, hf_deepfakeface, hf_whab_deepfake, zenodo_deepfaketimit
    data_dir=DATA_DIR,
    part_index=0,
    kaggle_username=KAGGLE_USERNAME if KAGGLE_USERNAME else None,
    kaggle_key=KAGGLE_KEY if KAGGLE_KEY else None,
)
```

When the download completes, `fetch_dataset()` returns the path to a
folder containing both a `metadata.json` file and the associated video
files.  If no such folder is detected the original `data_dir` will be
returned.  See the functions below for more details on the supported
sources.

This file should not be modified by end users directly; instead,
choose the source via notebook parameters.
"""

from __future__ import annotations

import os
import json
import shutil
import subprocess
from typing import Optional

def _ensure_kaggle_auth(username: Optional[str], key: Optional[str]) -> None:
    """Write Kaggle credentials to ~/.kaggle/kaggle.json if provided.

    The Kaggle CLI expects a JSON file at ~/.kaggle/kaggle.json with
    your API token.  If `username` and `key` are provided explicitly
    they will override any existing credentials; otherwise the
    environment variables KAGGLE_USERNAME and KAGGLE_KEY will be used.
    """
    username = username or os.environ.get("KAGGLE_USERNAME")
    key = key or os.environ.get("KAGGLE_KEY")
    if not username or not key:
        # nothing to do – rely on existing kaggle.json or CLI auth
        return
    cred_dir = os.path.expanduser("~/.kaggle")
    os.makedirs(cred_dir, exist_ok=True)
    cred_path = os.path.join(cred_dir, "kaggle.json")
    with open(cred_path, "w") as f:
        json.dump({"username": username, "key": key}, f)
    os.chmod(cred_path, 0o600)

def _download_file(url: str, dest_path: str) -> None:
    """Download a remote file using curl or wget.

    This helper first tries to use `wget` then falls back to
    `curl` if wget is unavailable.  The download is silent by
    default.  Raises CalledProcessError on failure.
    """
    try:
        subprocess.check_call(["wget", "-q", "-O", dest_path, url])
    except (FileNotFoundError, subprocess.CalledProcessError):
        # fallback to curl
        subprocess.check_call(["curl", "-L", "-o", dest_path, url])

def _unpack_archive(archive_path: str, dest_dir: str) -> None:
    """Extract zip or tar archives into `dest_dir` then remove the archive."""
    if archive_path.endswith(".zip"):
        shutil.unpack_archive(archive_path, dest_dir)
    elif archive_path.endswith( (".tar", ".tar.gz", ".tgz", ".tar.bz2") ):
        import tarfile
        with tarfile.open(archive_path, "r:*") as tar:
            tar.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")
    os.remove(archive_path)

def _find_video_root(data_dir: str) -> str:
    """Search recursively for a folder containing metadata.json and videos."""
    for root, _, files in os.walk(data_dir):
        if "metadata.json" in files and any(f.lower().endswith((".mp4", ".avi")) for f in files):
            return root
    # fallback to top‑level directory
    return data_dir

def _fetch_kaggle(data_dir: str, source: str, part_index: int,
                  username: Optional[str], key: Optional[str]) -> str:
    """Download DFDC data using the Kaggle CLI.

    Parameters
    ----------
    data_dir: str
        Directory where archives will be downloaded and extracted.
    source: str
        One of 'kaggle_train_sample' or 'kaggle_part'.
    part_index: int
        Index of the part when `source` == 'kaggle_part'.
    username, key: Optional[str]
        Kaggle API credentials.  If not provided, environment variables
        are used.  When credentials are provided they are written to
        `~/.kaggle/kaggle.json`.

    Returns
    -------
    str
        Path to the directory containing metadata.json and videos.
    """
    _ensure_kaggle_auth(username, key)
    os.makedirs(data_dir, exist_ok=True)
    # Determine filename based on source
    if source == "kaggle_train_sample":
        filename = "train_sample.zip"
    elif source == "kaggle_part":
        filename = f"dfdc_train_part_{part_index:02d}.zip"
    else:
        raise ValueError(f"Unsupported Kaggle source: {source}")
    archive_path = os.path.join(data_dir, filename)
    # Skip download if the file already exists
    if not os.path.exists(archive_path):
        # Use Kaggle CLI to download the file
        # `-c` for competition, `-f` for specific file, `-p` for destination
        subprocess.check_call([
            "kaggle", "competitions", "download",
            "-c", "deepfake-detection-challenge",
            "-f", filename,
            "-p", data_dir
        ])
    # Unpack and clean up
    _unpack_archive(archive_path, data_dir)
    return _find_video_root(data_dir)

def _fetch_hf(repo_id: str, data_dir: str) -> str:
    """Download a Hugging Face dataset snapshot into `data_dir`.

    Uses `huggingface_hub.snapshot_download` to synchronise the
    repository locally without requiring credentials for public datasets.
    Returns the path where the dataset was downloaded.
    """
    from huggingface_hub import snapshot_download
    dest = os.path.join(data_dir, repo_id.replace("/", "__"))
    snapshot_download(
        repo_id,
        repo_type="dataset",
        local_dir=dest,
        local_dir_use_symlinks=False,
        ignore_patterns=["*.git*", "*.gitattributes"],
    )
    # attempt to locate metadata.json; fallback to dest
    return _find_video_root(dest)

def _fetch_zenodo(data_dir: str) -> str:
    """Download the DeepfakeTIMIT dataset from Zenodo.

    This function downloads the official archive from Zenodo and
    extracts it into `data_dir`.  The URL is hard‑coded to the
    publicly available record and may need updating if Zenodo
    changes.  Returns the path to the dataset folder.
    """
    os.makedirs(data_dir, exist_ok=True)
    url = "https://zenodo.org/record/4068244/files/DeepfakeTIMIT.tar.gz?download=1"
    archive_path = os.path.join(data_dir, "DeepfakeTIMIT.tar.gz")
    if not os.path.exists(archive_path):
        _download_file(url, archive_path)
    _unpack_archive(archive_path, data_dir)
    return _find_video_root(data_dir)

def fetch_dataset(
    source: str,
    data_dir: str,
    part_index: int = 0,
    kaggle_username: Optional[str] = None,
    kaggle_key: Optional[str] = None,
) -> str:
    """Unified interface to download DFDC‑like datasets.

    Parameters
    ----------
    source: str
        Which dataset to download.  Supported values:
        - "kaggle_train_sample": the DFDC sample dataset from Kaggle.
        - "kaggle_part": a specific DFDC train part from Kaggle;
          requires `part_index`.
        - "hf_deepfakeface": the DeepFakeFace dataset from Hugging Face.
        - "hf_whab_deepfake": the Whab/deepfake dataset from Hugging Face.
        - "zenodo_deepfaketimit": the DeepfakeTIMIT dataset from Zenodo.
    data_dir: str
        Destination directory where archives are downloaded and
        extracted.
    part_index: int, optional
        Index for the Kaggle DFDC train part (0–49).  Ignored for
        other sources.
    kaggle_username, kaggle_key: Optional[str]
        Kaggle API credentials.  If omitted, the environment variables
        KAGGLE_USERNAME and KAGGLE_KEY will be used.  Credentials are
        written to ~/.kaggle/kaggle.json automatically when needed.

    Returns
    -------
    str
        The absolute path to the folder containing `metadata.json` and
        corresponding videos.  If no such folder is found the
        original `data_dir` is returned.
    """
    source = source.lower()
    if source in {"kaggle_train_sample", "kaggle_part"}:
        return _fetch_kaggle(data_dir, source, part_index, kaggle_username, kaggle_key)
    elif source == "hf_deepfakeface":
        return _fetch_hf("OpenRL/DeepFakeFace", data_dir)
    elif source == "hf_whab_deepfake":
        return _fetch_hf("Whab/deepfake", data_dir)
    elif source == "zenodo_deepfaketimit":
        return _fetch_zenodo(data_dir)
    else:
        raise ValueError(f"Unknown data source: {source}")
