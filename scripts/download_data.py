#!/usr/bin/env python
"""
Download Kaggle Multimodal Iris-Fingerprint dataset.
Requires: kaggle CLI installed + API token in ~/.kaggle/kaggle.json

Environment variables:
    KAGGLE_DATASET_SLUG  Override the default Kaggle dataset slug
                         (default: ninadmehendale/multimodal-iris-fingerprint-biometric-data)
    DATA_RAW_DIR         Override the local destination directory (default: data/raw)
"""

import os
import subprocess
import sys
from pathlib import Path

DEFAULT_DATASET_SLUG = "ninadmehendale/multimodal-iris-fingerprint-biometric-data"
DATASET_SLUG = os.getenv("KAGGLE_DATASET_SLUG", DEFAULT_DATASET_SLUG)
DATA_DIR = Path(os.getenv("DATA_RAW_DIR", "data/raw"))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"📥 Downloading dataset: {DATASET_SLUG}")
    try:
        subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", DATASET_SLUG,
                "-p", str(DATA_DIR),
            ],
            check=True,
        )
        print(f"✅ Dataset downloaded to {DATA_DIR}/")
        print(f"💡 Unzip if needed: unzip {DATA_DIR}/*.zip -d {DATA_DIR}/")
    except subprocess.CalledProcessError:
        print("❌ Kaggle download failed.")
        print("🔧 Setup instructions:")
        print("  1. pip install kaggle")
        print(f"  2. kaggle datasets download -d {DATASET_SLUG} -p {DATA_DIR}")
        print(f"  3. Unzip to {DATA_DIR}/")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ kaggle CLI not found. Install with: pip install kaggle")
        print("Then set up your API token: https://www.kaggle.com/settings/account")
        sys.exit(1)

if __name__ == "__main__":
    main()
