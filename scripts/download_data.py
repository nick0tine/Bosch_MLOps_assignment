#!/usr/bin/env python
"""
Download Kaggle Multimodal Iris-Fingerprint dataset.
Requires: kaggle CLI installed + API token in ~/.kaggle/kaggle.json
"""

import os
import subprocess
import sys
from pathlib import Path

DATASET_SLUG = "ninadmehendale/multimodal-iris-fingerprint-biometric-data"
DATA_DIR = Path("data/raw")

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    print("📥 Downloading dataset...")
    try:
        subprocess.run([
            "kaggle", "datasets", "download", 
            f"-d{ DATASET_SLUG }",
            "-p", str(DATA_DIR)
        ], check=True)
        print("✅ Dataset downloaded to data/raw/")
        print("💡 Unzip if needed: unzip data/raw/*.zip -d data/raw/")
    except subprocess.CalledProcessError:
        print("❌ Kaggle download failed.")
        print("🔧 Setup instructions:")
        print("1. pip install kaggle")
        print("2. kaggle datasets download -d ninadmehendale/multimodal-iris-fingerprint-biometric-data")
        print("3. Unzip to data/raw/")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ kaggle CLI not found. Install with: pip install kaggle")
        print("Then setup API token: https://www.kaggle.com/settings/account")
        sys.exit(1)

if __name__ == "__main__":
    main()
