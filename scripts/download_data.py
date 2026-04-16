#!/usr/bin/env python
"""
Download Kaggle Multimodal Iris-Fingerprint dataset.
Requires: kaggle CLI installed + API token in ~/.kaggle/kaggle.json

Environment variables:
    KAGGLE_DATASET_SLUG  Override the default Kaggle dataset slug
                         (default: ninadmehendale/multimodal-iris-fingerprint-biometric-data)
    DATA_RAW_DIR         Override the local destination directory (default: data/raw)
"""

import glob
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List

DEFAULT_DATASET_SLUG = "ninadmehendale/multimodal-iris-fingerprint-biometric-data"
DATASET_SLUG = os.getenv("KAGGLE_DATASET_SLUG", DEFAULT_DATASET_SLUG)
DATA_DIR = Path(os.getenv("DATA_RAW_DIR", "data/raw"))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Define modality directories upfront — used in both the organisation step
    # and the validation step at the end, even on a rerun where organisation is skipped.
    fp_dir = DATA_DIR / "fingerprint"
    il_dir = DATA_DIR / "iris_left"
    ir_dir = DATA_DIR / "iris_right"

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

        # Auto-unzip and organize
        zip_paths = list(DATA_DIR.glob("multimodal-*.zip"))
        if not zip_paths:
            print("⚠️ No zip file found, assuming already extracted.")
        else:
            zip_path = zip_paths[0]
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(DATA_DIR)
            print(f"✅ Unzipped {zip_path}")

        # Organize to flat modality dirs
        nested_dir = DATA_DIR / "IRIS and FINGERPRINT DATASET"
        if nested_dir.exists():
            fp_dir.mkdir(exist_ok=True)
            il_dir.mkdir(exist_ok=True)
            ir_dir.mkdir(exist_ok=True)

            subject_count = 0
            for id_path in sorted(nested_dir.iterdir()):
                if not id_path.is_dir():
                    continue
                subject_id = id_path.name
                if not subject_id.isdigit():
                    continue

                # Fingerprint: first BMP/BMP
                fp_subdir = id_path / "Fingerprint"
                fp_files = []
                if fp_subdir.exists():
                    fp_files = glob.glob(str(fp_subdir / "*.BMP")) + glob.glob(str(fp_subdir / "*.bmp"))
                if fp_files:
                    first_fp = sorted(fp_files)[0]
                    shutil.copy2(first_fp, fp_dir / f"{subject_id}.bmp")
                    subject_count += 1

                # Iris left
                left_subdir = id_path / "left"
                left_files = glob.glob(str(left_subdir / "*.bmp")) if left_subdir.exists() else []
                if left_files:
                    first_left = sorted(left_files)[0]
                    shutil.copy2(first_left, il_dir / f"{subject_id}.bmp")

                # Iris right
                right_subdir = id_path / "right"
                right_files = glob.glob(str(right_subdir / "*.bmp")) if right_subdir.exists() else []
                if right_files:
                    first_right = sorted(right_files)[0]
                    shutil.copy2(first_right, ir_dir / f"{subject_id}.bmp")

            # Cleanup
            shutil.rmtree(nested_dir)
            if zip_paths:
                zip_path.unlink()

            print(f"✅ Organized {subject_count} subjects to flat modality directories.")
        else:
            print("⚠️ No nested dataset dir found, skipping organization.")

        # Validation
        if not fp_dir.exists():
            print("⚠️ Modality directories not found — organisation may have been skipped.")
        else:
            fp_count = len(list(fp_dir.glob("*.bmp")))
            il_count = len(list(il_dir.glob("*.bmp")))
            ir_count = len(list(ir_dir.glob("*.bmp")))
            print(f"📊 Validation: FP={fp_count}, Left={il_count}, Right={ir_count}")
            if fp_count > 0 and il_count == fp_count and ir_count == fp_count:
                print("✅ Structure validation passed!")
            else:
                print("⚠️ Structure validation warning: Counts mismatch.")

    except subprocess.CalledProcessError:
        print("❌ Kaggle download failed.")
        print("🔧 Setup: pip install kaggle; setup API token.")
        sys.exit(1)
    except FileNotFoundError:
        print("❌ kaggle CLI not found. pip install kaggle")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Processing error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
