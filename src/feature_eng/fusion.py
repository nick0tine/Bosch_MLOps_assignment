"""Feature fusion for multimodal biometrics: Dataset + transforms for trainer.

Two Dataset implementations are available, controlled by ``cfg.feature_eng.streaming``:

    False (default)  —  ``BiometricDataset``
        Reads the entire Parquet manifest into a pandas DataFrame at construction
        time.  Fast random access; suitable when the dataset fits in RAM.

    True             —  ``StreamingBiometricDataset``
        Iterates over Parquet row-groups without loading the full manifest into
        memory.  Suited for datasets that exceed available RAM.  Requires a
        DataLoader with ``shuffle=False`` (or an external shuffle step).
"""

import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, IterableDataset, random_split
from torchvision import transforms

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Standard (in-memory) Dataset
# ---------------------------------------------------------------------------

class BiometricDataset(Dataset):
    """
    Multimodal Dataset: loads all 3 modality paths from a preprocessed Parquet manifest.

    Labels are derived from the ``id`` field: ``label = int(id) - 1``  (0-indexed).
    When ``manifest_path`` is None a single dummy row is used — safe for transform
    extraction without a real dataset.
    """

    def __init__(
        self,
        manifest_path: Optional[str],
        split: str = "train",
        img_size_iris: int = 64,
        img_size_fp: int = 128,
    ):
        if manifest_path is None:
            self.root_dir = Path(".")
            self.df = pd.DataFrame({"label": [0]})
        else:
            self.root_dir = Path(manifest_path).parent
            table = pq.read_table(manifest_path)
            self.df = table.to_pandas()
            # Filter to requested split; fall back to all rows if split column absent
            if "split" in self.df.columns:
                split_df = self.df[self.df["split"] == split].reset_index(drop=True)
                if split_df.empty:
                    log.warning(
                        "No rows found for split='%s' in manifest — using all rows.", split
                    )
                else:
                    self.df = split_df
            # Only filter out error rows when the column exists
            if "status" in self.df.columns:
                before = len(self.df)
                self.df = self.df[self.df["status"] != "error"].reset_index(drop=True)
                if before - len(self.df):
                    log.warning(
                        "Dropped %d error-status rows from manifest.", before - len(self.df)
                    )
            
            if "id" in self.df.columns:
                # Keep only strictly positive numeric IDs (labels use int(id)-1)
                before_ids = len(self.df)
                id_numeric = pd.to_numeric(self.df["id"], errors="coerce")
                valid_ids = id_numeric.notna() & (id_numeric > 0)
                self.df = self.df[valid_ids].reset_index(drop=True)
                dropped_ids = before_ids - len(self.df)
                if dropped_ids > 0:
                    log.warning(
                        "Dropped %d rows with invalid/non-positive ID values.", dropped_ids
                    )

                if len(self.df) > 0:
                    self.df["label"] = pd.to_numeric(self.df["id"], errors="coerce").astype(int) - 1
                else:
                    log.error("No valid positive numeric IDs found in manifest - cannot create dataset.")

        self.transform_iris = transforms.Compose([
            transforms.Resize((img_size_iris, img_size_iris)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self.transform_fp = transforms.Compose([
            transforms.Resize((img_size_fp, img_size_fp)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        il_path = self.root_dir / row["iris_left_path"]
        ir_path = self.root_dir / row["iris_right_path"]
        fp_path = self.root_dir / row["fingerprint_path"]

        il_img = Image.open(il_path).convert("L")
        ir_img = Image.open(ir_path).convert("L")
        fp_img = Image.open(fp_path).convert("RGB")

        return {
            "iris_left_img": self.transform_iris(il_img),
            "iris_right_img": self.transform_iris(ir_img),
            "fingerprint_img": self.transform_fp(fp_img),
            "label": torch.tensor(int(self.df.iloc[idx]["label"]), dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Streaming (row-group) Dataset — no full-manifest RAM requirement
# ---------------------------------------------------------------------------

class StreamingBiometricDataset(IterableDataset):
    """
    Memory-efficient streaming Dataset backed by PyArrow row-group iteration.

    Reads one Parquet row-group at a time, yielding samples without ever loading
    the full manifest into memory.  Ideal for petabyte-scale datasets where the
    manifest itself can be hundreds of GBs.

    Limitations:
        - Does not support random access (use a DataLoader with ``shuffle=False``).
        - For shuffled training, pre-shuffle the Parquet file or use an external
          shuffle buffer (e.g. ``ray.data`` random_shuffle before writing).

    Args:
        manifest_path:  Path to the processed_manifest.parquet file.
        split:          Which split to yield ('train', 'val', or 'test').
        img_size_iris:  Resize target for iris images.
        img_size_fp:    Resize target for fingerprint images.
        row_group_size: Number of rows fetched from Parquet per batch.
                        Larger values reduce I/O overhead; smaller values reduce
                        peak memory.
    """

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        img_size_iris: int = 64,
        img_size_fp: int = 128,
        row_group_size: int = 512,
    ):
        self.manifest_path = manifest_path
        self.root_dir = Path(manifest_path).parent
        self.split = split
        self.row_group_size = row_group_size

        self.transform_iris = transforms.Compose([
            transforms.Resize((img_size_iris, img_size_iris)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        self.transform_fp = transforms.Compose([
            transforms.Resize((img_size_fp, img_size_fp)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        pf = pq.ParquetFile(self.manifest_path)
        for batch in pf.iter_batches(batch_size=self.row_group_size):
            df = batch.to_pandas()
            if "split" in df.columns:
                df = df[df["split"] == self.split]
            if "status" in df.columns:
                df = df[df["status"] != "error"]
            for _, row in df.iterrows():
                try:
                    row_id = pd.to_numeric(row.get("id"), errors="coerce")
                    if pd.isna(row_id) or int(row_id) <= 0:
                        log.warning("Skipping sample with invalid/non-positive id=%s during streaming", row.get("id"))
                        continue
                    il_img = Image.open(self.root_dir / row["iris_left_path"]).convert("L")
                    ir_img = Image.open(self.root_dir / row["iris_right_path"]).convert("L")
                    fp_img = Image.open(self.root_dir / row["fingerprint_path"]).convert("RGB")
                    yield {
                        "iris_left_img": self.transform_iris(il_img),
                        "iris_right_img": self.transform_iris(ir_img),
                        "fingerprint_img": self.transform_fp(fp_img),
                        "label": torch.tensor(int(row_id) - 1, dtype=torch.long),
                    }
                except Exception as exc:  # noqa: BLE001
                    log.warning("Skipping sample id=%s during streaming: %s", row.get("id"), exc)


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def create_dataloaders(
    manifest_path: str,
    batch_size: int = 8,
    num_workers: int = 4,
    split_ratios: Optional[Dict[str, float]] = None,
    streaming: bool = False,
) -> Dict[str, DataLoader]:
    """
    Build train/val DataLoaders from a processed Parquet manifest.

    Args:
        manifest_path:  Path to ``processed_manifest.parquet``.
        batch_size:     Samples per batch.
        num_workers:    DataLoader worker processes.  Set 0 for single-process
                        loading (needed on Windows / when debugging).
        split_ratios:   ``{"train": 0.8, "val": 0.2}`` — used only in non-streaming mode.
        streaming:      When True, use ``StreamingBiometricDataset`` (no RAM ceiling).
                        When False (default), load full manifest into ``BiometricDataset``.

    Returns:
        Dict with keys ``"train"`` and ``"val"``, each a ``DataLoader``.
    """
    if split_ratios is None:
        split_ratios = {"train": 0.8, "val": 0.2}

    if streaming:
        # Streaming mode: separate split by Parquet filter
        log.info("DataLoader mode: streaming IterableDataset")
        train_ds = StreamingBiometricDataset(manifest_path, split="train")
        val_ds = StreamingBiometricDataset(manifest_path, split="val")
        # num_workers=0 by default for IterableDataset to avoid spawn issues
        _w = max(0, num_workers)
        return {
            "train": DataLoader(train_ds, batch_size=batch_size, num_workers=_w),
            "val": DataLoader(val_ds, batch_size=batch_size, num_workers=_w),
        }

    # Standard (in-memory) mode
    log.info("DataLoader mode: in-memory BiometricDataset")
    full_dataset = BiometricDataset(manifest_path)
    train_size = int(len(full_dataset) * split_ratios["train"])
    val_size = len(full_dataset) - train_size

    if train_size == 0 or val_size == 0:
        log.warning(
            "Dataset size=%d is too small for split ratios %s. "
            "Returning same data for train and val.",
            len(full_dataset), split_ratios,
        )
        return {
            "train": DataLoader(full_dataset, batch_size=batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=True),
            "val": DataLoader(full_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True),
        }

    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    return {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            num_workers=num_workers, pin_memory=True),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=True),
    }

