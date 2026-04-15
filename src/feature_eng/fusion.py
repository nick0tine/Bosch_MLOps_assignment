"""Feature fusion for multimodal biometrics: Dataset + transforms for trainer."""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import pyarrow.parquet as pq
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

log = logging.getLogger(__name__)


class BiometricDataset(Dataset):
    """
    Multimodal Dataset: Loads 3 modality paths from preprocess manifest.
    Iris gray 1ch, FP RGB.
    Labels from subject id -1 for classification (0-44).
    """
    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        img_size_iris: int = 64,
        img_size_fp: int = 128,
    ):
        if manifest_path is None:
            self.root_dir = Path(".")
            self.df = pd.DataFrame({"label": [0]})
            self.transform_iris = transforms.Compose([])
            self.transform_fp = transforms.Compose([])
        else:
            self.root_dir = Path(manifest_path).parent
            table = pq.read_table(manifest_path)
            self.df = table.to_pandas()
            self.df = self.df[self.df["split"] == split].reset_index(drop=True)
            self.df["label"] = self.df["id"].astype(int) - 1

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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        il_path = self.root_dir / row["iris_left_path"]
        ir_path = self.root_dir / row["iris_right_path"]
        fp_path = self.root_dir / row["fingerprint_path"]

        il_img = Image.open(il_path).convert("L")
        ir_img = Image.open(ir_path).convert("L")
        fp_img = Image.open(fp_path).convert("RGB")

        il_tensor = self.transform_iris(il_img)
        ir_tensor = self.transform_iris(ir_img)
        fp_tensor = self.transform_fp(fp_img)

        label = torch.tensor(self.df.iloc[idx]["label"], dtype=torch.long)

        return {
            "iris_left_img": il_tensor,
            "iris_right_img": ir_tensor,
            "fingerprint_img": fp_tensor,
            "label": label,
        }


def create_dataloaders(
    manifest_path: str,
    batch_size: int = 8,
    num_workers: int = 4,
    split_ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, DataLoader]:
    """Factory for train/val loaders."""
    if split_ratios is None:
        split_ratios = {"train": 0.8, "val": 0.2}

    full_dataset = BiometricDataset(manifest_path)
    train_size = int(len(full_dataset) * split_ratios["train"])
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return {"train": train_loader, "val": val_loader}

