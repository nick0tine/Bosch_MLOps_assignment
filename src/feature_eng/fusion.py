"""Feature fusion for multimodal biometrics: Dataset + transforms for trainer."""

import logging
from pathlib import Path
from typing import Any, Dict, List

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from src.models.biometric_model import build_model  # For num_classes ref
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

log = logging.getLogger(__name__)

class BiometricDataset(Dataset):
    """
    Multimodal Dataset: Loads iris/fingerprint image paths from preprocess manifest.
    Applies transforms, fuses into dict for model.
    """
    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        transform_iris: transforms.Compose = None,
        transform_fp: transforms.Compose = None,
        img_size: int = 224,
    ):
        self.root_dir = Path(manifest_path).parent
        table = pq.read_table(manifest_path)
        self.df = table.to_pandas()
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)
        
        # Assume labels in manifest or dummy binary (extend as needed)
        self.df["label"] = 0  # Placeholder; load real labels from metadata
        
        self.transform_iris = transform_iris or transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet-ish
        ])
        self.transform_fp = transform_fp or transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        iris_path = self.root_dir / row["iris_path"]
        fp_path = self.root_dir / row["fingerprint_path"]
        
        # Load images (PIL -> tensor)
        iris_img = Image.open(iris_path).convert("RGB")
        fp_img = Image.open(fp_path).convert("RGB")
        
        iris_tensor = self.transform_iris(iris_img)
        fp_tensor = self.transform_fp(fp_img)
        
        label = row["label"]
        
        return {
            "iris_img": iris_tensor,
            "fingerprint_img": fp_tensor,
            "label": torch.tensor(label, dtype=torch.long),
        }

def create_dataloaders(
    manifest_path: str,
    batch_size: int = 32,
    num_workers: int = 8,
    split_ratios: Dict[str, float] = None,
) -> Dict[str, DataLoader]:
    """Factory for train/val loaders. Perf-optimized multiprocessing."""
    if split_ratios is None:
        split_ratios = {"train": 0.8, "val": 0.2}
    
    full_dataset = BiometricDataset(manifest_path)
    train_size = int(len(full_dataset) * split_ratios["train"])
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return {"train": train_loader, "val": val_loader}
