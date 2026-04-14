"""PyTorch replica of Keras multimodal model from notebook.
Fingerprint: MobileNetV2 pretrained frozen + GAP.
Iris Left/Right: Shared CNN (Conv16, Conv32, GAP).
Fusion: Concat → Dense128 ReLU Dropout → num_classes.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class IrisCNN(nn.Module):
    """Shared CNN for iris (grayscale 64x64 → 128-d). Matches Keras."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.global_pool(x).flatten(1)
        x = self.fc(x)
        return x


class FingerprintNet(nn.Module):
    """MobileNetV2 for fingerprint (RGB → 256-d GAP). Frozen backbone."""
    def __init__(self):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        # Freeze backbone, GAP + FC
        for param in backbone.parameters():
            param.requires_grad = False
        self.backbone = backbone.features
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, 256)  # MobileNetV2 classifier input

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.global_pool(x).flatten(1)
        x = self.fc(x)
        return x


class BiometricFusionModel(nn.Module):
    """Full 3-input fusion model matching Keras notebook."""
    def __init__(
        self,
        num_classes: int = 45,  # 45 subjects
        dropout: float = 0.5,
    ):
        super().__init__()
        self.iris_left_net = IrisCNN()
        self.iris_right_net = IrisCNN()
        self.fp_net = FingerprintNet()
        self.classifier = nn.Sequential(
            nn.Linear(256 + 128 + 128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        iris_left_img: torch.Tensor,
        iris_right_img: torch.Tensor,
        fp_img: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor | tuple:
        il_emb = self.iris_left_net(iris_left_img)  # 1ch gray
        ir_emb = self.iris_right_net(iris_right_img)  # 1ch gray
        fp_emb = self.fp_net(fp_img)  # 3ch RGB
        fused = torch.cat([il_emb, ir_emb, fp_emb], dim=1)
        logits = self.classifier(fused)
        if return_embeddings:
            return logits, fused
        return logits


def build_model(num_classes: int = 45, checkpoint_path: Optional[str] = None) -> BiometricFusionModel:
    """Factory."""
    model = BiometricFusionModel(num_classes=num_classes)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
    return model

