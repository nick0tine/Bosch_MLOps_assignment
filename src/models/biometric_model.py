"""PyTorch multimodal biometric model (iris + fingerprint fusion).
Architecture mirrors Kaggle Keras notebook: dual CNN backbones + dense fusion classifier.
Keeps original model arch as requested.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class IrisNet(nn.Module):
    """Iris image backbone."""

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # Remove FC
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.global_pool(x).flatten(1)
        x = self.fc(x)
        return x


class FingerprintNet(nn.Module):
    """Fingerprint image backbone."""

    def __init__(self):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # Remove FC
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.global_pool(x).flatten(1)
        x = self.fc(x)
        return x


class BiometricFusionModel(nn.Module):
    """
    Multimodal fusion model:
    - Iris branch -> 256-d
    - Fingerprint branch -> 256-d
    - Concatenate -> MLP classifier
    """

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.iris_net = IrisNet()
        self.fingerprint_net = FingerprintNet()

        self.classifier = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        iris_img: torch.Tensor,
        fingerprint_img: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        iris_emb = self.iris_net(iris_img)
        fp_emb = self.fingerprint_net(fingerprint_img)

        fused = torch.cat([iris_emb, fp_emb], dim=1)
        logits = self.classifier(fused)

        if return_embeddings:
            return logits, fused
        return logits


def build_model(num_classes: int = 2, checkpoint_path: Optional[str] = None) -> BiometricFusionModel:
    """Factory helper to build and optionally restore model checkpoint."""
    model = BiometricFusionModel(num_classes=num_classes)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
    return model
