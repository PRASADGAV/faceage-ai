"""DualHeadDiscriminator: spectral-normalised backbone with real/fake and age classification heads."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils import spectral_norm


class SpectralConvBlock(nn.Module):
    """spectral_norm(Conv2d(stride=2)) → LeakyReLU(0.2)  [no BatchNorm]"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 4, padding: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            spectral_norm(
                nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=2, padding=padding, bias=True)
            ),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DualHeadDiscriminator(nn.Module):
    """Dual-head discriminator with spectral-normalised shared backbone.

    Architecture:
        Shared backbone (4 SpectralConvBlocks):
            3  → 64  → 128 → 256 → 512
            128×128 → 64×64 → 32×32 → 16×16 → 8×8

        Real/fake head:
            AdaptiveAvgPool2d(1) → Flatten → Linear(512, 1)

        Age head:
            AdaptiveAvgPool2d(1) → Flatten → Linear(512, 7)
    """

    def __init__(self, img_channels: int = 3, num_age_groups: int = 7) -> None:
        super().__init__()

        # ── Shared backbone ───────────────────────────────────────────────────
        self.backbone = nn.Sequential(
            SpectralConvBlock(img_channels, 64),   # 128×128 → 64×64
            SpectralConvBlock(64, 128),             #  64×64  → 32×32
            SpectralConvBlock(128, 256),            #  32×32  → 16×16
            SpectralConvBlock(256, 512),            #  16×16  →  8×8
        )

        # ── Real/fake head ────────────────────────────────────────────────────
        self.rf_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, 1),
        )

        # ── Age classification head ───────────────────────────────────────────
        self.age_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, num_age_groups),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: (B, 3, 128, 128) float32 in [-1, 1]

        Returns:
            rf_logits:  (B, 1)  — real/fake raw logits
            age_logits: (B, 7)  — age group raw logits

        Raises:
            ValueError: if x contains values outside [-1, 1]
        """
        if x.min().item() < -1.0 or x.max().item() > 1.0:
            raise ValueError(
                f"Input tensor values must be in [-1, 1], "
                f"got min={x.min().item():.4f}, max={x.max().item():.4f}"
            )

        features = self.backbone(x)          # (B, 512, 8, 8)
        rf_logits = self.rf_head(features)   # (B, 1)
        age_logits = self.age_head(features) # (B, 7)

        return rf_logits, age_logits
