"""UNetGenerator: U-Net architecture with age group embedding for face aging."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class EncoderBlock(nn.Module):
    """Conv2d(stride=2) → BatchNorm2d → LeakyReLU(0.2)"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 4, padding: int = 1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=2, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """ConvTranspose2d(stride=2) → BatchNorm2d → ReLU  [+ optional Dropout]"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 4,
        padding: int = 1,
        dropout: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=2, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(0.5))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class UNetGenerator(nn.Module):
    """U-Net style generator conditioned on target age group.

    Architecture follows the design spec channel progression exactly:

    Encoder:
      enc1: 3→64,   128×128 → 64×64
      enc2: 64→128,  64×64  → 32×32
      enc3: 128→256, 32×32  → 16×16
      enc4: 256→512, 16×16  →  8×8
      bottleneck: 512→512,   8×8  →  4×4

    Age embedding: nn.Embedding(7, 64), broadcast to 4×4, concat → 576ch at 4×4

    Decoder (skip concat before ConvTranspose2d, skip downsampled to match spatial):
      dec4: (576+512=1088)ch at 4×4 → 512ch at 8×8
      dec3: (512+256=768)ch  at 8×8 → 256ch at 16×16
      dec2: (256+128=384)ch  at 16×16 → 128ch at 32×32
      dec1: (128+64=192)ch   at 32×32 → 64ch  at 64×64
      out:  64ch at 64×64 → 3ch at 128×128, Tanh
    """

    def __init__(self, img_channels: int = 3, num_age_groups: int = 7, embed_dim: int = 64) -> None:
        super().__init__()

        self.num_age_groups = num_age_groups
        self.embed_dim = embed_dim

        # ── Encoder ──────────────────────────────────────────────────────────
        self.enc1 = EncoderBlock(img_channels, 64)    # 128×128 → 64×64
        self.enc2 = EncoderBlock(64, 128)             #  64×64  → 32×32
        self.enc3 = EncoderBlock(128, 256)            #  32×32  → 16×16
        self.enc4 = EncoderBlock(256, 512)            #  16×16  →  8×8

        # ── Bottleneck ────────────────────────────────────────────────────────
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
        )  # 8×8 → 4×4

        # ── Age Embedding ─────────────────────────────────────────────────────
        self.age_embedding = nn.Embedding(num_age_groups, embed_dim)

        # ── Decoder ───────────────────────────────────────────────────────────
        # Skip connections are concatenated before each ConvTranspose2d.
        # Encoder skip maps are downsampled (via adaptive avg pool) to match
        # the spatial size of the decoder input before concatenation.
        #
        # dec4: 576 (bn_cat) + 512 (enc4 pooled 4×4) = 1088 → 512, 4×4 → 8×8
        self.dec4 = DecoderBlock(576 + 512, 512, dropout=True)
        # dec3: 512 (d4) + 256 (enc3 pooled 8×8) = 768 → 256, 8×8 → 16×16
        self.dec3 = DecoderBlock(512 + 256, 256, dropout=True)
        # dec2: 256 (d3) + 128 (enc2 pooled 16×16) = 384 → 128, 16×16 → 32×32
        self.dec2 = DecoderBlock(256 + 128, 128)
        # dec1: 128 (d2) + 64 (enc1 pooled 32×32) = 192 → 64, 32×32 → 64×64
        self.dec1 = DecoderBlock(128 + 64, 64)

        # ── Output layer ──────────────────────────────────────────────────────
        # 64ch at 64×64 → 3ch at 128×128
        self.out_conv = nn.Sequential(
            nn.ConvTranspose2d(64, img_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: Tensor, age_label: Tensor) -> Tensor:
        """
        Args:
            x: (B, 3, 128, 128) float32 in [-1, 1]
            age_label: (B,) int64 in [0, 6]

        Returns:
            (B, 3, 128, 128) float32 in [-1, 1]

        Raises:
            ValueError: if age_label contains values outside [0, 6]
        """
        # Validate age labels before any computation
        if age_label.min().item() < 0 or age_label.max().item() > 6:
            bad = age_label[(age_label < 0) | (age_label > 6)][0].item()
            raise ValueError(f"age_label must be in [0, 6], got {bad}")

        # ── Encode ────────────────────────────────────────────────────────────
        e1 = self.enc1(x)          # (B, 64,  64, 64)
        e2 = self.enc2(e1)         # (B, 128, 32, 32)
        e3 = self.enc3(e2)         # (B, 256, 16, 16)
        e4 = self.enc4(e3)         # (B, 512,  8,  8)
        bn = self.bottleneck(e4)   # (B, 512,  4,  4)

        # ── Age embedding ─────────────────────────────────────────────────────
        age_emb = self.age_embedding(age_label)                          # (B, 64)
        age_emb = age_emb.unsqueeze(-1).unsqueeze(-1)                    # (B, 64, 1, 1)
        age_emb = age_emb.expand(-1, -1, bn.size(2), bn.size(3))        # (B, 64, 4, 4)
        bn_cat = torch.cat([bn, age_emb], dim=1)                        # (B, 576, 4, 4)

        # ── Decode with skip connections ──────────────────────────────────────
        # Each skip is downsampled to match the current decoder spatial size,
        # concatenated with the decoder feature map, then upsampled via ConvTranspose2d.

        # dec4: concat bn_cat (576ch, 4×4) with enc4 pooled to 4×4 (512ch) → 1088ch → 512ch at 8×8
        e4_pool = F.adaptive_avg_pool2d(e4, bn_cat.shape[2:])           # (B, 512, 4, 4)
        d4 = self.dec4(torch.cat([bn_cat, e4_pool], dim=1))             # (B, 512, 8, 8)

        # dec3: concat d4 (512ch, 8×8) with enc3 pooled to 8×8 (256ch) → 768ch → 256ch at 16×16
        e3_pool = F.adaptive_avg_pool2d(e3, d4.shape[2:])               # (B, 256, 8, 8)
        d3 = self.dec3(torch.cat([d4, e3_pool], dim=1))                 # (B, 256, 16, 16)

        # dec2: concat d3 (256ch, 16×16) with enc2 pooled to 16×16 (128ch) → 384ch → 128ch at 32×32
        e2_pool = F.adaptive_avg_pool2d(e2, d3.shape[2:])               # (B, 128, 16, 16)
        d2 = self.dec2(torch.cat([d3, e2_pool], dim=1))                 # (B, 128, 32, 32)

        # dec1: concat d2 (128ch, 32×32) with enc1 pooled to 32×32 (64ch) → 192ch → 64ch at 64×64
        e1_pool = F.adaptive_avg_pool2d(e1, d2.shape[2:])               # (B, 64, 32, 32)
        d1 = self.dec1(torch.cat([d2, e1_pool], dim=1))                 # (B, 64, 64, 64)

        # ── Output ────────────────────────────────────────────────────────────
        out = self.out_conv(d1)    # (B, 3, 128, 128)
        return out
