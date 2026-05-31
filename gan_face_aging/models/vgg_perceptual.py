"""VGGPerceptualLoss: frozen VGG-16 feature extractor for perceptual similarity loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.models import vgg16, VGG16_Weights


class VGGPerceptualLoss(nn.Module):
    """Perceptual loss using frozen VGG-16 features up to relu3_3 (features[:16]).

    Both input tensors are expected to be in [-1, 1] (the training normalization
    convention). They are first denormalized to [0, 1] and then re-normalized
    with ImageNet statistics before being passed through the VGG backbone.
    """

    def __init__(self) -> None:
        super().__init__()

        # Load pretrained VGG-16 and keep only up to relu3_3 (index 15 inclusive)
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.features = nn.Sequential(*list(vgg.features.children())[:16])

        # Freeze all parameters — VGG is used as a fixed feature extractor
        for param in self.features.parameters():
            param.requires_grad = False

        # Register ImageNet normalization constants as buffers so they move
        # to the correct device automatically with .to(device)
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def _preprocess(self, x: Tensor) -> Tensor:
        """Denormalize from [-1, 1] → [0, 1], then apply ImageNet normalization."""
        x = x * 0.5 + 0.5          # [-1, 1] → [0, 1]
        x = (x - self.mean) / self.std  # ImageNet normalization
        return x

    def forward(self, generated: Tensor, target: Tensor) -> Tensor:
        """Compute perceptual loss between generated and target images.

        Args:
            generated: (B, 3, 128, 128) float32 tensor with values in [-1, 1].
            target:    (B, 3, 128, 128) float32 tensor with values in [-1, 1].

        Returns:
            Scalar MSE loss between relu3_3 feature maps of generated and target.
        """
        gen_input = self._preprocess(generated)
        tgt_input = self._preprocess(target)

        gen_features = self.features(gen_input)
        tgt_features = self.features(tgt_input)

        return F.mse_loss(gen_features, tgt_features)
