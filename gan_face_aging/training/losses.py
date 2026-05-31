"""Loss functions: LSGAN losses, age classification loss, and identity loss."""

import torch
import torch.nn.functional as F
from torch import Tensor

from gan_face_aging.models.vgg_perceptual import VGGPerceptualLoss


def lsgan_generator_loss(fake_rf_logits: Tensor) -> Tensor:
    """Least-squares GAN generator loss.

    Computes MSE between fake discriminator logits and a tensor of ones,
    encouraging the generator to produce outputs the discriminator scores as real.

    Args:
        fake_rf_logits: (B, 1) raw real/fake logits for generated images.

    Returns:
        Scalar loss tensor: MSE(fake_rf_logits, ones_like(fake_rf_logits)).
    """
    targets = torch.ones_like(fake_rf_logits)
    return F.mse_loss(fake_rf_logits, targets)


def lsgan_discriminator_loss(real_rf_logits: Tensor, fake_rf_logits: Tensor) -> Tensor:
    """Least-squares GAN discriminator loss.

    Computes 0.5 * [MSE(real_logits, 1) + MSE(fake_logits, 0)], penalising the
    discriminator for misclassifying real images as fake and vice versa.

    Args:
        real_rf_logits: (B, 1) raw real/fake logits for real images.
        fake_rf_logits: (B, 1) raw real/fake logits for generated images.

    Returns:
        Scalar loss tensor: 0.5 * (MSE(real, 1) + MSE(fake, 0)).
    """
    real_targets = torch.ones_like(real_rf_logits)
    fake_targets = torch.zeros_like(fake_rf_logits)
    return 0.5 * (F.mse_loss(real_rf_logits, real_targets) + F.mse_loss(fake_rf_logits, fake_targets))


def age_classification_loss(age_logits: Tensor, age_labels: Tensor) -> Tensor:
    """Cross-entropy age classification loss.

    Args:
        age_logits: (B, 7) raw unnormalized age group scores from the discriminator.
        age_labels: (B,) integer age group indices in [0, 6].

    Returns:
        Scalar cross-entropy loss.
    """
    return F.cross_entropy(age_logits, age_labels)


def identity_loss(
    generated: Tensor,
    original: Tensor,
    vgg_loss: VGGPerceptualLoss,
    lambda_l1: float = 1.0,
    lambda_perc: float = 1.0,
) -> Tensor:
    """Combined L1 + perceptual identity preservation loss.

    Encourages the generator to preserve facial identity by penalising both
    pixel-level differences (L1) and high-level feature differences (VGG perceptual).

    Args:
        generated:   (B, 3, 128, 128) generated image tensor in [-1, 1].
        original:    (B, 3, 128, 128) original input image tensor in [-1, 1].
        vgg_loss:    Instantiated VGGPerceptualLoss module.
        lambda_l1:   Weight for the L1 pixel loss term (default 1.0).
        lambda_perc: Weight for the VGG perceptual loss term (default 1.0).

    Returns:
        Scalar loss tensor: lambda_l1 * L1(generated, original)
                            + lambda_perc * vgg_loss(generated, original).
    """
    l1 = F.l1_loss(generated, original)
    perc = vgg_loss(generated, original)
    return lambda_l1 * l1 + lambda_perc * perc
