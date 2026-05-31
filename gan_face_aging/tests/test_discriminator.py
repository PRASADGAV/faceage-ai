"""Tests for DualHeadDiscriminator output shapes and input validation (Properties 7, 8)."""

import pytest
import torch
import torch.nn as nn
from torch.nn.utils.spectral_norm import SpectralNorm

from hypothesis import given, settings
from hypothesis import strategies as st

from gan_face_aging.models.discriminator import SpectralConvBlock, DualHeadDiscriminator


def _has_spectral_norm(module: nn.Module) -> bool:
    """Return True if the module has spectral normalization applied (via hook or weight_orig)."""
    # The legacy spectral_norm API registers a SpectralNorm forward pre-hook
    for hook in module._forward_pre_hooks.values():
        if isinstance(hook, SpectralNorm):
            return True
    # Also check for weight_orig attribute as a fallback indicator
    return hasattr(module, "weight_orig")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_discriminator() -> DualHeadDiscriminator:
    disc = DualHeadDiscriminator()
    disc.eval()
    return disc


def _valid_image_tensor(batch_size: int) -> torch.Tensor:
    """Return a random tensor in [-1, 1] of shape (B, 3, 128, 128)."""
    return torch.rand(batch_size, 3, 128, 128) * 2.0 - 1.0


# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 7: Discriminator output shapes are correct for all valid inputs
# Validates: Requirements 3.1, 3.2, 3.6
@given(batch_size=st.integers(min_value=1, max_value=4))
@settings(max_examples=20, deadline=None)
def test_discriminator_output_shapes(batch_size: int) -> None:
    """Property 7: For any batch in [-1,1], discriminator returns (B,1) and (B,7) without error."""
    disc = _make_discriminator()
    x = _valid_image_tensor(batch_size)
    with torch.no_grad():
        rf_logits, age_logits = disc(x)
    assert rf_logits.shape == (batch_size, 1), (
        f"Expected rf_logits shape ({batch_size}, 1), got {rf_logits.shape}"
    )
    assert age_logits.shape == (batch_size, 7), (
        f"Expected age_logits shape ({batch_size}, 7), got {age_logits.shape}"
    )


# Feature: gan-face-aging, Property 8: Discriminator rejects out-of-range input values
# Validates: Requirements 3.7
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    out_of_range_value=st.one_of(
        st.floats(min_value=1.001, max_value=10.0),
        st.floats(min_value=-10.0, max_value=-1.001),
    ),
)
@settings(max_examples=20, deadline=None)
def test_discriminator_rejects_out_of_range_input(batch_size: int, out_of_range_value: float) -> None:
    """Property 8: Discriminator raises ValueError for any tensor with a value outside [-1, 1]."""
    disc = _make_discriminator()
    # Start with a valid tensor, then inject one out-of-range value
    x = _valid_image_tensor(batch_size)
    x[0, 0, 0, 0] = out_of_range_value
    with pytest.raises(ValueError):
        with torch.no_grad():
            disc(x)


# ---------------------------------------------------------------------------
# Unit Tests — Architecture
# ---------------------------------------------------------------------------

class TestSpectralConvBlock:
    def test_has_spectral_norm_conv_and_leakyrelu(self) -> None:
        """SpectralConvBlock must contain a spectral-normalised Conv2d and LeakyReLU."""
        block = SpectralConvBlock(3, 64)
        module_types = [type(m) for m in block.block]
        assert nn.Conv2d in module_types, "SpectralConvBlock missing Conv2d"
        assert nn.LeakyReLU in module_types, "SpectralConvBlock missing LeakyReLU"

    def test_no_batchnorm(self) -> None:
        """SpectralConvBlock must NOT contain BatchNorm2d."""
        block = SpectralConvBlock(3, 64)
        for m in block.modules():
            assert not isinstance(m, nn.BatchNorm2d), "SpectralConvBlock must not have BatchNorm2d"

    def test_leakyrelu_slope_0_2(self) -> None:
        """SpectralConvBlock LeakyReLU must have negative_slope=0.2."""
        block = SpectralConvBlock(64, 128)
        lrelu = next(m for m in block.block if isinstance(m, nn.LeakyReLU))
        assert abs(lrelu.negative_slope - 0.2) < 1e-6, (
            f"Expected LeakyReLU slope 0.2, got {lrelu.negative_slope}"
        )

    def test_conv_stride_2(self) -> None:
        """SpectralConvBlock Conv2d must use stride=2."""
        block = SpectralConvBlock(64, 128)
        conv = next(m for m in block.block if isinstance(m, nn.Conv2d))
        assert conv.stride == (2, 2), f"Expected stride (2,2), got {conv.stride}"

    def test_spectral_norm_applied(self) -> None:
        """SpectralConvBlock Conv2d must have spectral normalization applied."""
        block = SpectralConvBlock(3, 64)
        conv = next(m for m in block.block if isinstance(m, nn.Conv2d))
        # spectral_norm (legacy API) registers a SpectralNorm forward pre-hook and adds weight_orig
        assert _has_spectral_norm(conv), (
            "Conv2d in SpectralConvBlock must have spectral normalization"
        )

    def test_output_shape_halves_spatial(self) -> None:
        """SpectralConvBlock must halve spatial dimensions."""
        block = SpectralConvBlock(3, 64)
        x = torch.randn(2, 3, 128, 128)
        out = block(x)
        assert out.shape == (2, 64, 64, 64), f"Unexpected shape {out.shape}"


class TestDualHeadDiscriminatorArchitecture:
    def setup_method(self) -> None:
        self.disc = DualHeadDiscriminator()

    def test_exactly_four_conv_layers_in_backbone(self) -> None:
        """Shared backbone must contain exactly 4 SpectralConvBlock layers."""
        spectral_blocks = [m for m in self.disc.backbone if isinstance(m, SpectralConvBlock)]
        assert len(spectral_blocks) == 4, (
            f"Expected 4 SpectralConvBlocks in backbone, found {len(spectral_blocks)}"
        )

    def test_spectral_norm_on_all_conv2d_in_backbone(self) -> None:
        """Every Conv2d in the shared backbone must have spectral normalization."""
        for name, module in self.disc.backbone.named_modules():
            if isinstance(module, nn.Conv2d):
                assert _has_spectral_norm(module), (
                    f"Conv2d '{name}' in backbone is missing spectral normalization"
                )

    def test_no_batchnorm_in_backbone(self) -> None:
        """Shared backbone must NOT contain any BatchNorm layers."""
        for name, module in self.disc.backbone.named_modules():
            assert not isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)), (
                f"BatchNorm found in backbone at '{name}' — violates design spec"
            )

    def test_leakyrelu_slope_0_2_in_backbone(self) -> None:
        """All LeakyReLU activations in backbone must have negative_slope=0.2."""
        for name, module in self.disc.backbone.named_modules():
            if isinstance(module, nn.LeakyReLU):
                assert abs(module.negative_slope - 0.2) < 1e-6, (
                    f"LeakyReLU '{name}' has slope {module.negative_slope}, expected 0.2"
                )

    def test_rf_head_output_shape(self) -> None:
        """Real/fake head must produce (B, 1) output."""
        self.disc.eval()
        x = _valid_image_tensor(2)
        with torch.no_grad():
            rf, _ = self.disc(x)
        assert rf.shape == (2, 1), f"Expected rf_logits shape (2, 1), got {rf.shape}"

    def test_age_head_output_shape(self) -> None:
        """Age head must produce (B, 7) output."""
        self.disc.eval()
        x = _valid_image_tensor(2)
        with torch.no_grad():
            _, age = self.disc(x)
        assert age.shape == (2, 7), f"Expected age_logits shape (2, 7), got {age.shape}"

    def test_forward_all_valid_batch_sizes(self) -> None:
        """Discriminator must accept batch sizes 1 through 4 without error."""
        self.disc.eval()
        for b in range(1, 5):
            x = _valid_image_tensor(b)
            with torch.no_grad():
                rf, age = self.disc(x)
            assert rf.shape == (b, 1)
            assert age.shape == (b, 7)

    def test_forward_raises_for_value_above_1(self) -> None:
        """Discriminator must raise ValueError when input contains a value > 1."""
        self.disc.eval()
        x = _valid_image_tensor(1)
        x[0, 0, 0, 0] = 1.001
        with pytest.raises(ValueError):
            self.disc(x)

    def test_forward_raises_for_value_below_minus_1(self) -> None:
        """Discriminator must raise ValueError when input contains a value < -1."""
        self.disc.eval()
        x = _valid_image_tensor(1)
        x[0, 0, 0, 0] = -1.001
        with pytest.raises(ValueError):
            self.disc(x)

    def test_forward_accepts_boundary_values(self) -> None:
        """Discriminator must accept tensors with values exactly at -1 and 1."""
        self.disc.eval()
        x = torch.zeros(1, 3, 128, 128)
        x[0, 0, 0, 0] = -1.0
        x[0, 0, 0, 1] = 1.0
        with torch.no_grad():
            rf, age = self.disc(x)
        assert rf.shape == (1, 1)
        assert age.shape == (1, 7)

    def test_backbone_channel_progression(self) -> None:
        """Backbone Conv2d layers must follow 3→64→128→256→512 channel progression."""
        expected_in_out = [(3, 64), (64, 128), (128, 256), (256, 512)]
        conv_layers = [
            m for m in self.disc.backbone.modules()
            if isinstance(m, nn.Conv2d)
        ]
        assert len(conv_layers) == 4, f"Expected 4 Conv2d layers, found {len(conv_layers)}"
        for i, (conv, (exp_in, exp_out)) in enumerate(zip(conv_layers, expected_in_out)):
            assert conv.in_channels == exp_in, (
                f"Layer {i}: expected in_channels={exp_in}, got {conv.in_channels}"
            )
            assert conv.out_channels == exp_out, (
                f"Layer {i}: expected out_channels={exp_out}, got {conv.out_channels}"
            )
