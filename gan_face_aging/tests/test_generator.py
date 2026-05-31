"""Tests for UNetGenerator output shape, range, and error handling (Properties 5, 6)."""

import pytest
import torch
import torch.nn as nn

from hypothesis import given, settings
from hypothesis import strategies as st

from gan_face_aging.models.generator import EncoderBlock, DecoderBlock, UNetGenerator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_generator() -> UNetGenerator:
    gen = UNetGenerator()
    gen.eval()
    return gen


# ---------------------------------------------------------------------------
# Property-Based Tests
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 5: Generator output shape and range invariant
# Validates: Requirements 2.1, 2.6, 2.7
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    age_label=st.integers(min_value=0, max_value=6),
)
@settings(max_examples=20, deadline=None)
def test_generator_output_shape_and_range(batch_size: int, age_label: int) -> None:
    """Property 5: For any batch in [-1,1] and age label in [0,6], output is (B,3,128,128) in [-1,1]."""
    gen = _make_generator()
    x = torch.rand(batch_size, 3, 128, 128) * 2 - 1  # uniform in [-1, 1]
    labels = torch.full((batch_size,), age_label, dtype=torch.long)
    with torch.no_grad():
        out = gen(x, labels)
    assert out.shape == (batch_size, 3, 128, 128), f"Expected shape {(batch_size, 3, 128, 128)}, got {out.shape}"
    assert out.min().item() >= -1.0 - 1e-6, f"Output min {out.min().item()} < -1"
    assert out.max().item() <= 1.0 + 1e-6, f"Output max {out.max().item()} > 1"


# Feature: gan-face-aging, Property 6: Generator rejects invalid age labels
# Validates: Requirements 2.8
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    age_label=st.one_of(
        st.integers(min_value=-(2**31), max_value=-1),
        st.integers(min_value=7, max_value=2**31),
    ),
)
@settings(max_examples=20, deadline=None)
def test_generator_rejects_invalid_age_labels(batch_size: int, age_label: int) -> None:
    """Property 6: Generator raises ValueError for any age label outside [0, 6]."""
    gen = _make_generator()
    x = torch.rand(batch_size, 3, 128, 128) * 2 - 1
    labels = torch.full((batch_size,), age_label, dtype=torch.long)
    with pytest.raises(ValueError):
        with torch.no_grad():
            gen(x, labels)


# ---------------------------------------------------------------------------
# Unit Tests — Architecture
# ---------------------------------------------------------------------------

class TestEncoderBlock:
    def test_encoder_block_has_conv_batchnorm_leakyrelu(self) -> None:
        """EncoderBlock must contain Conv2d, BatchNorm2d, and LeakyReLU."""
        block = EncoderBlock(3, 64)
        module_types = [type(m) for m in block.block]
        assert nn.Conv2d in module_types, "EncoderBlock missing Conv2d"
        assert nn.BatchNorm2d in module_types, "EncoderBlock missing BatchNorm2d"
        assert nn.LeakyReLU in module_types, "EncoderBlock missing LeakyReLU"

    def test_encoder_block_conv_stride_2(self) -> None:
        """EncoderBlock Conv2d must use stride=2 (downsampling)."""
        block = EncoderBlock(64, 128)
        conv = next(m for m in block.block if isinstance(m, nn.Conv2d))
        assert conv.stride == (2, 2), f"Expected stride (2,2), got {conv.stride}"

    def test_encoder_block_leakyrelu_slope(self) -> None:
        """EncoderBlock LeakyReLU must have negative_slope=0.2."""
        block = EncoderBlock(64, 128)
        lrelu = next(m for m in block.block if isinstance(m, nn.LeakyReLU))
        assert abs(lrelu.negative_slope - 0.2) < 1e-6, f"Expected slope 0.2, got {lrelu.negative_slope}"

    def test_encoder_block_output_shape(self) -> None:
        """EncoderBlock must halve spatial dimensions."""
        block = EncoderBlock(3, 64)
        x = torch.randn(2, 3, 128, 128)
        out = block(x)
        assert out.shape == (2, 64, 64, 64), f"Unexpected shape {out.shape}"


class TestDecoderBlock:
    def test_decoder_block_has_convtranspose_batchnorm_relu(self) -> None:
        """DecoderBlock must contain ConvTranspose2d, BatchNorm2d, and ReLU."""
        block = DecoderBlock(512, 256)
        module_types = [type(m) for m in block.block]
        assert nn.ConvTranspose2d in module_types, "DecoderBlock missing ConvTranspose2d"
        assert nn.BatchNorm2d in module_types, "DecoderBlock missing BatchNorm2d"
        assert nn.ReLU in module_types, "DecoderBlock missing ReLU"

    def test_decoder_block_convtranspose_stride_2(self) -> None:
        """DecoderBlock ConvTranspose2d must use stride=2 (upsampling)."""
        block = DecoderBlock(512, 256)
        ct = next(m for m in block.block if isinstance(m, nn.ConvTranspose2d))
        assert ct.stride == (2, 2), f"Expected stride (2,2), got {ct.stride}"

    def test_decoder_block_no_dropout_by_default(self) -> None:
        """DecoderBlock without dropout=True must not contain Dropout."""
        block = DecoderBlock(256, 128, dropout=False)
        module_types = [type(m) for m in block.block]
        assert nn.Dropout not in module_types, "DecoderBlock should not have Dropout when dropout=False"

    def test_decoder_block_with_dropout(self) -> None:
        """DecoderBlock with dropout=True must contain Dropout."""
        block = DecoderBlock(512, 256, dropout=True)
        module_types = [type(m) for m in block.block]
        assert nn.Dropout in module_types, "DecoderBlock missing Dropout when dropout=True"

    def test_decoder_block_output_shape(self) -> None:
        """DecoderBlock must double spatial dimensions."""
        block = DecoderBlock(512, 256)
        x = torch.randn(2, 512, 4, 4)
        out = block(x)
        assert out.shape == (2, 256, 8, 8), f"Unexpected shape {out.shape}"


class TestUNetGeneratorArchitecture:
    def setup_method(self) -> None:
        self.gen = UNetGenerator()

    def test_has_four_encoder_stages(self) -> None:
        """Generator must have exactly 4 EncoderBlock stages."""
        encoder_blocks = [m for m in self.gen.children() if isinstance(m, EncoderBlock)]
        assert len(encoder_blocks) == 4, f"Expected 4 EncoderBlocks, found {len(encoder_blocks)}"

    def test_has_four_decoder_stages(self) -> None:
        """Generator must have exactly 4 DecoderBlock stages."""
        decoder_blocks = [m for m in self.gen.children() if isinstance(m, DecoderBlock)]
        assert len(decoder_blocks) == 4, f"Expected 4 DecoderBlocks, found {len(decoder_blocks)}"

    def test_final_layer_is_tanh(self) -> None:
        """Generator output layer must end with Tanh activation."""
        # out_conv is a Sequential; last module must be Tanh
        last_module = list(self.gen.out_conv.children())[-1]
        assert isinstance(last_module, nn.Tanh), f"Expected Tanh, got {type(last_module)}"

    def test_age_embedding_dimensions(self) -> None:
        """Age embedding must be nn.Embedding(7, 64)."""
        emb = self.gen.age_embedding
        assert isinstance(emb, nn.Embedding), "age_embedding must be nn.Embedding"
        assert emb.num_embeddings == 7, f"Expected 7 embeddings, got {emb.num_embeddings}"
        assert emb.embedding_dim == 64, f"Expected embed_dim=64, got {emb.embedding_dim}"

    def test_encoder_batchnorm_present(self) -> None:
        """All EncoderBlock stages must contain BatchNorm2d."""
        for name, module in self.gen.named_children():
            if isinstance(module, EncoderBlock):
                bn_found = any(isinstance(m, nn.BatchNorm2d) for m in module.modules())
                assert bn_found, f"EncoderBlock '{name}' missing BatchNorm2d"

    def test_decoder_batchnorm_present(self) -> None:
        """All DecoderBlock stages must contain BatchNorm2d."""
        for name, module in self.gen.named_children():
            if isinstance(module, DecoderBlock):
                bn_found = any(isinstance(m, nn.BatchNorm2d) for m in module.modules())
                assert bn_found, f"DecoderBlock '{name}' missing BatchNorm2d"

    def test_skip_connections_channel_counts(self) -> None:
        """Verify decoder input channels match skip-connection channel progression from design."""
        # dec4: 576 (bn_cat) + 512 (enc4 skip) = 1088 input channels
        dec4_ct = next(m for m in self.gen.dec4.modules() if isinstance(m, nn.ConvTranspose2d))
        assert dec4_ct.in_channels == 1088, f"dec4 expected 1088 in_channels, got {dec4_ct.in_channels}"

        # dec3: 512 (d4) + 256 (enc3 skip) = 768 input channels
        dec3_ct = next(m for m in self.gen.dec3.modules() if isinstance(m, nn.ConvTranspose2d))
        assert dec3_ct.in_channels == 768, f"dec3 expected 768 in_channels, got {dec3_ct.in_channels}"

        # dec2: 256 (d3) + 128 (enc2 skip) = 384 input channels
        dec2_ct = next(m for m in self.gen.dec2.modules() if isinstance(m, nn.ConvTranspose2d))
        assert dec2_ct.in_channels == 384, f"dec2 expected 384 in_channels, got {dec2_ct.in_channels}"

        # dec1: 128 (d2) + 64 (enc1 skip) = 192 input channels
        dec1_ct = next(m for m in self.gen.dec1.modules() if isinstance(m, nn.ConvTranspose2d))
        assert dec1_ct.in_channels == 192, f"dec1 expected 192 in_channels, got {dec1_ct.in_channels}"

    def test_output_conv_channels(self) -> None:
        """Output ConvTranspose2d must map 64 → 3 channels."""
        out_ct = next(m for m in self.gen.out_conv.modules() if isinstance(m, nn.ConvTranspose2d))
        assert out_ct.in_channels == 64, f"out_conv expected 64 in_channels, got {out_ct.in_channels}"
        assert out_ct.out_channels == 3, f"out_conv expected 3 out_channels, got {out_ct.out_channels}"

    def test_forward_single_batch(self) -> None:
        """Generator forward pass with batch_size=1 must return correct shape."""
        self.gen.eval()
        x = torch.randn(1, 3, 128, 128)
        labels = torch.tensor([3], dtype=torch.long)
        with torch.no_grad():
            out = self.gen(x, labels)
        assert out.shape == (1, 3, 128, 128)

    def test_forward_all_age_labels(self) -> None:
        """Generator must accept all valid age labels 0-6 without error."""
        self.gen.eval()
        x = torch.randn(1, 3, 128, 128)
        for age in range(7):
            labels = torch.tensor([age], dtype=torch.long)
            with torch.no_grad():
                out = self.gen(x, labels)
            assert out.shape == (1, 3, 128, 128), f"Failed for age label {age}"

    def test_invalid_age_label_raises_value_error(self) -> None:
        """Generator must raise ValueError for age label -1."""
        self.gen.eval()
        x = torch.randn(1, 3, 128, 128)
        labels = torch.tensor([-1], dtype=torch.long)
        with pytest.raises(ValueError):
            self.gen(x, labels)

    def test_invalid_age_label_7_raises_value_error(self) -> None:
        """Generator must raise ValueError for age label 7."""
        self.gen.eval()
        x = torch.randn(1, 3, 128, 128)
        labels = torch.tensor([7], dtype=torch.long)
        with pytest.raises(ValueError):
            self.gen(x, labels)
