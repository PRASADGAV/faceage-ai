"""Tests for build_transforms() output range and pipeline correctness (Property 1)."""

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from gan_face_aging.data.transforms import build_transforms


# ---------------------------------------------------------------------------
# Property-based test
# ---------------------------------------------------------------------------

# Feature: gan-face-aging, Property 1: Preprocessor output values are in [-1, 1]
# Validates: Requirements 1.2
@given(
    width=st.integers(min_value=1, max_value=512),
    height=st.integers(min_value=1, max_value=512),
    augment=st.booleans(),
)
@settings(max_examples=20)
def test_output_values_in_range(width: int, height: int, augment: bool) -> None:
    """For any RGB image of any size, all pixel values after the transform are in [-1, 1]."""
    # Create a random RGB image of the given size
    pixel_data = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(pixel_data, mode="RGB")

    transform = build_transforms(augment=augment)
    tensor = transform(img)

    assert tensor.min() >= -1.0 - 1e-6, (
        f"Min value {tensor.min().item():.6f} is below -1.0"
    )
    assert tensor.max() <= 1.0 + 1e-6, (
        f"Max value {tensor.max().item():.6f} is above 1.0"
    )


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def _make_rgb_image(width: int = 64, height: int = 64) -> Image.Image:
    """Helper: create a simple RGB PIL image."""
    pixel_data = np.random.randint(0, 256, (height, width, 3), dtype=np.uint8)
    return Image.fromarray(pixel_data, mode="RGB")


def test_output_shape_is_128x128() -> None:
    """Resize step must produce a 128×128 output regardless of input size."""
    img = _make_rgb_image(width=64, height=200)
    tensor = build_transforms(augment=False)(img)
    assert tensor.shape == (3, 128, 128), f"Expected (3,128,128), got {tensor.shape}"


def test_output_is_float_tensor() -> None:
    """ToTensor + Normalize should produce a float32 tensor."""
    img = _make_rgb_image()
    tensor = build_transforms(augment=False)(img)
    assert tensor.dtype == torch.float32


def test_no_augment_pipeline_has_no_flip() -> None:
    """When augment=False the pipeline must NOT contain RandomHorizontalFlip."""
    transform = build_transforms(augment=False)
    types = [type(t).__name__ for t in transform.transforms]
    assert "RandomHorizontalFlip" not in types, (
        f"RandomHorizontalFlip should not be present when augment=False, got: {types}"
    )


def test_augment_pipeline_has_flip() -> None:
    """When augment=True the pipeline MUST contain RandomHorizontalFlip."""
    transform = build_transforms(augment=True)
    types = [type(t).__name__ for t in transform.transforms]
    assert "RandomHorizontalFlip" in types, (
        f"RandomHorizontalFlip must be present when augment=True, got: {types}"
    )


def test_augment_flip_probability_is_0_5() -> None:
    """The RandomHorizontalFlip must have p=0.5."""
    from torchvision.transforms import RandomHorizontalFlip

    transform = build_transforms(augment=True)
    flips = [t for t in transform.transforms if isinstance(t, RandomHorizontalFlip)]
    assert len(flips) == 1
    assert flips[0].p == 0.5, f"Expected p=0.5, got p={flips[0].p}"


def test_pipeline_order_without_augment() -> None:
    """Without augment: Resize → ToTensor → Normalize."""
    transform = build_transforms(augment=False)
    types = [type(t).__name__ for t in transform.transforms]
    assert types == ["Resize", "ToTensor", "Normalize"], (
        f"Unexpected pipeline order: {types}"
    )


def test_pipeline_order_with_augment() -> None:
    """With augment: Resize → RandomHorizontalFlip → ToTensor → Normalize."""
    transform = build_transforms(augment=True)
    types = [type(t).__name__ for t in transform.transforms]
    assert types == ["Resize", "RandomHorizontalFlip", "ToTensor", "Normalize"], (
        f"Unexpected pipeline order: {types}"
    )


def test_normalize_parameters() -> None:
    """Normalize must use mean=[0.5,0.5,0.5] and std=[0.5,0.5,0.5]."""
    from torchvision.transforms import Normalize

    transform = build_transforms(augment=False)
    norms = [t for t in transform.transforms if isinstance(t, Normalize)]
    assert len(norms) == 1
    norm = norms[0]
    assert list(norm.mean) == [0.5, 0.5, 0.5], f"Unexpected mean: {norm.mean}"
    assert list(norm.std) == [0.5, 0.5, 0.5], f"Unexpected std: {norm.std}"


def test_all_white_image_maps_to_ones() -> None:
    """A fully white image (255,255,255) should map to tensor values of 1.0."""
    img = Image.fromarray(
        np.full((64, 64, 3), 255, dtype=np.uint8), mode="RGB"
    )
    tensor = build_transforms(augment=False)(img)
    assert torch.allclose(tensor, torch.ones_like(tensor), atol=1e-5), (
        f"White image should map to 1.0, got min={tensor.min():.4f} max={tensor.max():.4f}"
    )


def test_all_black_image_maps_to_minus_ones() -> None:
    """A fully black image (0,0,0) should map to tensor values of -1.0."""
    img = Image.fromarray(
        np.zeros((64, 64, 3), dtype=np.uint8), mode="RGB"
    )
    tensor = build_transforms(augment=False)(img)
    assert torch.allclose(tensor, -torch.ones_like(tensor), atol=1e-5), (
        f"Black image should map to -1.0, got min={tensor.min():.4f} max={tensor.max():.4f}"
    )
