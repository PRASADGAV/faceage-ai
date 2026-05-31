"""Tests for training utilities: checkpoint round-trip (Property 13), seed reproducibility (Property 18),
and unit tests for load_checkpoint error handling and save_sample_grid."""

import os
import tempfile

import pytest
import torch
import torch.optim as optim
from hypothesis import given, settings
from hypothesis import strategies as st

from gan_face_aging.models.discriminator import DualHeadDiscriminator
from gan_face_aging.models.generator import UNetGenerator
from gan_face_aging.training.utils import load_checkpoint, save_checkpoint, save_sample_grid, set_seeds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_models_and_optimizers():
    """Create small (default) Generator, Discriminator, and Adam optimizers."""
    generator = UNetGenerator()
    discriminator = DualHeadDiscriminator()
    optimizer_g = optim.Adam(generator.parameters(), lr=1e-4, betas=(0.5, 0.999))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=1e-4, betas=(0.5, 0.999))
    return generator, discriminator, optimizer_g, optimizer_d


def _state_dicts_equal(sd1: dict, sd2: dict) -> bool:
    """Return True if two state_dicts have identical keys and tensor values."""
    if set(sd1.keys()) != set(sd2.keys()):
        return False
    for key in sd1:
        v1, v2 = sd1[key], sd2[key]
        if isinstance(v1, torch.Tensor):
            if not torch.equal(v1, v2):
                return False
        else:
            if v1 != v2:
                return False
    return True


def _optimizer_states_equal(os1: dict, os2: dict) -> bool:
    """Return True if two optimizer state_dicts are identical."""
    # Compare param_groups
    if len(os1["param_groups"]) != len(os2["param_groups"]):
        return False
    for pg1, pg2 in zip(os1["param_groups"], os2["param_groups"]):
        if pg1.keys() != pg2.keys():
            return False
        for k in pg1:
            if k == "params":
                continue  # param indices may differ after reload
            if pg1[k] != pg2[k]:
                return False
    # Compare state tensors
    state1, state2 = os1["state"], os2["state"]
    if set(state1.keys()) != set(state2.keys()):
        return False
    for param_id in state1:
        for buf_key in state1[param_id]:
            v1 = state1[param_id][buf_key]
            v2 = state2[param_id][buf_key]
            if isinstance(v1, torch.Tensor):
                if not torch.equal(v1, v2):
                    return False
            else:
                if v1 != v2:
                    return False
    return True


# ---------------------------------------------------------------------------
# Property 13: Checkpoint round-trip preserves all states
# Feature: gan-face-aging, Property 13: Checkpoint round-trip preserves all states
# Validates: Requirements 5.5
# ---------------------------------------------------------------------------

@given(epoch=st.integers(min_value=0, max_value=1000))
@settings(max_examples=10, deadline=None)
def test_checkpoint_round_trip_preserves_all_states(epoch):
    """Property 13: Saving and loading a checkpoint restores all model and optimizer states bit-for-bit.

    **Validates: Requirements 5.5**
    """
    generator, discriminator, optimizer_g, optimizer_d = _make_models_and_optimizers()

    # Do a dummy forward + backward pass so optimizer state is non-trivial
    dummy_input = torch.randn(1, 3, 128, 128)
    dummy_label = torch.zeros(1, dtype=torch.long)
    out = generator(dummy_input, dummy_label)
    loss = out.mean()
    optimizer_g.zero_grad()
    loss.backward()
    optimizer_g.step()

    # Capture states before saving
    gen_sd_before = {k: v.clone() for k, v in generator.state_dict().items()}
    disc_sd_before = {k: v.clone() for k, v in discriminator.state_dict().items()}
    opt_g_sd_before = optimizer_g.state_dict()
    opt_d_sd_before = optimizer_d.state_dict()

    config = {"seed": 42, "training": {"lr": 1e-4}}

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
        save_checkpoint(ckpt_path, epoch, generator, discriminator, optimizer_g, optimizer_d, config)

        # Create fresh models/optimizers to load into
        gen2, disc2, opt_g2, opt_d2 = _make_models_and_optimizers()
        loaded_epoch = load_checkpoint(ckpt_path, gen2, disc2, opt_g2, opt_d2, device=torch.device("cpu"))

    # Epoch must match
    assert loaded_epoch == epoch

    # Model weights must be bit-for-bit identical
    assert _state_dicts_equal(gen_sd_before, gen2.state_dict()), \
        "Generator state_dict changed after checkpoint round-trip"
    assert _state_dicts_equal(disc_sd_before, disc2.state_dict()), \
        "Discriminator state_dict changed after checkpoint round-trip"

    # Optimizer states must be identical (after a step, state is non-empty for G)
    assert _optimizer_states_equal(opt_g_sd_before, opt_g2.state_dict()), \
        "Generator optimizer state changed after checkpoint round-trip"


# ---------------------------------------------------------------------------
# Property 18: Seed setting produces reproducible results
# Feature: gan-face-aging, Property 18: Seed setting produces reproducible results
# Validates: Requirements 8.3
# ---------------------------------------------------------------------------

@given(seed=st.integers(min_value=0, max_value=2**31))
@settings(max_examples=10, deadline=None)
def test_seed_setting_produces_reproducible_results(seed):
    """Property 18: Calling set_seeds(seed) twice and performing identical random operations
    produces identical tensors both times.

    **Validates: Requirements 8.3**
    """
    set_seeds(seed)
    t1 = torch.randn(4, 4)

    set_seeds(seed)
    t2 = torch.randn(4, 4)

    assert torch.equal(t1, t2), (
        f"set_seeds({seed}) did not produce reproducible results: "
        f"first tensor != second tensor"
    )


# ---------------------------------------------------------------------------
# Unit: load_checkpoint raises FileNotFoundError for missing path
# ---------------------------------------------------------------------------

def test_load_checkpoint_raises_file_not_found_for_missing_path():
    """load_checkpoint must raise FileNotFoundError when the path does not exist."""
    generator, discriminator, optimizer_g, optimizer_d = _make_models_and_optimizers()
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        load_checkpoint(
            "/nonexistent/path/checkpoint.pt",
            generator,
            discriminator,
            optimizer_g,
            optimizer_d,
            device=torch.device("cpu"),
        )


# ---------------------------------------------------------------------------
# Unit: load_checkpoint raises RuntimeError for corrupt file
# ---------------------------------------------------------------------------

def test_load_checkpoint_raises_runtime_error_for_corrupt_file():
    """load_checkpoint must raise RuntimeError when the file contains garbage bytes."""
    generator, discriminator, optimizer_g, optimizer_d = _make_models_and_optimizers()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        f.write(b"this is not a valid pytorch checkpoint file \x00\xff\xfe")
        corrupt_path = f.name

    try:
        with pytest.raises(RuntimeError, match="Failed to load checkpoint"):
            load_checkpoint(
                corrupt_path,
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                device=torch.device("cpu"),
            )
    finally:
        os.unlink(corrupt_path)


# ---------------------------------------------------------------------------
# Unit: save_sample_grid produces a valid PNG file
# ---------------------------------------------------------------------------

def test_save_sample_grid_produces_valid_png():
    """save_sample_grid must create a readable PNG file at the specified path."""
    from PIL import Image

    batch_size = 4
    input_imgs = torch.rand(batch_size, 3, 128, 128) * 2 - 1      # [-1, 1]
    generated_imgs = torch.rand(batch_size, 3, 128, 128) * 2 - 1  # [-1, 1]
    age_labels = torch.zeros(batch_size, dtype=torch.long)

    with tempfile.TemporaryDirectory() as tmpdir:
        grid_path = os.path.join(tmpdir, "subdir", "sample_grid.png")
        save_sample_grid(grid_path, input_imgs, generated_imgs, age_labels, n=4)

        # File must exist
        assert os.path.isfile(grid_path), "save_sample_grid did not create the PNG file"

        # File must be a valid PNG readable by Pillow
        img = Image.open(grid_path)
        img.verify()  # raises if not a valid image
