"""Tests for UTKFaceDataset and age_to_group (Properties 2, 3, 4)."""

import math
import os
import tempfile

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image
from torch.utils.data import random_split

from gan_face_aging.data.dataset import AGE_GROUPS, UTKFaceDataset, age_to_group


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_image(path: str) -> None:
    """Save a tiny 8×8 RGB JPEG to *path*."""
    img = Image.new("RGB", (8, 8), color=(128, 64, 32))
    img.save(path, format="JPEG")


def _make_dataset_dir(filenames: list[str]) -> tempfile.TemporaryDirectory:
    """Create a temp directory populated with the given filenames (all valid JPEGs)."""
    tmp = tempfile.TemporaryDirectory()
    for name in filenames:
        _make_fake_image(os.path.join(tmp.name, name))
    return tmp


# ---------------------------------------------------------------------------
# Property 2: Age group mapping is correct and complete
# Feature: gan-face-aging, Property 2: Age group mapping is correct and complete
# Validates: Requirements 1.3, 1.7
# ---------------------------------------------------------------------------

@given(age=st.integers(min_value=0, max_value=116))
@settings(max_examples=20)
def test_age_to_group_returns_valid_index(age: int) -> None:
    """For any age in [0, 116], age_to_group returns an index in [0, 6]."""
    group = age_to_group(age)
    assert 0 <= group <= 6


@given(age=st.integers(min_value=0, max_value=116))
@settings(max_examples=20)
def test_age_to_group_correct_bucket(age: int) -> None:
    """For any age in [0, 116], the returned group index corresponds to the correct bucket."""
    group = age_to_group(age)
    lo, hi = AGE_GROUPS[group]
    assert lo <= age <= hi, (
        f"age={age} mapped to group {group} ({lo}-{hi}), but age is not in that range"
    )


@given(age=st.one_of(st.integers(max_value=-1), st.integers(min_value=117)))
@settings(max_examples=20)
def test_age_to_group_raises_for_out_of_range(age: int) -> None:
    """age_to_group raises ValueError for ages outside [0, 116]."""
    with pytest.raises(ValueError):
        age_to_group(age)


# ---------------------------------------------------------------------------
# Property 3: Invalid filenames and out-of-range ages are skipped
# Feature: gan-face-aging, Property 3: Invalid filenames and out-of-range ages are skipped
# Validates: Requirements 1.4, 1.8
# ---------------------------------------------------------------------------

# Strategy: generate a list of (filename, is_valid) pairs
_valid_filename_st = st.builds(
    lambda age, gender, race, ts: f"{age}_{gender}_{race}_{ts}.jpg",
    age=st.integers(min_value=0, max_value=116),
    gender=st.integers(min_value=0, max_value=1),
    race=st.integers(min_value=0, max_value=4),
    ts=st.integers(min_value=10**9, max_value=10**13),
)

_invalid_filename_st = st.one_of(
    st.just("no_extension"),
    st.just("abc_def_ghi_123.jpg"),   # non-numeric age
    st.just("1_2_3.jpg"),             # missing datetime component
    st.just("1_2_3_4.png"),           # wrong extension
    st.just("200_0_0_12345.jpg"),     # age out of range (200 > 116)
)


@given(
    valid_names=st.lists(_valid_filename_st, min_size=1, max_size=10, unique=True),
    invalid_names=st.lists(_invalid_filename_st, min_size=0, max_size=5),
)
@settings(max_examples=20)
def test_dataset_skips_invalid_files(
    valid_names: list[str], invalid_names: list[str]
) -> None:
    """Dataset length equals only the count of valid files; invalid ones are skipped."""
    # Deduplicate across both lists (filenames must be unique on disk)
    all_names = list(dict.fromkeys(valid_names + invalid_names))
    # Re-derive which names are truly valid after dedup
    import re
    pattern = re.compile(r"^(\d+)_(\d+)_(\d+)_\d+\.jpg$")
    truly_valid = [
        n for n in all_names
        if (m := pattern.match(n)) and 0 <= int(m.group(1)) <= 116
    ]
    if not truly_valid:
        return  # skip degenerate case where no valid files remain

    with _make_dataset_dir(all_names) as tmp_dir:
        ds = UTKFaceDataset(root_dir=tmp_dir)
        assert len(ds) == len(truly_valid)


# ---------------------------------------------------------------------------
# Property 4: Dataset split ratio is preserved
# Feature: gan-face-aging, Property 4: Dataset split ratio is preserved
# Validates: Requirements 1.6
# ---------------------------------------------------------------------------

@given(n=st.integers(min_value=2, max_value=50))
@settings(max_examples=20)
def test_dataset_split_ratio(n: int) -> None:
    """Splitting a dataset of size N with val_split=0.1 and seed=42 gives correct sizes."""
    # Build N valid filenames (unique ages cycle through 0-116)
    filenames = [
        f"{age % 117}_{0}_{0}_{1000000000 + age}.jpg"
        for age in range(n)
    ]
    with _make_dataset_dir(filenames) as tmp_dir:
        ds = UTKFaceDataset(root_dir=tmp_dir)
        assert len(ds) == n

        val_split = 0.1
        val_size = n - math.floor(0.9 * n)
        train_size = n - val_size

        import torch
        generator = torch.Generator().manual_seed(42)
        train_ds, val_ds = random_split(ds, [train_size, val_size], generator=generator)

        assert len(train_ds) == train_size
        assert len(val_ds) == val_size
        assert len(train_ds) + len(val_ds) == n

        # No overlap between train and val indices
        train_indices = set(train_ds.indices)
        val_indices = set(val_ds.indices)
        assert train_indices.isdisjoint(val_indices)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_missing_directory_raises_file_not_found() -> None:
    """UTKFaceDataset raises FileNotFoundError for a non-existent directory."""
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        UTKFaceDataset(root_dir="/nonexistent/path/that/does/not/exist")


def test_empty_directory_raises_file_not_found() -> None:
    """UTKFaceDataset raises FileNotFoundError when directory has no valid images."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Put only invalid files in the directory
        open(os.path.join(tmp_dir, "not_a_valid_file.txt"), "w").close()
        with pytest.raises(FileNotFoundError, match="missing or empty"):
            UTKFaceDataset(root_dir=tmp_dir)


def test_dataset_len_and_getitem() -> None:
    """Dataset __len__ and __getitem__ work correctly for valid files."""
    filenames = [
        "25_0_0_1234567890.jpg",
        "35_1_2_1234567891.jpg",
        "5_0_1_1234567892.jpg",
    ]
    with _make_dataset_dir(filenames) as tmp_dir:
        ds = UTKFaceDataset(root_dir=tmp_dir)
        assert len(ds) == 3

        img, group = ds[0]
        # Without a transform, __getitem__ returns a PIL Image
        assert isinstance(img, Image.Image)
        assert 0 <= group <= 6


def test_dataset_with_transform() -> None:
    """Dataset applies the provided transform and returns a Tensor."""
    import torchvision.transforms as T
    transform = T.Compose([T.Resize((128, 128)), T.ToTensor()])
    filenames = ["30_0_0_1234567890.jpg"]
    with _make_dataset_dir(filenames) as tmp_dir:
        ds = UTKFaceDataset(root_dir=tmp_dir, transform=transform)
        img, group = ds[0]
        import torch
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 128, 128)
        assert 0 <= group <= 6


def test_dataset_skips_invalid_format_files(caplog) -> None:
    """Files with invalid format are skipped and a warning is logged."""
    import logging
    valid = "25_0_0_1234567890.jpg"
    invalid = "bad_filename.jpg"
    with _make_dataset_dir([valid, invalid]) as tmp_dir:
        with caplog.at_level(logging.WARNING):
            ds = UTKFaceDataset(root_dir=tmp_dir)
        assert len(ds) == 1
        assert any("invalid format" in msg for msg in caplog.messages)


def test_dataset_skips_out_of_range_age_files(caplog) -> None:
    """Files with age outside [0, 116] are skipped and a warning is logged."""
    import logging
    valid = "25_0_0_1234567890.jpg"
    out_of_range = "200_0_0_1234567891.jpg"
    with _make_dataset_dir([valid, out_of_range]) as tmp_dir:
        with caplog.at_level(logging.WARNING):
            ds = UTKFaceDataset(root_dir=tmp_dir)
        assert len(ds) == 1
        assert any("out of range" in msg for msg in caplog.messages)


def test_age_to_group_boundary_values() -> None:
    """Boundary ages map to the correct groups."""
    assert age_to_group(0) == 0
    assert age_to_group(10) == 0
    assert age_to_group(11) == 1
    assert age_to_group(20) == 1
    assert age_to_group(61) == 6
    assert age_to_group(116) == 6


def test_age_to_group_all_groups_covered() -> None:
    """Every group index [0, 6] is reachable via age_to_group."""
    groups_seen = set()
    for age in range(117):
        groups_seen.add(age_to_group(age))
    assert groups_seen == set(range(7))
