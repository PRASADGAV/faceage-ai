"""Tests for configuration loading, round-trip fidelity, and error handling.

Covers Properties 17, 18, 19 and example-based tests for Requirements 8.1–8.6.
"""

import os
import random
import tempfile

import numpy as np
import pytest
import torch
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from gan_face_aging.training.utils import load_config, set_seeds

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_VALID_CONFIG = {
    "data": {"root_dir": "data/UTKFace", "output_dir": "outputs"},
    "seed": 42,
    "model": {
        "img_size": 128,
        "img_channels": 3,
        "num_age_groups": 7,
        "embed_dim": 64,
    },
    "training": {
        "epochs": 100,
        "batch_size": 32,
        "lr": 0.0002,
        "betas": [0.5, 0.999],
        "val_split": 0.1,
        "checkpoint_every": 10,
        "sample_every": 5,
        "resume_checkpoint": None,
    },
    "loss": {
        "lambda_adv": 1.0,
        "lambda_id": 10.0,
        "lambda_age": 5.0,
        "lambda_l1": 1.0,
        "lambda_perc": 1.0,
    },
    "inference": {
        "checkpoint_path": "outputs/checkpoint_epoch_100.pt",
        "device": "auto",
    },
}


def _write_yaml(data: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


def _make_valid_config_file() -> tempfile.NamedTemporaryFile:
    """Return an open NamedTemporaryFile containing a valid YAML config."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    yaml.dump(_VALID_CONFIG, tmp)
    tmp.flush()
    tmp.close()
    return tmp


# ---------------------------------------------------------------------------
# Example-based tests — file-not-found and invalid YAML (Req 8.6)
# ---------------------------------------------------------------------------


def test_load_config_missing_file_raises():
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config("/nonexistent/path/config.yaml")


def test_load_config_invalid_yaml_raises():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(": invalid: yaml: [\n")
        tmp_path = tmp.name
    try:
        with pytest.raises(ValueError, match="not valid YAML"):
            load_config(tmp_path)
    finally:
        os.unlink(tmp_path)


def test_load_config_non_mapping_yaml_raises():
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write("- just\n- a\n- list\n")
        tmp_path = tmp.name
    try:
        with pytest.raises(ValueError, match="not valid YAML"):
            load_config(tmp_path)
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Example-based tests — missing required keys (Req 8.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_key",
    ["data", "seed", "model", "training", "loss", "inference"],
)
def test_load_config_missing_top_level_key(missing_key):
    cfg = {k: v for k, v in _VALID_CONFIG.items() if k != missing_key}
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(cfg, tmp)
        tmp_path = tmp.name
    try:
        with pytest.raises(KeyError, match=missing_key):
            load_config(tmp_path)
    finally:
        os.unlink(tmp_path)


@pytest.mark.parametrize(
    "section,key",
    [
        ("data", "root_dir"),
        ("data", "output_dir"),
        ("model", "img_size"),
        ("model", "img_channels"),
        ("model", "num_age_groups"),
        ("model", "embed_dim"),
        ("training", "epochs"),
        ("training", "batch_size"),
        ("training", "lr"),
        ("training", "betas"),
        ("training", "val_split"),
        ("training", "checkpoint_every"),
        ("training", "sample_every"),
        ("loss", "lambda_adv"),
        ("loss", "lambda_id"),
        ("loss", "lambda_age"),
        ("loss", "lambda_l1"),
        ("loss", "lambda_perc"),
        ("inference", "checkpoint_path"),
        ("inference", "device"),
    ],
)
def test_load_config_missing_nested_key(section, key):
    import copy

    cfg = copy.deepcopy(_VALID_CONFIG)
    del cfg[section][key]
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(cfg, tmp)
        tmp_path = tmp.name
    try:
        with pytest.raises(KeyError, match=key):
            load_config(tmp_path)
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Example-based tests — lambda validation (Req 8.1, 4.7)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lambda_key,bad_value",
    [
        ("lambda_adv", 0.0),
        ("lambda_adv", -1.0),
        ("lambda_id", 0),
        ("lambda_age", -0.001),
        ("lambda_l1", float("inf")),
        ("lambda_perc", float("nan")),
    ],
)
def test_load_config_invalid_lambda_raises(lambda_key, bad_value):
    import copy
    import math

    cfg = copy.deepcopy(_VALID_CONFIG)
    cfg["loss"][lambda_key] = bad_value
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        # yaml.dump doesn't handle inf/nan well; write manually for those
        if isinstance(bad_value, float) and (
            math.isinf(bad_value) or math.isnan(bad_value)
        ):
            import json

            content = yaml.dump(cfg)
            # Replace the placeholder with the actual special float string
            # Use a sentinel approach: write the value as a string representation
            cfg["loss"][lambda_key] = 1.0  # placeholder
            content = yaml.dump(cfg)
            # Patch the specific key in the YAML text
            content = content.replace(
                f"{lambda_key}: 1.0",
                f"{lambda_key}: .inf" if math.isinf(bad_value) else f"{lambda_key}: .nan",
            )
            tmp.write(content)
        else:
            yaml.dump(cfg, tmp)
        tmp_path = tmp.name
    try:
        with pytest.raises(ValueError, match=lambda_key):
            load_config(tmp_path)
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Example-based test — valid config loads successfully (Req 8.2)
# ---------------------------------------------------------------------------


def test_load_config_valid_returns_dict():
    tmp = _make_valid_config_file()
    try:
        cfg = load_config(tmp.name)
        assert isinstance(cfg, dict)
        assert cfg["seed"] == 42
        assert cfg["model"]["img_size"] == 128
    finally:
        os.unlink(tmp.name)


# ---------------------------------------------------------------------------
# Property 17: Configuration round-trip preserves all hyperparameter values
# Validates: Requirements 8.1
# ---------------------------------------------------------------------------


@given(
    lr=st.floats(min_value=1e-6, max_value=1.0, allow_nan=False, allow_infinity=False),
    batch_size=st.integers(min_value=1, max_value=256),
    epochs=st.integers(min_value=1, max_value=1000),
    lambda_adv=st.floats(
        min_value=1e-4, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    lambda_id=st.floats(
        min_value=1e-4, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    lambda_age=st.floats(
        min_value=1e-4, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    lambda_l1=st.floats(
        min_value=1e-4, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
    lambda_perc=st.floats(
        min_value=1e-4, max_value=100.0, allow_nan=False, allow_infinity=False
    ),
)
@settings(max_examples=100)
def test_config_round_trip_preserves_values(
    lr, batch_size, epochs, lambda_adv, lambda_id, lambda_age, lambda_l1, lambda_perc
):
    """Property 17: Config round-trip preserves all hyperparameter values.

    **Validates: Requirements 8.1**
    """
    import copy

    cfg = copy.deepcopy(_VALID_CONFIG)
    cfg["training"]["lr"] = lr
    cfg["training"]["batch_size"] = batch_size
    cfg["training"]["epochs"] = epochs
    cfg["loss"]["lambda_adv"] = lambda_adv
    cfg["loss"]["lambda_id"] = lambda_id
    cfg["loss"]["lambda_age"] = lambda_age
    cfg["loss"]["lambda_l1"] = lambda_l1
    cfg["loss"]["lambda_perc"] = lambda_perc

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(cfg, tmp)
        tmp_path = tmp.name

    try:
        loaded = load_config(tmp_path)
        assert abs(loaded["training"]["lr"] - lr) < 1e-12
        assert loaded["training"]["batch_size"] == batch_size
        assert loaded["training"]["epochs"] == epochs
        assert abs(loaded["loss"]["lambda_adv"] - lambda_adv) < 1e-12
        assert abs(loaded["loss"]["lambda_id"] - lambda_id) < 1e-12
        assert abs(loaded["loss"]["lambda_age"] - lambda_age) < 1e-12
        assert abs(loaded["loss"]["lambda_l1"] - lambda_l1) < 1e-12
        assert abs(loaded["loss"]["lambda_perc"] - lambda_perc) < 1e-12
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Property 18: Seed setting produces reproducible results
# Validates: Requirements 8.3
# ---------------------------------------------------------------------------


@given(seed=st.integers(min_value=0, max_value=2**31 - 1))
@settings(max_examples=50)
def test_set_seeds_reproducibility(seed):
    """Property 18: Identical seeds produce identical random outputs.

    **Validates: Requirements 8.3**
    """
    set_seeds(seed)
    torch_val1 = torch.rand(1).item()
    np_val1 = float(np.random.rand())
    py_val1 = random.random()

    set_seeds(seed)
    torch_val2 = torch.rand(1).item()
    np_val2 = float(np.random.rand())
    py_val2 = random.random()

    assert torch_val1 == torch_val2, "PyTorch RNG not reproducible with same seed"
    assert np_val1 == np_val2, "NumPy RNG not reproducible with same seed"
    assert py_val1 == py_val2, "Python RNG not reproducible with same seed"


# ---------------------------------------------------------------------------
# Property 19: Missing required config key error names the key
# Validates: Requirements 8.5
# ---------------------------------------------------------------------------

_ALL_REQUIRED_KEYS = [
    "data",
    "seed",
    "model",
    "training",
    "loss",
    "inference",
    "data.root_dir",
    "data.output_dir",
    "model.img_size",
    "model.img_channels",
    "model.num_age_groups",
    "model.embed_dim",
    "training.epochs",
    "training.batch_size",
    "training.lr",
    "training.betas",
    "training.val_split",
    "training.checkpoint_every",
    "training.sample_every",
    "loss.lambda_adv",
    "loss.lambda_id",
    "loss.lambda_age",
    "loss.lambda_l1",
    "loss.lambda_perc",
    "inference.checkpoint_path",
    "inference.device",
]


@given(missing_key=st.sampled_from(_ALL_REQUIRED_KEYS))
@settings(max_examples=len(_ALL_REQUIRED_KEYS))
def test_missing_key_error_names_the_key(missing_key):
    """Property 19: Missing required config key error names the key.

    **Validates: Requirements 8.5**
    """
    import copy

    cfg = copy.deepcopy(_VALID_CONFIG)

    if "." in missing_key:
        section, key = missing_key.split(".", 1)
        del cfg[section][key]
    else:
        del cfg[missing_key]

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    ) as tmp:
        yaml.dump(cfg, tmp)
        tmp_path = tmp.name

    try:
        with pytest.raises(KeyError) as exc_info:
            load_config(tmp_path)
        # The leaf key name must appear in the error message
        leaf_key = missing_key.split(".")[-1]
        assert leaf_key in str(exc_info.value), (
            f"Expected '{leaf_key}' in error message, got: {exc_info.value}"
        )
    finally:
        os.unlink(tmp_path)


# ---------------------------------------------------------------------------
# Example-based test — set_seeds sets cudnn deterministic (Req 8.3)
# ---------------------------------------------------------------------------


def test_set_seeds_cudnn_deterministic():
    set_seeds(0)
    assert torch.backends.cudnn.deterministic is True
