"""Training utilities: config loading, seed setting, checkpoint save/load, and sample grid generation."""

import logging
import math
import os
import random
from typing import TYPE_CHECKING

import numpy as np
import torch
import yaml

if TYPE_CHECKING:
    import torch.nn as nn
    import torch.optim

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Required configuration keys (top-level and nested)
# ---------------------------------------------------------------------------

_REQUIRED_TOP_LEVEL_KEYS = ["data", "seed", "model", "training", "loss", "inference"]

_REQUIRED_NESTED_KEYS = [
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
]

_LAMBDA_KEYS = ["lambda_adv", "lambda_id", "lambda_age", "lambda_l1", "lambda_perc"]


def load_config(path: str) -> dict:
    """Load and validate a YAML configuration file.

    Parameters
    ----------
    path:
        Filesystem path to the YAML config file.

    Returns
    -------
    dict
        Parsed and validated configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist on disk.
    ValueError
        If the file is not valid YAML, or if any lambda weight is ≤ 0 or non-finite.
    KeyError
        If any required top-level or nested key is absent.
    """
    # 1. File existence check
    if not os.path.exists(path):
        raise FileNotFoundError(f"Config file not found: '{path}'")

    # 2. YAML parse
    try:
        with open(path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ValueError(f"Config file '{path}' is not valid YAML: {exc}") from exc

    if not isinstance(config, dict):
        raise ValueError(
            f"Config file '{path}' is not valid YAML: expected a mapping at the top level"
        )

    # 3. Required top-level keys
    for key in _REQUIRED_TOP_LEVEL_KEYS:
        if key not in config:
            raise KeyError(f"Required config key '{key}' is missing")

    # 4. Required nested keys
    for section, key in _REQUIRED_NESTED_KEYS:
        section_dict = config.get(section, {})
        if not isinstance(section_dict, dict) or key not in section_dict:
            dotted = f"{section}.{key}"
            raise KeyError(f"Required config key '{dotted}' is missing")

    # 5. Lambda value validation
    loss_section = config["loss"]
    for lkey in _LAMBDA_KEYS:
        value = loss_section[lkey]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"Config key 'loss.{lkey}' must be a positive finite number, got {value}"
            )

    # 6. Log full config contents
    print(f"[load_config] Loaded configuration from '{path}':")
    print(yaml.dump(config, default_flow_style=False))
    logger.info("Loaded configuration from '%s': %s", path, config)

    return config


def set_seeds(seed: int) -> None:
    """Set all relevant random seeds for reproducibility.

    Sets seeds for PyTorch (CPU and all CUDA devices), NumPy, and Python's
    built-in ``random`` module, and enables cuDNN deterministic mode.

    Parameters
    ----------
    seed:
        Integer seed value to use for all RNG sources.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def save_checkpoint(
    path: str,
    epoch: int,
    generator: "torch.nn.Module",
    discriminator: "torch.nn.Module",
    optimizer_g: "torch.optim.Optimizer",
    optimizer_d: "torch.optim.Optimizer",
    config: dict,
) -> None:
    """Save a training checkpoint to *path*.

    Creates parent directories if they do not already exist.

    Parameters
    ----------
    path:
        Destination file path (e.g. ``outputs/checkpoint_epoch_10.pt``).
    epoch:
        Current epoch number to embed in the checkpoint.
    generator:
        The Generator model whose ``state_dict`` will be saved.
    discriminator:
        The Discriminator model whose ``state_dict`` will be saved.
    optimizer_g:
        Adam optimizer for the Generator.
    optimizer_d:
        Adam optimizer for the Discriminator.
    config:
        Full configuration dictionary snapshot.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "optimizer_g_state_dict": optimizer_g.state_dict(),
        "optimizer_d_state_dict": optimizer_d.state_dict(),
        "config": config,
    }
    torch.save(checkpoint, path)
    logger.info("Saved checkpoint to '%s' (epoch %d)", path, epoch)


def load_checkpoint(
    path: str,
    generator: "torch.nn.Module",
    discriminator: "torch.nn.Module",
    optimizer_g: "torch.optim.Optimizer",
    optimizer_d: "torch.optim.Optimizer",
    device: "torch.device",
) -> int:
    """Load a training checkpoint from *path* and restore all states.

    Parameters
    ----------
    path:
        Path to the ``.pt`` checkpoint file.
    generator:
        Generator model to restore weights into.
    discriminator:
        Discriminator model to restore weights into.
    optimizer_g:
        Generator optimizer to restore state into.
    optimizer_d:
        Discriminator optimizer to restore state into.
    device:
        Device to map tensors onto when loading.

    Returns
    -------
    int
        The epoch number stored in the checkpoint.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist on disk.
    RuntimeError
        If ``torch.load`` fails for any reason (e.g. corrupt file).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: '{path}'")

    try:
        checkpoint = torch.load(path, map_location=device)
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint from '{path}': {exc}") from exc

    generator.load_state_dict(checkpoint["generator_state_dict"])
    discriminator.load_state_dict(checkpoint["discriminator_state_dict"])
    optimizer_g.load_state_dict(checkpoint["optimizer_g_state_dict"])
    optimizer_d.load_state_dict(checkpoint["optimizer_d_state_dict"])

    epoch = checkpoint["epoch"]
    logger.info("Loaded checkpoint from '%s' (epoch %d)", path, epoch)
    return epoch


def save_sample_grid(
    path: str,
    input_imgs: "torch.Tensor",
    generated_imgs: "torch.Tensor",
    age_labels: "torch.Tensor",
    n: int = 8,
) -> None:
    """Save a side-by-side grid of input and generated images as a PNG file.

    Takes the first *n* samples from *input_imgs* and *generated_imgs*,
    denormalizes them from ``[-1, 1]`` to ``[0, 1]``, interleaves them
    (input₁, generated₁, input₂, generated₂, …), and saves the grid.

    Parameters
    ----------
    path:
        Destination PNG file path.
    input_imgs:
        Batch of input images, shape ``(B, C, H, W)`` in ``[-1, 1]``.
    generated_imgs:
        Batch of generated images, same shape as *input_imgs*.
    age_labels:
        Age group labels for the batch (not embedded in the image but
        kept as a parameter for future annotation use).
    n:
        Number of samples to include in the grid (default 8).
    """
    from torchvision.utils import make_grid, save_image  # local import to keep top-level lean

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    # Take first n samples
    input_n = input_imgs[:n]
    generated_n = generated_imgs[:n]

    # Denormalize from [-1, 1] → [0, 1]
    def _denorm(t: "torch.Tensor") -> "torch.Tensor":
        return (t * 0.5 + 0.5).clamp(0.0, 1.0)

    input_n = _denorm(input_n)
    generated_n = _denorm(generated_n)

    # Interleave: [in0, gen0, in1, gen1, ...]
    pairs = torch.stack([input_n, generated_n], dim=1)  # (n, 2, C, H, W)
    interleaved = pairs.view(-1, *input_n.shape[1:])    # (2n, C, H, W)

    grid = make_grid(interleaved, nrow=2)
    save_image(grid, path)
    logger.info("Saved sample grid to '%s'", path)
