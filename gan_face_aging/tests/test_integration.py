"""End-to-end 2-epoch smoke test for the full GAN Face Aging training pipeline."""

import os
import tempfile

import pytest
import torch
from PIL import Image


@pytest.mark.slow
def test_two_epoch_training_smoke():
    """Run 2 epochs on synthetic data and verify log, checkpoint, and sample grid are created."""
    from gan_face_aging.training.trainer import Trainer

    # ── 1. Create synthetic UTKFace dataset (20 images, all 7 age groups covered) ──
    age_sequence = [0, 5, 15, 25, 35, 45, 55, 65, 10, 20, 30, 40, 50, 60, 70, 3, 18, 28, 38, 48]
    with tempfile.TemporaryDirectory() as data_dir, tempfile.TemporaryDirectory() as out_dir:
        for i, age in enumerate(age_sequence):
            filename = f"{age}_0_0_{1000000000 + i}.jpg"
            img = Image.new("RGB", (8, 8), color=(i * 10 % 255, i * 20 % 255, i * 30 % 255))
            img.save(os.path.join(data_dir, filename), format="JPEG")

        # ── 2. Minimal config ──────────────────────────────────────────────────
        config = {
            "seed": 42,
            "data": {"root_dir": data_dir, "output_dir": out_dir},
            "model": {"img_size": 128, "img_channels": 3, "num_age_groups": 7, "embed_dim": 64},
            "training": {
                "epochs": 2,
                "batch_size": 4,
                "lr": 0.0002,
                "betas": [0.5, 0.999],
                "val_split": 0.1,
                "checkpoint_every": 1,
                "sample_every": 1,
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

        # ── 3. Run training ────────────────────────────────────────────────────
        device = torch.device("cpu")
        trainer = Trainer(config, device)
        trainer.train()  # must not raise

        # ── 4. Assert training_log.txt exists with 2 lines ────────────────────
        log_path = os.path.join(out_dir, "training_log.txt")
        assert os.path.isfile(log_path), "training_log.txt was not created"
        with open(log_path) as f:
            lines = [l for l in f.read().splitlines() if l.strip()]
        assert len(lines) == 2, f"Expected 2 log lines, got {len(lines)}: {lines}"

        # ── 5. Assert at least one checkpoint exists ──────────────────────────
        checkpoints = [
            f for f in os.listdir(out_dir)
            if f.startswith("checkpoint_epoch_") and f.endswith(".pt")
        ]
        assert len(checkpoints) >= 1, f"No checkpoint found in {out_dir}"

        # ── 6. Assert at least one sample grid PNG exists ─────────────────────
        grids = [
            f for f in os.listdir(out_dir)
            if f.startswith("samples_epoch_") and f.endswith(".png")
        ]
        assert len(grids) >= 1, f"No sample grid PNG found in {out_dir}"
