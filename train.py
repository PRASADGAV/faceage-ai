#!/usr/bin/env python
"""CLI entry point for training the GAN Face Aging model."""
import argparse
import torch
from gan_face_aging.training.utils import load_config, set_seeds
from gan_face_aging.training.trainer import Trainer

def main():
    parser = argparse.ArgumentParser(description="Train GAN Face Aging model")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    config = load_config(args.config)  # raises on invalid path or missing keys

    # Override resume_checkpoint if --resume provided
    if args.resume is not None:
        config["training"]["resume_checkpoint"] = args.resume

    # Set seeds unconditionally before any other operations
    set_seeds(config["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    trainer = Trainer(config, device)
    trainer.train()

if __name__ == "__main__":
    main()
