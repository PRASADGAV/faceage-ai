"""Trainer class: orchestrates the GAN training loop with logging and checkpointing."""

import logging
import os
from typing import Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from gan_face_aging.data.dataset import UTKFaceDataset
from gan_face_aging.data.transforms import build_transforms
from gan_face_aging.models.discriminator import DualHeadDiscriminator
from gan_face_aging.models.generator import UNetGenerator
from gan_face_aging.models.vgg_perceptual import VGGPerceptualLoss
from gan_face_aging.training.losses import (
    age_classification_loss,
    identity_loss,
    lsgan_discriminator_loss,
    lsgan_generator_loss,
)
from gan_face_aging.training.utils import (
    load_checkpoint,
    save_checkpoint,
    save_sample_grid,
)

logger = logging.getLogger(__name__)


class Trainer:
    """Orchestrates the full GAN training loop.

    Handles dataset loading, model instantiation, optimizer setup, epoch-level
    training and validation, logging, checkpointing, and sample grid generation.

    Args:
        config: Full configuration dictionary (as returned by ``load_config``).
        device: PyTorch device to run training on.
    """

    def __init__(self, config: dict, device: torch.device) -> None:
        self.config = config
        self.device = device

        # ── Shorthand config sections ─────────────────────────────────────────
        training_cfg = config["training"]
        model_cfg = config["model"]
        loss_cfg = config["loss"]
        data_cfg = config["data"]

        # ── Loss weights ──────────────────────────────────────────────────────
        self.lambda_adv = loss_cfg["lambda_adv"]
        self.lambda_id = loss_cfg["lambda_id"]
        self.lambda_age = loss_cfg["lambda_age"]
        self.lambda_l1 = loss_cfg["lambda_l1"]
        self.lambda_perc = loss_cfg["lambda_perc"]

        # ── Models ────────────────────────────────────────────────────────────
        self.generator = UNetGenerator(
            img_channels=model_cfg["img_channels"],
            num_age_groups=model_cfg["num_age_groups"],
            embed_dim=model_cfg["embed_dim"],
        ).to(device)

        self.discriminator = DualHeadDiscriminator(
            img_channels=model_cfg["img_channels"],
            num_age_groups=model_cfg["num_age_groups"],
        ).to(device)

        self.vgg_loss = VGGPerceptualLoss().to(device)

        # ── Optimizers ────────────────────────────────────────────────────────
        lr = training_cfg["lr"]
        betas = tuple(training_cfg["betas"])

        self.optimizer_g = optim.Adam(self.generator.parameters(), lr=lr, betas=betas)
        self.optimizer_d = optim.Adam(self.discriminator.parameters(), lr=lr, betas=betas)

        # ── Dataset and DataLoaders ───────────────────────────────────────────
        train_transform = build_transforms(augment=True)
        val_transform = build_transforms(augment=False)

        # Build the full dataset (with augmentation=False for now; we'll apply
        # per-split transforms via Subset wrappers below).
        # Since UTKFaceDataset applies the transform at __getitem__ time, we
        # create two separate dataset instances pointing at the same root_dir
        # but with different transforms, then split by index.
        full_dataset_train = UTKFaceDataset(
            root_dir=data_cfg["root_dir"],
            transform=train_transform,
        )
        full_dataset_val = UTKFaceDataset(
            root_dir=data_cfg["root_dir"],
            transform=val_transform,
        )

        n_total = len(full_dataset_train)
        val_split = training_cfg["val_split"]
        n_val = n_total - int(n_total * (1.0 - val_split))  # = n_total - floor(0.9*n_total)
        n_train = n_total - n_val

        generator_seed = torch.Generator().manual_seed(42)
        train_indices, val_indices = random_split(
            range(n_total), [n_train, n_val], generator=generator_seed
        )

        # Build Subset-like datasets that respect the per-split transforms.
        # We use a simple wrapper so each split uses its own transform.
        train_subset = _IndexedSubset(full_dataset_train, list(train_indices))
        val_subset = _IndexedSubset(full_dataset_val, list(val_indices))

        batch_size = training_cfg["batch_size"]

        self.train_loader = DataLoader(
            train_subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )
        self.val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        # ── Output directory ──────────────────────────────────────────────────
        self.output_dir = data_cfg["output_dir"]
        os.makedirs(self.output_dir, exist_ok=True)

        # ── Resume from checkpoint ────────────────────────────────────────────
        self.start_epoch = 1
        resume_path: Optional[str] = training_cfg.get("resume_checkpoint")
        if resume_path is not None:
            if not os.path.exists(resume_path):
                raise FileNotFoundError(f"Checkpoint not found: '{resume_path}'")
            resumed_epoch = load_checkpoint(
                path=resume_path,
                generator=self.generator,
                discriminator=self.discriminator,
                optimizer_g=self.optimizer_g,
                optimizer_d=self.optimizer_d,
                device=device,
            )
            self.start_epoch = resumed_epoch + 1
            logger.info("Resumed training from epoch %d", resumed_epoch)

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def train(self) -> None:
        """Run the full training loop over all configured epochs.

        For each epoch:
        1. Runs ``_train_epoch`` to update model weights.
        2. Runs ``_validate_epoch`` to compute validation losses.
        3. Calls ``_log_epoch`` to print and persist metrics.
        4. Saves a checkpoint every ``checkpoint_every`` epochs.
        5. Saves a sample grid every ``sample_every`` epochs.

        Handles ``KeyboardInterrupt`` by saving an emergency checkpoint before
        re-raising the exception.
        """
        training_cfg = self.config["training"]
        total_epochs = training_cfg["epochs"]
        checkpoint_every = training_cfg["checkpoint_every"]
        sample_every = training_cfg["sample_every"]

        try:
            for epoch in range(self.start_epoch, total_epochs + 1):
                train_losses = self._train_epoch(epoch)
                val_losses = self._validate_epoch(epoch)
                self._log_epoch(epoch, train_losses, val_losses)

                if epoch % checkpoint_every == 0:
                    self._save_checkpoint(epoch)

                if epoch % sample_every == 0:
                    self._save_sample_grid(epoch)

        except KeyboardInterrupt:
            emergency_path = os.path.join(self.output_dir, "emergency_checkpoint.pt")
            logger.warning("KeyboardInterrupt received — saving emergency checkpoint to '%s'", emergency_path)
            save_checkpoint(
                path=emergency_path,
                epoch=epoch,  # type: ignore[possibly-undefined]  # epoch is defined if loop ran ≥1 iter
                generator=self.generator,
                discriminator=self.discriminator,
                optimizer_g=self.optimizer_g,
                optimizer_d=self.optimizer_d,
                config=self.config,
            )
            raise

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _train_epoch(self, epoch: int) -> dict:
        """Run one training epoch.

        For each batch:
        1. **Discriminator update**: generate fake images, compute
           ``L_D = lsgan_discriminator_loss + λ_age * age_classification_loss``
           on real images, backpropagate, and step ``optimizer_d``.
        2. **Generator update**: compute
           ``L_G = λ_adv * lsgan_generator_loss + λ_id * identity_loss + λ_age * age_classification_loss``
           on fake images, backpropagate, and step ``optimizer_g``.

        Args:
            epoch: Current epoch number (1-indexed).

        Returns:
            Dict with mean losses over the epoch:
            ``{loss_g, loss_d, loss_identity, loss_age}``.
        """
        self.generator.train()
        self.discriminator.train()

        total_loss_g = 0.0
        total_loss_d = 0.0
        total_loss_identity = 0.0
        total_loss_age = 0.0
        n_batches = 0

        for real_imgs, real_age_labels in self.train_loader:
            real_imgs = real_imgs.to(self.device)
            real_age_labels = real_age_labels.to(self.device)

            batch_size = real_imgs.size(0)

            # Random target age labels for generation
            target_age = torch.randint(
                0, self.config["model"]["num_age_groups"],
                (batch_size,),
                dtype=torch.long,
                device=self.device,
            )

            # ── 1. Discriminator update ───────────────────────────────────────
            with torch.no_grad():
                fake_imgs = self.generator(real_imgs, target_age)

            real_rf, real_age_logits = self.discriminator(real_imgs)
            fake_rf_d, _ = self.discriminator(fake_imgs.detach())

            loss_d_adv = lsgan_discriminator_loss(real_rf, fake_rf_d)
            loss_d_age = age_classification_loss(real_age_logits, real_age_labels)
            loss_d = loss_d_adv + self.lambda_age * loss_d_age

            self.optimizer_d.zero_grad()
            loss_d.backward()
            self.optimizer_d.step()

            # ── 2. Generator update ───────────────────────────────────────────
            # Re-generate so gradients flow through the generator
            fake_imgs_g = self.generator(real_imgs, target_age)
            fake_rf_g, fake_age_logits_g = self.discriminator(fake_imgs_g)

            loss_g_adv = lsgan_generator_loss(fake_rf_g)
            loss_g_id = identity_loss(
                fake_imgs_g,
                real_imgs,
                self.vgg_loss,
                lambda_l1=self.lambda_l1,
                lambda_perc=self.lambda_perc,
            )
            loss_g_age = age_classification_loss(fake_age_logits_g, target_age)

            loss_g = (
                self.lambda_adv * loss_g_adv
                + self.lambda_id * loss_g_id
                + self.lambda_age * loss_g_age
            )

            self.optimizer_g.zero_grad()
            loss_g.backward()
            self.optimizer_g.step()

            # ── Accumulate ────────────────────────────────────────────────────
            total_loss_g += loss_g.item()
            total_loss_d += loss_d.item()
            total_loss_identity += loss_g_id.item()
            total_loss_age += loss_g_age.item()
            n_batches += 1

        denom = max(n_batches, 1)
        return {
            "loss_g": total_loss_g / denom,
            "loss_d": total_loss_d / denom,
            "loss_identity": total_loss_identity / denom,
            "loss_age": total_loss_age / denom,
        }

    def _validate_epoch(self, epoch: int) -> dict:
        """Run one validation epoch (no gradient updates).

        Args:
            epoch: Current epoch number (1-indexed).

        Returns:
            Dict with mean losses over the validation set:
            ``{loss_g, loss_d, loss_identity, loss_age}``.
        """
        self.generator.eval()
        self.discriminator.eval()

        total_loss_g = 0.0
        total_loss_d = 0.0
        total_loss_identity = 0.0
        total_loss_age = 0.0
        n_batches = 0

        with torch.no_grad():
            for real_imgs, real_age_labels in self.val_loader:
                real_imgs = real_imgs.to(self.device)
                real_age_labels = real_age_labels.to(self.device)

                batch_size = real_imgs.size(0)

                target_age = torch.randint(
                    0, self.config["model"]["num_age_groups"],
                    (batch_size,),
                    dtype=torch.long,
                    device=self.device,
                )

                fake_imgs = self.generator(real_imgs, target_age)

                real_rf, real_age_logits = self.discriminator(real_imgs)
                fake_rf_d, _ = self.discriminator(fake_imgs)

                loss_d_adv = lsgan_discriminator_loss(real_rf, fake_rf_d)
                loss_d_age = age_classification_loss(real_age_logits, real_age_labels)
                loss_d = loss_d_adv + self.lambda_age * loss_d_age

                fake_rf_g, fake_age_logits_g = self.discriminator(fake_imgs)

                loss_g_adv = lsgan_generator_loss(fake_rf_g)
                loss_g_id = identity_loss(
                    fake_imgs,
                    real_imgs,
                    self.vgg_loss,
                    lambda_l1=self.lambda_l1,
                    lambda_perc=self.lambda_perc,
                )
                loss_g_age = age_classification_loss(fake_age_logits_g, target_age)

                loss_g = (
                    self.lambda_adv * loss_g_adv
                    + self.lambda_id * loss_g_id
                    + self.lambda_age * loss_g_age
                )

                total_loss_g += loss_g.item()
                total_loss_d += loss_d.item()
                total_loss_identity += loss_g_id.item()
                total_loss_age += loss_g_age.item()
                n_batches += 1

        denom = max(n_batches, 1)
        return {
            "loss_g": total_loss_g / denom,
            "loss_d": total_loss_d / denom,
            "loss_identity": total_loss_identity / denom,
            "loss_age": total_loss_age / denom,
        }

    def _log_epoch(self, epoch: int, train_losses: dict, val_losses: dict) -> None:
        """Log epoch metrics to console and append to ``training_log.txt``.

        Args:
            epoch: Current epoch number.
            train_losses: Dict of mean training losses.
            val_losses: Dict of mean validation losses.
        """
        line = (
            f"Epoch {epoch} | "
            f"Train: loss_g={train_losses['loss_g']:.4f}, "
            f"loss_d={train_losses['loss_d']:.4f}, "
            f"loss_identity={train_losses['loss_identity']:.4f}, "
            f"loss_age={train_losses['loss_age']:.4f} | "
            f"Val: loss_g={val_losses['loss_g']:.4f}, "
            f"loss_d={val_losses['loss_d']:.4f}, "
            f"loss_identity={val_losses['loss_identity']:.4f}, "
            f"loss_age={val_losses['loss_age']:.4f}"
        )
        print(line)
        logger.info(line)

        log_path = os.path.join(self.output_dir, "training_log.txt")
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _save_checkpoint(self, epoch: int, emergency: bool = False) -> None:
        """Save a training checkpoint via ``save_checkpoint`` utility.

        Args:
            epoch: Current epoch number to embed in the checkpoint filename.
            emergency: If True, saves to ``emergency_checkpoint.pt``; otherwise
                uses the standard ``checkpoint_epoch_{epoch}.pt`` naming.
        """
        if emergency:
            filename = "emergency_checkpoint.pt"
        else:
            filename = f"checkpoint_epoch_{epoch}.pt"

        path = os.path.join(self.output_dir, filename)
        save_checkpoint(
            path=path,
            epoch=epoch,
            generator=self.generator,
            discriminator=self.discriminator,
            optimizer_g=self.optimizer_g,
            optimizer_d=self.optimizer_d,
            config=self.config,
        )

    def _save_sample_grid(self, epoch: int) -> None:
        """Generate and save a sample image grid for the current epoch.

        Fetches one batch from the validation DataLoader, runs the generator,
        and saves a side-by-side grid to ``samples_epoch_{epoch}.png``.

        Args:
            epoch: Current epoch number used in the output filename.
        """
        self.generator.eval()

        with torch.no_grad():
            # Grab the first batch from the validation loader
            batch = next(iter(self.val_loader))
            real_imgs, real_age_labels = batch
            real_imgs = real_imgs.to(self.device)
            real_age_labels = real_age_labels.to(self.device)

            generated_imgs = self.generator(real_imgs, real_age_labels)

        path = os.path.join(self.output_dir, f"samples_epoch_{epoch}.png")
        save_sample_grid(
            path=path,
            input_imgs=real_imgs.cpu(),
            generated_imgs=generated_imgs.cpu(),
            age_labels=real_age_labels.cpu(),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Internal helper: index-based subset that preserves the parent dataset's transform
# ──────────────────────────────────────────────────────────────────────────────

class _IndexedSubset(torch.utils.data.Dataset):
    """A lightweight subset that wraps a dataset and selects items by index list.

    Unlike ``torch.utils.data.Subset``, this class holds a reference to the
    *full* dataset (which already has the correct transform applied) and simply
    re-indexes into it.

    Args:
        dataset: The parent dataset.
        indices: List of integer indices to include in this subset.
    """

    def __init__(self, dataset: torch.utils.data.Dataset, indices: list) -> None:
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]
