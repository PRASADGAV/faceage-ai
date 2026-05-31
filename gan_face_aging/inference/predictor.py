"""AgeTransformPredictor: wraps the Generator for single-image inference from raw bytes."""

import io
import logging
from typing import Optional

import torch
from PIL import Image

from gan_face_aging.data.transforms import build_transforms
from gan_face_aging.models.generator import UNetGenerator

logger = logging.getLogger(__name__)

AGE_GROUP_MAP: dict[str, int] = {
    "0-10": 0,
    "11-20": 1,
    "21-30": 2,
    "31-40": 3,
    "41-50": 4,
    "51-60": 5,
    "61+": 6,
}


class AgeTransformPredictor:
    """Wraps a trained UNetGenerator for single-image age transformation inference.

    Loads Generator weights from a checkpoint file at construction time.
    Sets self.ready = True on success, False on failure (no exception raised).
    """

    def __init__(self, checkpoint_path: str, device: torch.device) -> None:
        """Load Generator weights from checkpoint and prepare for inference.

        Args:
            checkpoint_path: Path to the checkpoint file saved during training.
            device: The torch device to run inference on (CPU or CUDA).
        """
        self.device = device
        self.generator: Optional[UNetGenerator] = None
        self.ready = False
        self._transform = build_transforms(augment=False)

        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            self.generator = UNetGenerator().to(device)
            self.generator.load_state_dict(checkpoint["generator_state_dict"])
            self.generator.eval()
            self.ready = True
            logger.info("AgeTransformPredictor: loaded checkpoint from '%s'", checkpoint_path)
        except FileNotFoundError:
            logger.error(
                "AgeTransformPredictor: checkpoint file not found at '%s'", checkpoint_path
            )
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "AgeTransformPredictor: failed to load checkpoint from '%s': %s",
                checkpoint_path,
                exc,
            )

    def predict(self, image_bytes: bytes, age_group_str: str) -> bytes:
        """Transform a face image to the target age group.

        Args:
            image_bytes: Raw bytes of the input image (JPEG, PNG, or WebP).
            age_group_str: Target age group string, e.g. "21-30".

        Returns:
            JPEG-encoded bytes of the generated aged image.

        Raises:
            ValueError: If age_group_str is not a valid key in AGE_GROUP_MAP.
            RuntimeError: If the predictor is not ready (checkpoint not loaded).
        """
        if not self.ready or self.generator is None:
            raise RuntimeError("Predictor is not ready — checkpoint was not loaded successfully.")

        # Step 1: Decode image_bytes → PIL Image → apply transform → tensor (1, 3, 128, 128)
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        tensor = self._transform(pil_image)          # (3, 128, 128)
        tensor = tensor.unsqueeze(0).to(self.device)  # (1, 3, 128, 128)

        # Step 2: Map age_group_str → age_index
        if age_group_str not in AGE_GROUP_MAP:
            raise ValueError(
                f"Unknown age group '{age_group_str}'. "
                f"Valid values: {', '.join(AGE_GROUP_MAP.keys())}"
            )
        age_index = AGE_GROUP_MAP[age_group_str]
        age_label = torch.tensor([age_index], dtype=torch.long, device=self.device)

        # Step 3: Run Generator under no_grad
        with torch.no_grad():
            output = self.generator(tensor, age_label)  # (1, 3, 128, 128) in [-1, 1]

        # Step 4: Denormalize from [-1, 1] to [0, 1], clamp, convert to uint8
        output = output * 0.5 + 0.5          # map [-1,1] → [0,1]
        output = output.clamp(0.0, 1.0)
        output = output.squeeze(0)            # (3, 128, 128)
        output_np = (output.cpu().numpy().transpose(1, 2, 0) * 255).astype("uint8")

        # Step 5: Convert to PIL Image and encode as JPEG bytes
        result_image = Image.fromarray(output_np, mode="RGB")
        buffer = io.BytesIO()
        result_image.save(buffer, format="JPEG")
        return buffer.getvalue()
