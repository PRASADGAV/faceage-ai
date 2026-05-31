"""PretrainedAgePredictor: uses the Robys01/face-aging pretrained UNet for inference."""

import io
import logging
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import antialiased_cnns
from PIL import Image
from torchvision import transforms

logger = logging.getLogger(__name__)

# Age group label -> midpoint age (used as target_age / 100)
AGE_GROUP_MAP: dict[str, int] = {
    "0-10": 0, "11-20": 1, "21-30": 2, "31-40": 3,
    "41-50": 4, "51-60": 5, "61+": 6,
}

AGE_GROUP_MIDPOINTS: dict[str, float] = {
    "0-10":  0.05,
    "11-20": 0.15,
    "21-30": 0.25,
    "31-40": 0.35,
    "41-50": 0.45,
    "51-60": 0.55,
    "61+":   0.70,
}

# ── Model architecture (copied from Robys01/Face-Aging) ──────────────────────

class DownLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=1),
            antialiased_cnns.BlurPool(in_channels, stride=2),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.layer(x)


class UpLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.blur_upsample = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, padding=0),
            antialiased_cnns.BlurPool(out_channels, stride=1),
        )
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.blur_upsample(x)
        x = torch.cat([x, skip], dim=1)
        return self.layer(x)


class PretrainedUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(5, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
        )
        self.down1 = DownLayer(64, 128)
        self.down2 = DownLayer(128, 256)
        self.down3 = DownLayer(256, 512)
        self.down4 = DownLayer(512, 1024)
        self.up1 = UpLayer(1024, 512)
        self.up2 = UpLayer(512, 256)
        self.up3 = UpLayer(256, 128)
        self.up4 = UpLayer(128, 64)
        self.final_conv = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):
        x0 = self.init_conv(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return self.final_conv(x)


# ── Face detection using mediapipe ───────────────────────────────────────────

def detect_face_bbox(image_np: np.ndarray):
    """Return (top, right, bottom, left) face bounding box using mediapipe, or None."""
    try:
        import mediapipe as mp
        mp_face = mp.solutions.face_detection
        with mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.3) as detector:
            results = detector.process(image_np)
            if not results.detections:
                return None
            det = results.detections[0]
            bb = det.location_data.relative_bounding_box
            h, w = image_np.shape[:2]
            x1 = max(0, int(bb.xmin * w))
            y1 = max(0, int(bb.ymin * h))
            x2 = min(w, int((bb.xmin + bb.width) * w))
            y2 = min(h, int((bb.ymin + bb.height) * h))
            # Return in face_recognition format: (top, right, bottom, left)
            return (y1, x2, y2, x1)
    except Exception as e:
        logger.warning("Face detection failed: %s", e)
        return None


# ── Sliding window inference ──────────────────────────────────────────────────

def _sliding_window(input_tensor, model, mask, small_mask, window_size=512, stride=256):
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    mask = mask.to(device)
    small_mask = small_mask.to(device)

    n, c, h, w = input_tensor.size()
    output_tensor = torch.zeros((n, 3, h, w), dtype=input_tensor.dtype, device=device)
    count_tensor = torch.zeros((n, 3, h, w), dtype=torch.float32, device=device)

    add = 2 if window_size % stride != 0 else 1
    for y in range(0, h - window_size + add, stride):
        for x in range(0, w - window_size + add, stride):
            window = input_tensor[:, :, y:y + window_size, x:x + window_size]
            with torch.no_grad():
                out = model(window)
            output_tensor[:, :, y:y + window_size, x:x + window_size] += out * small_mask
            count_tensor[:, :, y:y + window_size, x:x + window_size] += small_mask

    count_tensor = torch.clamp(count_tensor, min=1.0)
    output_tensor /= count_tensor
    output_tensor *= mask
    return output_tensor.cpu()


# ── Main predictor class ──────────────────────────────────────────────────────

class PretrainedAgePredictor:
    """Wraps the Robys01/face-aging pretrained UNet for production inference."""

    CHECKPOINT_PATH = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "pretrained", "best_unet_model.pth"
    )
    MASK_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..", "..", "pretrained", "assets"
    )

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.ready = False
        self.model = None

        try:
            ckpt_path = os.path.normpath(self.CHECKPOINT_PATH)
            mask_dir = os.path.normpath(self.MASK_DIR)

            self.model = PretrainedUNet().to(device)
            state = torch.load(ckpt_path, map_location=device, weights_only=False)
            self.model.load_state_dict(state)
            self.model.eval()

            # Load masks
            self.mask = torch.from_numpy(
                np.array(Image.open(os.path.join(mask_dir, "mask1024.jpg")).convert("L"))
            ).float() / 255.0
            self.small_mask = torch.from_numpy(
                np.array(Image.open(os.path.join(mask_dir, "mask512.jpg")).convert("L"))
            ).float() / 255.0

            self.ready = True
            logger.info("PretrainedAgePredictor loaded successfully.")
        except Exception as e:
            logger.error("PretrainedAgePredictor failed to load: %s", e)

    def predict(self, image_bytes: bytes, age_group_str: str) -> bytes:
        if not self.ready or self.model is None:
            raise RuntimeError("Predictor not ready.")

        if age_group_str not in AGE_GROUP_MAP:
            raise ValueError(
                f"Unknown age group '{age_group_str}'. "
                f"Valid values: {', '.join(AGE_GROUP_MAP.keys())}"
            )

        target_age = AGE_GROUP_MIDPOINTS[age_group_str]

        # Decode image
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image_np = np.array(pil_image)

        # Detect face
        face_loc = detect_face_bbox(image_np)
        if face_loc is None:
            # Fall back to center crop if no face detected
            h, w = image_np.shape[:2]
            margin = min(h, w) // 6
            face_loc = (margin, w - margin, h - margin, margin)

        top, right, bottom, left = face_loc
        fh, fw = bottom - top, right - left

        # Add margins
        margin_y_t = int(fh * 0.63 * 0.85)
        margin_y_b = int(fh * 0.37 * 0.85)
        margin_x = int(fw // (2 / 0.85))
        margin_y_t += 2 * margin_x - margin_y_t - margin_y_b

        l_y = max(0, top - margin_y_t)
        r_y = min(image_np.shape[0], bottom + margin_y_b)
        l_x = max(0, left - margin_x)
        r_x = min(image_np.shape[1], right + margin_x)

        cropped = image_np[l_y:r_y, l_x:r_x]
        orig_size = cropped.shape[:2]

        # Preprocess
        to_tensor = transforms.ToTensor()
        cropped_t = to_tensor(cropped)
        cropped_resized = transforms.Resize((1024, 1024), antialias=True)(cropped_t)

        # Source age: estimate from midpoint of "21-30" as default
        source_age = 0.25
        src_ch = torch.full_like(cropped_resized[:1], source_age)
        tgt_ch = torch.full_like(cropped_resized[:1], target_age)
        input_tensor = torch.cat([cropped_resized, src_ch, tgt_ch], dim=0).unsqueeze(0)

        # Run inference
        aged_crop = _sliding_window(input_tensor, self.model, self.mask, self.small_mask)

        # Resize back and blend
        aged_crop_resized = transforms.Resize(orig_size, antialias=True)(aged_crop.squeeze(0))
        full_image = to_tensor(image_np)
        full_image[:, l_y:r_y, l_x:r_x] += aged_crop_resized
        full_image = torch.clamp(full_image, 0, 1)

        result_pil = transforms.functional.to_pil_image(full_image)
        buf = io.BytesIO()
        result_pil.save(buf, format="JPEG", quality=92)
        return buf.getvalue()
