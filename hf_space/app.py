"""
FaceAge AI — HuggingFace Spaces Entry Point
FastAPI app serving both the REST API and the Web UI.
"""
import io
import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import numpy as np
import torch
import torch.nn as nn
import antialiased_cnns
from PIL import Image
from torchvision import transforms
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────
VALID_AGE_GROUPS = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "61+"]
MAX_FILE_SIZE = 10 * 1024 * 1024
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}

AGE_GROUP_MAP = {"0-10":0,"11-20":1,"21-30":2,"31-40":3,"41-50":4,"51-60":5,"61+":6}
AGE_MIDPOINTS = {"0-10":0.05,"11-20":0.15,"21-30":0.25,"31-40":0.35,
                 "41-50":0.45,"51-60":0.55,"61+":0.70}

# ── Model Architecture ─────────────────────────────────────────────────────
class DownLayer(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.layer = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=1),
            antialiased_cnns.BlurPool(in_ch, stride=2),
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.LeakyReLU(inplace=True),
        )
    def forward(self, x): return self.layer(x)

class UpLayer(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.blur_upsample = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2),
            antialiased_cnns.BlurPool(out_ch, stride=1),
        )
        self.layer = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.LeakyReLU(inplace=True),
        )
    def forward(self, x, skip):
        x = self.blur_upsample(x)
        return self.layer(torch.cat([x, skip], dim=1))

class FaceAgingUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.init_conv = nn.Sequential(
            nn.Conv2d(5, 64, 3, padding=1), nn.LeakyReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.LeakyReLU(inplace=True),
        )
        self.down1 = DownLayer(64, 128)
        self.down2 = DownLayer(128, 256)
        self.down3 = DownLayer(256, 512)
        self.down4 = DownLayer(512, 1024)
        self.up1 = UpLayer(1024, 512)
        self.up2 = UpLayer(512, 256)
        self.up3 = UpLayer(256, 128)
        self.up4 = UpLayer(128, 64)
        self.final_conv = nn.Conv2d(64, 3, 1)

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

# ── Predictor ──────────────────────────────────────────────────────────────
class Predictor:
    def __init__(self):
        self.ready = False
        self.model = None
        self.mask = None
        self.small_mask = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load(self):
        try:
            ckpt_path = "pretrained/best_unet_model.pth"
            mask_dir  = "pretrained/assets"

            self.model = FaceAgingUNet().to(self.device)
            state = torch.load(ckpt_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state)
            self.model.eval()

            self.mask = torch.from_numpy(
                np.array(Image.open(f"{mask_dir}/mask1024.jpg").convert("L"))
            ).float() / 255.0
            self.small_mask = torch.from_numpy(
                np.array(Image.open(f"{mask_dir}/mask512.jpg").convert("L"))
            ).float() / 255.0

            self.ready = True
            logger.info("Model loaded on %s", self.device)
        except Exception as e:
            logger.error("Failed to load model: %s", e)

    def _sliding_window(self, inp, window=512, stride=256):
        device = self.device
        inp = inp.to(device)
        mask = self.mask.to(device)
        small = self.small_mask.to(device)
        n, c, h, w = inp.size()
        out = torch.zeros((n, 3, h, w), device=device)
        cnt = torch.zeros((n, 3, h, w), device=device)
        add = 2 if window % stride != 0 else 1
        for y in range(0, h - window + add, stride):
            for x in range(0, w - window + add, stride):
                win = inp[:, :, y:y+window, x:x+window]
                with torch.no_grad():
                    o = self.model(win)
                out[:, :, y:y+window, x:x+window] += o * small
                cnt[:, :, y:y+window, x:x+window] += small
        cnt = torch.clamp(cnt, min=1.0)
        out /= cnt
        out *= mask
        return out.cpu()

    def predict(self, image_bytes: bytes, age_group: str) -> bytes:
        if not self.ready:
            raise RuntimeError("Model not ready")
        if age_group not in AGE_GROUP_MAP:
            raise ValueError(f"Unknown age group: {age_group}")

        target_age = AGE_MIDPOINTS[age_group]
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(pil)

        # Face detection with mediapipe
        face_loc = self._detect_face(img_np)
        if face_loc is None:
            h, w = img_np.shape[:2]
            m = min(h, w) // 6
            face_loc = (m, w - m, h - m, m)

        top, right, bottom, left = face_loc
        fh, fw = bottom - top, right - left
        myt = int(fh * 0.63 * 0.85)
        myb = int(fh * 0.37 * 0.85)
        mx  = int(fw // (2 / 0.85))
        myt += 2 * mx - myt - myb

        l_y = max(0, top - myt);  r_y = min(img_np.shape[0], bottom + myb)
        l_x = max(0, left - mx);  r_x = min(img_np.shape[1], right + mx)
        crop = img_np[l_y:r_y, l_x:r_x]
        orig_size = crop.shape[:2]

        to_t = transforms.ToTensor()
        crop_t = to_t(crop)
        crop_r = transforms.Resize((1024, 1024), antialias=True)(crop_t)

        src_ch = torch.full_like(crop_r[:1], 0.25)
        tgt_ch = torch.full_like(crop_r[:1], target_age)
        inp = torch.cat([crop_r, src_ch, tgt_ch], 0).unsqueeze(0)

        aged = self._sliding_window(inp)
        aged_r = transforms.Resize(orig_size, antialias=True)(aged.squeeze(0))

        full = to_t(img_np)
        full[:, l_y:r_y, l_x:r_x] += aged_r
        full = torch.clamp(full, 0, 1)

        result = transforms.functional.to_pil_image(full)
        buf = io.BytesIO()
        result.save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    def _detect_face(self, img_np):
        try:
            import mediapipe as mp
            with mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.3
            ) as det:
                res = det.process(img_np)
                if not res.detections:
                    return None
                bb = res.detections[0].location_data.relative_bounding_box
                h, w = img_np.shape[:2]
                x1 = max(0, int(bb.xmin * w))
                y1 = max(0, int(bb.ymin * h))
                x2 = min(w, int((bb.xmin + bb.width) * w))
                y2 = min(h, int((bb.ymin + bb.height) * h))
                return (y1, x2, y2, x1)
        except Exception:
            return None

# ── App ────────────────────────────────────────────────────────────────────
predictor = Predictor()

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    predictor.load()
    yield

app = FastAPI(title="FaceAge AI", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# Serve static UI files
if os.path.isdir("ui"):
    app.mount("/ui", StaticFiles(directory="ui"), name="ui")

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI."""
    try:
        with open("ui/index.html", "r", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h1>FaceAge AI</h1><p>UI not found.</p>")

@app.get("/health")
async def health():
    if predictor.ready:
        return {"status": "ok"}
    return JSONResponse({"status": "unavailable"}, status_code=503)

@app.post("/api/age-transform")
async def age_transform(
    image: UploadFile = File(...),
    age_group: str = Form(...),
):
    if image.content_type not in ALLOWED_MIME:
        return JSONResponse({"detail": f"Unsupported type: {image.content_type}"}, 400)
    data = await image.read()
    if len(data) > MAX_FILE_SIZE:
        return JSONResponse({"detail": "File too large. Max 10 MB."}, 400)
    if age_group not in VALID_AGE_GROUPS:
        return JSONResponse({"detail": f"Invalid age_group. Valid: {', '.join(VALID_AGE_GROUPS)}"}, 422)
    if not predictor.ready:
        return JSONResponse({"detail": "Model not available"}, 503)
    try:
        result = predictor.predict(data, age_group)
        return Response(content=result, media_type="image/jpeg")
    except Exception as e:
        logger.error("Inference error: %s", e)
        return JSONResponse({"detail": str(e)}, 500)
