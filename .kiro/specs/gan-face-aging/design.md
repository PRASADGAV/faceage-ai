# Design Document: GAN Face Aging

## Overview

The GAN Face Aging system is a Conditional Generative Adversarial Network (cGAN) that transforms a face image to a target age group. It is structured as three cooperating subsystems:

1. **Training Pipeline** — loads UTKFace data, trains the Generator and Discriminator end-to-end, logs metrics, and saves checkpoints.
2. **Inference Service** — a FastAPI backend that loads a trained Generator checkpoint and exposes a REST API for age transformation.
3. **Web UI** — a browser-based frontend (plain HTML/CSS/JS) that lets users upload a photo, pick a target age group, and view the side-by-side result.

All hyperparameters and paths are centralised in a single YAML configuration file. The system runs on bare Python (no Docker) and targets both CUDA-capable GPUs and CPU-only machines.

### High-Level Architecture

```mermaid
flowchart TD
    subgraph Training["Training Pipeline (train.py)"]
        DS[UTKFace Dataset\nPreprocessor] --> DL[DataLoader]
        DL --> G[Generator\nU-Net + Age Embedding]
        DL --> D[Discriminator\nDual-Head + SpectralNorm]
        G <-->|adversarial| D
        VGG[VGG-16 frozen\nPerceptual Loss] --> G
        G --> CKPT[Checkpoints\n& Sample Grids]
        D --> LOG[training_log.txt]
    end

    subgraph Inference["Inference Service (api/main.py)"]
        CKPT -->|load at startup| GEN[Generator\nin-memory]
        API["/api/age-transform\nPOST"] --> PRE[Preprocessor]
        PRE --> GEN
        GEN --> POST[Post-process\n→ JPEG bytes]
        POST --> API
        HEALTH["/health GET"] --> GEN
    end

    subgraph Frontend["Web UI (ui/)"]
        BROWSER[Browser] -->|multipart form| API
        BROWSER -->|GET| HEALTH
    end
```

### Data Flow — Training

```
UTKFace images on disk
  → Preprocessor (resize 128×128, normalize [-1,1], parse age label, augment)
  → DataLoader (batched, shuffled)
  → [real_img, real_age_label]
        ↓ Discriminator update
        D(real_img) → [rf_score, age_logits]  → L_D_real
        G(real_img, target_age) → fake_img
        D(fake_img.detach()) → [rf_score, _]  → L_D_fake
        L_D = L_D_real + L_D_fake  → optimizer_D.step()
        ↓ Generator update
        D(fake_img) → [rf_score, age_logits]  → L_G_adv + L_G_age
        VGG(fake_img) vs VGG(real_img)        → L_G_perc
        L1(fake_img, real_img)                → L_G_l1
        L_G = λ_adv·L_G_adv + λ_id·(λ_l1·L_G_l1 + λ_perc·L_G_perc) + λ_age·L_G_age
        → optimizer_G.step()
```

### Data Flow — Inference

```
HTTP POST /api/age-transform
  multipart: image_file (JPEG/PNG/WebP ≤10 MB), age_group ("0-10" … "61+")
  → validate MIME type & size → HTTP 400 on failure
  → validate age_group string → HTTP 422 on failure
  → Preprocessor.preprocess_for_inference(image_bytes) → tensor (1,3,128,128)
  → age_group_str → age_index (int 0-6)
  → Generator.forward(tensor, age_index) → output tensor (1,3,128,128)
  → denormalize → PIL Image → JPEG bytes
  → HTTP 200 image/jpeg
```

---

## Architecture

### Package Layout

```
gan_face_aging/               # Python package root
├── config/
│   └── default.yaml          # canonical YAML config
├── data/
│   ├── __init__.py
│   ├── dataset.py            # UTKFaceDataset, age_to_group()
│   └── transforms.py         # build_transforms()
├── models/
│   ├── __init__.py
│   ├── generator.py          # UNetGenerator
│   ├── discriminator.py      # DualHeadDiscriminator
│   └── vgg_perceptual.py     # VGGPerceptualLoss
├── training/
│   ├── __init__.py
│   ├── losses.py             # lsgan_loss(), age_cls_loss(), identity_loss()
│   ├── trainer.py            # Trainer class
│   └── utils.py              # save_checkpoint(), load_checkpoint(), save_sample_grid()
├── inference/
│   ├── __init__.py
│   └── predictor.py          # AgeTransformPredictor
├── api/
│   ├── __init__.py
│   ├── main.py               # FastAPI app, lifespan handler
│   ├── routes.py             # /api/age-transform, /health
│   └── schemas.py            # Pydantic request/response models
├── ui/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── train.py                  # CLI entry point for training
├── serve.py                  # CLI entry point for inference service
└── tests/
    ├── test_dataset.py
    ├── test_generator.py
    ├── test_discriminator.py
    ├── test_losses.py
    ├── test_predictor.py
    └── test_api.py
```

### Technology Choices

| Concern | Choice | Rationale |
|---|---|---|
| Deep learning | PyTorch 2.x | Dominant research framework; dynamic graphs ease debugging |
| Model zoo / VGG-16 | torchvision | Ships VGG-16 with pretrained ImageNet weights; no extra dependency |
| Spectral normalization | `torch.nn.utils.spectral_norm` | Built-in; no third-party library needed |
| Image I/O | Pillow | Lightweight; handles JPEG/PNG/WebP decode/encode |
| API server | FastAPI + Uvicorn | Async, auto-docs, Pydantic validation; minimal overhead |
| Config | PyYAML | Human-readable; standard in ML projects |
| Logging | Python `logging` stdlib | Zero dependencies; structured enough for training logs |
| Testing | pytest + hypothesis | pytest is the Python standard; hypothesis for property-based tests |
| PBT library | hypothesis | Mature, well-maintained, integrates with pytest |

---

## Components and Interfaces

### 2.1 `data/dataset.py` — UTKFaceDataset

```python
AGE_GROUPS = [(0,10),(11,20),(21,30),(31,40),(41,50),(51,60),(61,116)]

def age_to_group(age: int) -> int:
    """Map integer age [0,116] → group index [0,6]. Raises ValueError outside range."""

class UTKFaceDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        augment: bool = False,
    ) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        """Returns (image_tensor, age_group_index)."""
```

Filename parsing regex: `^(\d+)_(\d+)_(\d+)_\d+\.jpg$`  
Files that do not match or have age outside [0, 116] are skipped with a `logging.warning`.

### 2.2 `data/transforms.py` — build_transforms

```python
def build_transforms(augment: bool = False) -> transforms.Compose:
    """
    Returns a torchvision transform pipeline:
      - Resize(128, 128)
      - RandomHorizontalFlip(p=0.5)  [only when augment=True]
      - ToTensor()
      - Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    """
```

### 2.3 `models/generator.py` — UNetGenerator

```python
class EncoderBlock(nn.Module):
    """Conv2d(stride=2) → BatchNorm2d → LeakyReLU(0.2)"""

class DecoderBlock(nn.Module):
    """ConvTranspose2d(stride=2) → BatchNorm2d → ReLU  [+ optional Dropout]"""

class UNetGenerator(nn.Module):
    def __init__(self, img_channels: int = 3, num_age_groups: int = 7, embed_dim: int = 64) -> None:
        """
        Encoder stages (channel progression): 3→64→128→256→512
        Bottleneck: 512 + embed_dim channels after age embedding concat
        Decoder stages (with skip connections): 512→256→128→64→3
        Final layer: Conv2d → Tanh
        """

    def forward(self, x: Tensor, age_label: Tensor) -> Tensor:
        """
        x: (B, 3, 128, 128) in [-1, 1]
        age_label: (B,) int64 in [0, 6]
        Returns: (B, 3, 128, 128) in [-1, 1]
        Raises ValueError if age_label contains values outside [0, 6].
        """
```

**Encoder channel progression:**

| Stage | Input ch | Output ch | Spatial |
|---|---|---|---|
| enc1 | 3 | 64 | 64×64 |
| enc2 | 64 | 128 | 32×32 |
| enc3 | 128 | 256 | 16×16 |
| enc4 | 256 | 512 | 8×8 |
| bottleneck | 512 | 512 | 4×4 |

Age embedding (dim=64) is spatially broadcast and concatenated at the bottleneck (4×4), making bottleneck input 512+64=576 channels.

**Decoder channel progression (with skip concat):**

| Stage | Input ch (after skip) | Output ch | Spatial |
|---|---|---|---|
| dec4 | 576+512=1088→512 | 512 | 8×8 |
| dec3 | 512+256=768 | 256 | 16×16 |
| dec2 | 256+128=384 | 128 | 32×32 |
| dec1 | 128+64=192 | 64 | 64×64 |
| out | 64 | 3 | 128×128 |

### 2.4 `models/discriminator.py` — DualHeadDiscriminator

```python
class SpectralConvBlock(nn.Module):
    """spectral_norm(Conv2d(stride=2)) → LeakyReLU(0.2)  [no BatchNorm]"""

class DualHeadDiscriminator(nn.Module):
    def __init__(self, img_channels: int = 3, num_age_groups: int = 7) -> None:
        """
        Shared backbone (4 SpectralConvBlocks): 3→64→128→256→512
        Real/fake head: AdaptiveAvgPool2d(1) → Flatten → Linear(512, 1)
        Age head:       AdaptiveAvgPool2d(1) → Flatten → Linear(512, 7)
        """

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        x: (B, 3, 128, 128) in [-1, 1]
        Returns: (rf_logits (B,1), age_logits (B,7))
        Raises ValueError if x contains values outside [-1, 1].
        """
```

### 2.5 `models/vgg_perceptual.py` — VGGPerceptualLoss

```python
class VGGPerceptualLoss(nn.Module):
    def __init__(self) -> None:
        """
        Loads torchvision.models.vgg16(pretrained=True).
        Extracts features up to relu3_3 (features[:16]).
        Freezes all parameters (requires_grad=False).
        Registers ImageNet normalization as a buffer.
        """

    def forward(self, generated: Tensor, target: Tensor) -> Tensor:
        """
        Both tensors: (B, 3, 128, 128) in [-1, 1].
        Denormalizes from [-1,1] to [0,1], applies ImageNet norm,
        extracts relu3_3 features, returns MSE between feature maps.
        """
```

### 2.6 `training/losses.py`

```python
def lsgan_generator_loss(fake_rf_logits: Tensor) -> Tensor:
    """MSE(fake_rf_logits, ones_like(fake_rf_logits))"""

def lsgan_discriminator_loss(real_rf_logits: Tensor, fake_rf_logits: Tensor) -> Tensor:
    """0.5 * [MSE(real, 1) + MSE(fake, 0)]"""

def age_classification_loss(age_logits: Tensor, age_labels: Tensor) -> Tensor:
    """CrossEntropyLoss(age_logits, age_labels)"""

def identity_loss(
    generated: Tensor,
    original: Tensor,
    vgg_loss: VGGPerceptualLoss,
    lambda_l1: float = 1.0,
    lambda_perc: float = 1.0,
) -> Tensor:
    """lambda_l1 * L1(generated, original) + lambda_perc * vgg_loss(generated, original)"""
```

### 2.7 `training/trainer.py` — Trainer

```python
class Trainer:
    def __init__(self, config: dict, device: torch.device) -> None:
        """
        Instantiates Generator, Discriminator, VGGPerceptualLoss.
        Creates Adam optimizers with lr=config['lr'], betas=(0.5, 0.999).
        Builds DataLoaders for train/val splits (seed=42).
        """

    def train(self) -> None:
        """Outer epoch loop. Calls _train_epoch() then _validate_epoch()."""

    def _train_epoch(self, epoch: int) -> dict[str, float]:
        """
        Iterates DataLoader.
        Per batch:
          1. D update: compute L_D on real + fake, optimizer_D.step()
          2. G update: compute L_G, optimizer_G.step()
        Returns dict of mean losses for the epoch.
        """

    def _validate_epoch(self, epoch: int) -> dict[str, float]:
        """Runs Generator and Discriminator in eval mode on val set. Returns loss dict."""

    def _save_checkpoint(self, epoch: int, emergency: bool = False) -> None: ...
    def _save_sample_grid(self, epoch: int) -> None: ...
    def _log_epoch(self, epoch: int, train_losses: dict, val_losses: dict) -> None: ...
```

### 2.8 `inference/predictor.py` — AgeTransformPredictor

```python
AGE_GROUP_MAP: dict[str, int] = {
    "0-10": 0, "11-20": 1, "21-30": 2, "31-40": 3,
    "41-50": 4, "51-60": 5, "61+": 6,
}

class AgeTransformPredictor:
    def __init__(self, checkpoint_path: str, device: torch.device) -> None:
        """
        Loads Generator weights from checkpoint.
        Sets Generator to eval mode.
        Stores device reference.
        Sets self.ready = True on success, False on failure.
        """

    def predict(self, image_bytes: bytes, age_group_str: str) -> bytes:
        """
        1. Decode image_bytes → PIL Image → tensor (1,3,128,128)
        2. age_group_str → age_index via AGE_GROUP_MAP
        3. Generator.forward(tensor, age_index) → output tensor
        4. Denormalize → PIL Image → JPEG bytes
        Returns JPEG bytes.
        Raises ValueError for unknown age_group_str.
        """
```

### 2.9 `api/main.py` — FastAPI Application

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load predictor at startup; set app.state.predictor."""
    ...
    yield
    # cleanup if needed

app = FastAPI(title="GAN Face Aging API", lifespan=lifespan)
app.include_router(router)
```

### 2.10 `api/routes.py`

```python
@router.post("/api/age-transform", response_class=Response)
async def age_transform(
    image: UploadFile = File(...),
    age_group: str = Form(...),
    request: Request = ...,
) -> Response:
    """
    Validates MIME type (image/jpeg, image/png, image/webp) → 400 on failure.
    Validates file size ≤ 10 MB → 400 on failure.
    Validates age_group in AGE_GROUP_MAP → 422 on failure.
    Calls predictor.predict() → returns JPEG Response.
    Returns 503 if predictor not ready.
    """

@router.get("/health")
async def health(request: Request) -> dict:
    """Returns {"status": "ok"} (200) or {"status": "unavailable"} (503)."""
```

### 2.11 `api/schemas.py`

```python
VALID_AGE_GROUPS = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "61+"]
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
```

### 2.12 Web UI (`ui/`)

Plain HTML/CSS/JS — no build step required.

- `index.html`: form with `<input type="file" accept="image/jpeg,image/png,image/webp">`, `<select>` for age groups, submit button, two `<img>` placeholders for original and result.
- `app.js`: handles file selection (preview via `FileReader`), client-side size validation (≤10 MB), `fetch()` POST to `/api/age-transform`, loading spinner, error display, 35-second `AbortController` timeout, side-by-side display on success.
- `style.css`: responsive two-column layout for image comparison.

---

## Data Models

### Configuration Schema (`config/default.yaml`)

```yaml
# Paths
data:
  root_dir: "data/UTKFace"
  output_dir: "outputs"

# Reproducibility
seed: 42

# Model
model:
  img_size: 128
  img_channels: 3
  num_age_groups: 7
  embed_dim: 64

# Training
training:
  epochs: 100
  batch_size: 32
  lr: 0.0002
  betas: [0.5, 0.999]
  val_split: 0.1
  checkpoint_every: 10
  sample_every: 5
  resume_checkpoint: null   # path or null

# Loss weights
loss:
  lambda_adv: 1.0
  lambda_id: 10.0
  lambda_age: 5.0
  lambda_l1: 1.0
  lambda_perc: 1.0

# Inference
inference:
  checkpoint_path: "outputs/checkpoint_epoch_100.pt"
  device: "auto"   # "auto" | "cuda" | "cpu"
```

### Checkpoint Format

```python
{
    "epoch": int,
    "generator_state_dict": OrderedDict,       # Generator.state_dict()
    "discriminator_state_dict": OrderedDict,   # Discriminator.state_dict()
    "optimizer_g_state_dict": dict,            # Adam state for G
    "optimizer_d_state_dict": dict,            # Adam state for D
    "config": dict,                            # full config snapshot
}
```

### Internal Tensor Contracts

| Tensor | Shape | Dtype | Range |
|---|---|---|---|
| Image input to G/D | (B, 3, 128, 128) | float32 | [-1, 1] |
| Age label | (B,) | int64 | [0, 6] |
| G output | (B, 3, 128, 128) | float32 | [-1, 1] |
| D real/fake logits | (B, 1) | float32 | ℝ (raw) |
| D age logits | (B, 7) | float32 | ℝ (raw) |
| VGG feature maps | (B, C, H, W) | float32 | ℝ |

### Age Group Mapping

| Index | Label | Age Range |
|---|---|---|
| 0 | "0-10" | 0–10 |
| 1 | "11-20" | 11–20 |
| 2 | "21-30" | 21–30 |
| 3 | "31-40" | 31–40 |
| 4 | "41-50" | 41–50 |
| 5 | "51-60" | 51–60 |
| 6 | "61+" | 61–116 |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Preprocessor output values are in [-1, 1]

*For any* RGB image of any size, after applying the preprocessor transform, all pixel values in the resulting tensor SHALL be in the range [-1.0, 1.0].

**Validates: Requirements 1.2**

---

### Property 2: Age group mapping is correct and complete

*For any* integer age in [0, 116], `age_to_group(age)` SHALL return an integer in [0, 6] that corresponds to the correct age bucket as defined in the AGE_GROUPS table.

**Validates: Requirements 1.3, 1.7**

---

### Property 3: Invalid filenames and out-of-range ages are skipped

*For any* collection of UTKFace filenames where some do not match the expected pattern `[age]_[gender]_[race]_[datetime].jpg` or contain ages outside [0, 116], the resulting dataset SHALL not include those files, and its length SHALL equal only the count of valid files.

**Validates: Requirements 1.4, 1.8**

---

### Property 4: Dataset split ratio is preserved

*For any* dataset of size N ≥ 2, splitting with val_split=0.1 and seed=42 SHALL produce a training set of size floor(0.9 * N) and a validation set of size N - floor(0.9 * N), with no overlap between the two sets.

**Validates: Requirements 1.6**

---

### Property 5: Generator output shape and range invariant

*For any* batch of images of shape (B, 3, 128, 128) with values in [-1, 1] and any age labels in [0, 6], the Generator SHALL produce an output tensor of shape (B, 3, 128, 128) with all values in [-1.0, 1.0].

**Validates: Requirements 2.1, 2.6, 2.7**

---

### Property 6: Generator rejects invalid age labels

*For any* integer age label outside [0, 6] (i.e., negative or greater than 6), the Generator SHALL raise a `ValueError` before performing any forward pass computation.

**Validates: Requirements 2.8**

---

### Property 7: Discriminator output shapes are correct for all valid inputs

*For any* batch of images of shape (B, 3, 128, 128) with values in [-1, 1], the Discriminator SHALL return exactly two tensors: a real/fake logit tensor of shape (B, 1) and an age logit tensor of shape (B, 7), without raising a runtime error.

**Validates: Requirements 3.1, 3.2, 3.6**

---

### Property 8: Discriminator rejects out-of-range input values

*For any* image tensor containing at least one value outside [-1, 1], the Discriminator SHALL raise a `ValueError` before performing any forward pass computation.

**Validates: Requirements 3.7**

---

### Property 9: LSGAN loss formula correctness

*For any* pair of real and fake logit tensors, `lsgan_discriminator_loss(real_logits, fake_logits)` SHALL equal `0.5 * (MSE(real_logits, ones) + MSE(fake_logits, zeros))`, and `lsgan_generator_loss(fake_logits)` SHALL equal `MSE(fake_logits, ones)`.

**Validates: Requirements 4.1**

---

### Property 10: Age classification loss formula correctness

*For any* age logit tensor of shape (B, 7) and integer label tensor of shape (B,) with values in [0, 6], `age_classification_loss(logits, labels)` SHALL equal `torch.nn.functional.cross_entropy(logits, labels)`.

**Validates: Requirements 4.2**

---

### Property 11: Identity loss formula correctness

*For any* pair of generated and original image tensors and any positive λ_l1 and λ_perc values, `identity_loss(generated, original, vgg, lambda_l1, lambda_perc)` SHALL equal `lambda_l1 * L1(generated, original) + lambda_perc * vgg(generated, original)`.

**Validates: Requirements 4.3**

---

### Property 12: Total loss composition correctness

*For any* combination of individual loss component values and any positive λ values, the total Generator loss SHALL equal `λ_adv * L_adv + λ_id * L_id + λ_age * L_age_G` and the total Discriminator loss SHALL equal `L_adv_D + λ_age * L_age_D`, matching the formulas exactly.

**Validates: Requirements 4.4, 4.5**

---

### Property 13: Checkpoint round-trip preserves all states

*For any* Generator state, Discriminator state, and optimizer states, saving a checkpoint and then loading it SHALL restore all model weights and optimizer states to values identical (bit-for-bit) to those before saving.

**Validates: Requirements 5.5**

---

### Property 14: Inference preprocessing is consistent with training preprocessing

*For any* image, preprocessing it via the training `build_transforms()` pipeline and preprocessing it via the inference `AgeTransformPredictor` pipeline SHALL produce identical tensors (same shape, same values within floating-point tolerance).

**Validates: Requirements 6.2**

---

### Property 15: API rejects invalid file uploads

*For any* uploaded file whose MIME type is not one of `{image/jpeg, image/png, image/webp}` or whose size exceeds 10 MB, the `/api/age-transform` endpoint SHALL return HTTP 400 with a JSON body containing a non-empty `detail` field.

**Validates: Requirements 6.4**

---

### Property 16: API rejects invalid age group strings

*For any* string that is not one of the seven valid age group values (`"0-10"`, `"11-20"`, `"21-30"`, `"31-40"`, `"41-50"`, `"51-60"`, `"61+"`), the `/api/age-transform` endpoint SHALL return HTTP 422 with a JSON body containing a `detail` field that lists all valid age group values.

**Validates: Requirements 6.5**

---

### Property 17: Configuration round-trip preserves all hyperparameter values

*For any* set of valid hyperparameter values written to a YAML configuration file, loading that file via the config loader SHALL produce a dictionary where every written value is retrievable and equals the original value.

**Validates: Requirements 8.1**

---

### Property 18: Seed setting produces reproducible results

*For any* integer seed value, setting the PyTorch, NumPy, and Python random seeds to that value and then performing identical random operations twice SHALL produce identical results both times.

**Validates: Requirements 8.3**

---

### Property 19: Missing required config key error names the key

*For any* required configuration key K, if a config file is loaded with K absent, the system SHALL raise an error whose message contains the string representation of K.

**Validates: Requirements 8.5**

---

## Error Handling

### Dataset Loading Errors

| Condition | Behaviour |
|---|---|
| Filename does not match pattern | `logging.warning(f"Skipping {filename}: invalid format")` — file excluded from dataset |
| Age outside [0, 116] | `logging.warning(f"Skipping {filename}: age {age} out of range")` — file excluded |
| Dataset directory missing or empty | `raise FileNotFoundError(f"Dataset directory '{root_dir}' is missing or empty")` — halts before split |

### Model Forward Pass Errors

| Condition | Behaviour |
|---|---|
| Generator receives age_label outside [0, 6] | `raise ValueError(f"age_label must be in [0, 6], got {label}")` |
| Discriminator receives tensor with values outside [-1, 1] | `raise ValueError(f"Input tensor values must be in [-1, 1]")` |

### Training Pipeline Errors

| Condition | Behaviour |
|---|---|
| Checkpoint path provided but does not exist | `raise FileNotFoundError(f"Checkpoint not found: '{path}'")` — halts before training |
| Checkpoint file exists but cannot be loaded | `raise RuntimeError(f"Failed to load checkpoint from '{path}': {cause}")` |
| KeyboardInterrupt during training | Catches interrupt, saves emergency checkpoint to `outputs/emergency_checkpoint.pt`, then re-raises |

### Configuration Errors

| Condition | Behaviour |
|---|---|
| Config file path does not exist | `raise FileNotFoundError(f"Config file not found: '{path}'")` |
| Config file is not valid YAML | `raise ValueError(f"Config file '{path}' is not valid YAML: {cause}")` |
| Required key missing | `raise KeyError(f"Required config key '{key}' is missing")` |
| Lambda value ≤ 0 or non-finite | `raise ValueError(f"Config key '{key}' must be a positive finite number, got {value}")` |

### Inference Service Errors

| Condition | Behaviour |
|---|---|
| Checkpoint missing at startup | Log error; set `predictor.ready = False`; `/health` → 503; `/api/age-transform` → 503 `{"detail": "Model not available"}` |
| Invalid MIME type or file > 10 MB | HTTP 400 `{"detail": "<specific reason>"}` |
| Invalid age_group string | HTTP 422 `{"detail": "Invalid age_group. Valid values: 0-10, 11-20, 21-30, 31-40, 41-50, 51-60, 61+"}` |
| Predictor not ready | HTTP 503 `{"detail": "Model not available"}` |

---

## Testing Strategy

### Dual Testing Approach

The system uses both **unit/example-based tests** and **property-based tests** (via [Hypothesis](https://hypothesis.readthedocs.io/)) for comprehensive coverage.

- **Unit tests** cover specific examples, integration points, architectural checks, and error conditions.
- **Property tests** verify universal invariants across a wide range of generated inputs.

### Property-Based Testing Configuration

- Library: **Hypothesis** (`pip install hypothesis`)
- Minimum iterations per property: **100** (Hypothesis default; increase via `@settings(max_examples=200)` for critical properties)
- Each property test references its design property via a comment tag:
  ```python
  # Feature: gan-face-aging, Property 5: Generator output shape and range invariant
  ```

### Test File Mapping

| Test file | Covers |
|---|---|
| `tests/test_dataset.py` | Properties 2, 3, 4; Examples 1.5, 1.9 |
| `tests/test_transforms.py` | Property 1; Example 1.5 |
| `tests/test_generator.py` | Properties 5, 6; Examples 2.2, 2.3, 2.4 |
| `tests/test_discriminator.py` | Properties 7, 8; Examples 3.3, 3.4, 3.5 |
| `tests/test_losses.py` | Properties 9, 10, 11, 12; Example 4.6, 4.7 |
| `tests/test_trainer.py` | Property 13; Examples 5.1–5.9 |
| `tests/test_predictor.py` | Property 14; Examples 6.6, 6.9 |
| `tests/test_api.py` | Properties 15, 16; Examples 6.1, 6.3, 6.7 |
| `tests/test_config.py` | Properties 17, 18, 19; Examples 8.2, 8.4, 8.6 |

### Example Property Test Sketch

```python
# tests/test_generator.py
from hypothesis import given, settings
from hypothesis import strategies as st
import torch
from gan_face_aging.models.generator import UNetGenerator

# Feature: gan-face-aging, Property 5: Generator output shape and range invariant
@given(
    batch_size=st.integers(min_value=1, max_value=4),
    age_label=st.integers(min_value=0, max_value=6),
)
@settings(max_examples=100)
def test_generator_output_shape_and_range(batch_size, age_label):
    gen = UNetGenerator()
    gen.eval()
    x = torch.rand(batch_size, 3, 128, 128) * 2 - 1  # uniform in [-1, 1]
    labels = torch.full((batch_size,), age_label, dtype=torch.long)
    with torch.no_grad():
        out = gen(x, labels)
    assert out.shape == (batch_size, 3, 128, 128)
    assert out.min() >= -1.0 - 1e-6
    assert out.max() <= 1.0 + 1e-6
```

### Unit Test Approach

- **Architectural checks**: Instantiate models and inspect `named_modules()` to verify layer types, counts, and normalization.
- **Loss formula checks**: Compute losses with known inputs and compare to hand-calculated expected values.
- **API tests**: Use FastAPI `TestClient` with mock predictor to test all HTTP status codes and response bodies.
- **Config tests**: Write temp YAML files and verify loading behaviour.

### Integration / Smoke Tests

- **Performance**: Manual timing test on target hardware to verify ≤10s (GPU) / ≤30s (CPU) per inference.
- **Browser compatibility**: Manual cross-browser test on Chrome 120+, Firefox 120+, Safari 17+.
- **End-to-end training**: Run 2 epochs on a small subset of UTKFace to verify the full pipeline executes without error.
