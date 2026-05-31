# Implementation Plan: GAN Face Aging

## Overview

Implement a Conditional GAN system for face aging/de-aging using PyTorch. The implementation follows the package layout defined in the design document, building incrementally from project scaffolding through data pipeline, model architecture, training pipeline, inference service, web UI, and tests. Each task builds on the previous, ending with full integration.

---

## Tasks

- [x] 1. Project scaffolding — package layout, config, and dependencies
  - [x] 1.1 Create the full package directory structure
    - Create all `__init__.py` files for `gan_face_aging/`, `data/`, `models/`, `training/`, `inference/`, `api/`, and `tests/`
    - Create empty placeholder files for every module listed in the design's package layout
    - Create `ui/` directory with empty `index.html`, `style.css`, `app.js`
    - _Requirements: 8.1, 8.2_

  - [x] 1.2 Write `config/default.yaml` with all required hyperparameters
    - Include all keys from the Configuration Schema in the design: `data`, `seed`, `model`, `training`, `loss`, `inference`
    - Use the exact default values specified: lr=0.0002, betas=[0.5,0.999], lambda_adv=1.0, lambda_id=10.0, lambda_age=5.0, lambda_l1=1.0, lambda_perc=1.0, embed_dim=64, img_size=128, val_split=0.1, checkpoint_every=10, sample_every=5
    - _Requirements: 8.1, 4.7_

  - [x] 1.3 Write `requirements.txt` with pinned dependencies
    - Pin: `torch>=2.0.0`, `torchvision>=0.15.0`, `Pillow>=10.0.0`, `fastapi>=0.110.0`, `uvicorn[standard]>=0.29.0`, `PyYAML>=6.0.1`, `pytest>=8.0.0`, `hypothesis>=6.100.0`, `httpx>=0.27.0`
    - _Requirements: 8.1_

  - [x] 1.4 Implement config loader in `training/utils.py`
    - Write `load_config(path: str) -> dict` that reads and validates the YAML file
    - Raise `FileNotFoundError` if path does not exist; raise `ValueError` if not valid YAML
    - Raise `KeyError(f"Required config key '{key}' is missing")` for any missing required key
    - Raise `ValueError` for any lambda value ≤ 0 or non-finite
    - Log full config contents to stdout at load time
    - _Requirements: 8.1, 8.4, 8.5, 8.6_

  - [ ]* 1.5 Write property tests for config loader
    - **Property 17: Configuration round-trip preserves all hyperparameter values**
    - **Validates: Requirements 8.1**
    - **Property 19: Missing required config key error names the key**
    - **Validates: Requirements 8.5**
    - _Test file: `tests/test_config.py`_

  - [ ]* 1.6 Write unit tests for config loader
    - Test missing config file path raises `FileNotFoundError`
    - Test invalid YAML raises `ValueError`
    - Test missing required key raises `KeyError` naming the key
    - Test lambda ≤ 0 raises `ValueError`
    - _Requirements: 8.5, 8.6_

- [x] 2. Data pipeline — dataset, transforms, and train/val split
  - [x] 2.1 Implement `data/transforms.py` — `build_transforms()`
    - Implement `build_transforms(augment: bool = False) -> transforms.Compose`
    - When `augment=True`: Resize(128,128) → RandomHorizontalFlip(p=0.5) → ToTensor() → Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    - When `augment=False`: Resize(128,128) → ToTensor() → Normalize(...)
    - _Requirements: 1.1, 1.2, 1.5_

  - [ ]* 2.2 Write property test for preprocessor output range
    - **Property 1: Preprocessor output values are in [-1, 1]**
    - **Validates: Requirements 1.2**
    - Use Hypothesis to generate random RGB images of varying sizes and assert all pixel values in resulting tensor are in [-1.0, 1.0]
    - _Test file: `tests/test_transforms.py`_

  - [x] 2.3 Implement `data/dataset.py` — `age_to_group()` and `UTKFaceDataset`
    - Implement `age_to_group(age: int) -> int` using `AGE_GROUPS = [(0,10),(11,20),(21,30),(31,40),(41,50),(51,60),(61,116)]`; raise `ValueError` for age outside [0, 116]
    - Implement `UTKFaceDataset.__init__` with filename regex `^(\d+)_(\d+)_(\d+)_\d+\.jpg$`; skip non-matching files with `logging.warning`; skip files with age outside [0, 116] with `logging.warning`
    - Implement `__len__` and `__getitem__` returning `(image_tensor, age_group_index)`
    - Raise `FileNotFoundError` if `root_dir` is missing or empty before any split
    - _Requirements: 1.3, 1.4, 1.7, 1.8, 1.9_

  - [ ]* 2.4 Write property tests for dataset
    - **Property 2: Age group mapping is correct and complete**
    - **Validates: Requirements 1.3, 1.7**
    - **Property 3: Invalid filenames and out-of-range ages are skipped**
    - **Validates: Requirements 1.4, 1.8**
    - **Property 4: Dataset split ratio is preserved**
    - **Validates: Requirements 1.6**
    - Use Hypothesis to generate ages in [0,116] and verify correct bucket; generate mixed valid/invalid filename lists and verify only valid files are included; generate dataset sizes N≥2 and verify split sizes
    - _Test file: `tests/test_dataset.py`_

  - [ ]* 2.5 Write unit tests for dataset
    - Test that missing/empty directory raises `FileNotFoundError`
    - Test that augment=True applies horizontal flip transform
    - Test 90/10 train/val split with seed=42 produces no overlap
    - _Requirements: 1.6, 1.9_

- [x] 3. Model: Generator — UNetGenerator
  - [x] 3.1 Implement `models/generator.py` — `EncoderBlock`, `DecoderBlock`, `UNetGenerator`
    - Implement `EncoderBlock`: `Conv2d(stride=2) → BatchNorm2d → LeakyReLU(0.2)`
    - Implement `DecoderBlock`: `ConvTranspose2d(stride=2) → BatchNorm2d → ReLU` (with optional Dropout)
    - Implement `UNetGenerator.__init__` with encoder stages (3→64→128→256→512), bottleneck (512→512), age embedding `nn.Embedding(7, 64)`, and decoder stages with skip connections per the channel progression table in the design
    - Implement `UNetGenerator.forward`: validate age_label in [0,6] (raise `ValueError` if not), embed age, broadcast to 4×4 spatial, concatenate at bottleneck, decode with skip connections, apply Tanh on output
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.8_

  - [ ]* 3.2 Write property tests for Generator
    - **Property 5: Generator output shape and range invariant**
    - **Validates: Requirements 2.1, 2.6, 2.7**
    - **Property 6: Generator rejects invalid age labels**
    - **Validates: Requirements 2.8**
    - Use Hypothesis to generate batch sizes [1,4] and age labels [0,6]; assert output shape (B,3,128,128) and values in [-1,1]; generate labels outside [0,6] and assert `ValueError`
    - _Test file: `tests/test_generator.py`_

  - [ ]* 3.3 Write unit tests for Generator architecture
    - Verify encoder has exactly 4 downsampling stages via `named_modules()`
    - Verify decoder has exactly 4 upsampling stages
    - Verify skip connections exist (channel counts match design table)
    - Verify final layer uses Tanh activation
    - Verify BatchNorm is present in encoder/decoder blocks
    - _Requirements: 2.3, 2.4, 2.5_

- [x] 4. Model: Discriminator — DualHeadDiscriminator
  - [x] 4.1 Implement `models/discriminator.py` — `SpectralConvBlock`, `DualHeadDiscriminator`
    - Implement `SpectralConvBlock`: `spectral_norm(Conv2d(stride=2)) → LeakyReLU(0.2)` — no BatchNorm
    - Implement `DualHeadDiscriminator.__init__` with 4 `SpectralConvBlock` layers (3→64→128→256→512), real/fake head (`AdaptiveAvgPool2d(1) → Flatten → Linear(512,1)`), age head (`AdaptiveAvgPool2d(1) → Flatten → Linear(512,7)`)
    - Implement `DualHeadDiscriminator.forward`: validate input values in [-1,1] (raise `ValueError` if not), return `(rf_logits (B,1), age_logits (B,7))`
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.7_

  - [ ]* 4.2 Write property tests for Discriminator
    - **Property 7: Discriminator output shapes are correct for all valid inputs**
    - **Validates: Requirements 3.1, 3.2, 3.6**
    - **Property 8: Discriminator rejects out-of-range input values**
    - **Validates: Requirements 3.7**
    - Use Hypothesis to generate batch sizes [1,4] and valid image tensors; assert output shapes (B,1) and (B,7); generate tensors with at least one value outside [-1,1] and assert `ValueError`
    - _Test file: `tests/test_discriminator.py`_

  - [ ]* 4.3 Write unit tests for Discriminator architecture
    - Verify spectral normalization is applied to all Conv2d layers in backbone via `named_modules()`
    - Verify no BatchNorm layers exist in the shared backbone
    - Verify LeakyReLU negative slope is 0.2
    - Verify exactly 4 convolutional layers in backbone
    - _Requirements: 3.3, 3.4, 3.5_

- [x] 5. Model: VGGPerceptualLoss
  - [x] 5.1 Implement `models/vgg_perceptual.py` — `VGGPerceptualLoss`
    - Load `torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)` and extract `features[:16]` (up to relu3_3)
    - Freeze all parameters with `requires_grad=False`
    - Register ImageNet normalization constants as buffers (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    - Implement `forward(generated, target)`: denormalize from [-1,1] to [0,1], apply ImageNet norm, extract features, return MSE between feature maps
    - _Requirements: 4.3, 4.6_

- [ ] 6. Loss functions
  - [x] 6.1 Implement `training/losses.py` — all loss functions
    - Implement `lsgan_generator_loss(fake_rf_logits)`: `F.mse_loss(fake_rf_logits, torch.ones_like(fake_rf_logits))`
    - Implement `lsgan_discriminator_loss(real_rf_logits, fake_rf_logits)`: `0.5 * (F.mse_loss(real_rf_logits, torch.ones_like(real_rf_logits)) + F.mse_loss(fake_rf_logits, torch.zeros_like(fake_rf_logits)))`
    - Implement `age_classification_loss(age_logits, age_labels)`: `F.cross_entropy(age_logits, age_labels)`
    - Implement `identity_loss(generated, original, vgg_loss, lambda_l1, lambda_perc)`: `lambda_l1 * F.l1_loss(generated, original) + lambda_perc * vgg_loss(generated, original)`
    - _Requirements: 4.1, 4.2, 4.3_

  - [ ]* 6.2 Write property tests for loss functions
    - **Property 9: LSGAN loss formula correctness**
    - **Validates: Requirements 4.1**
    - **Property 10: Age classification loss formula correctness**
    - **Validates: Requirements 4.2**
    - **Property 11: Identity loss formula correctness**
    - **Validates: Requirements 4.3**
    - **Property 12: Total loss composition correctness**
    - **Validates: Requirements 4.4, 4.5**
    - Use Hypothesis to generate random logit tensors and label tensors; verify each loss equals the hand-computed formula; verify total G and D loss compositions match design formulas
    - _Test file: `tests/test_losses.py`_

  - [ ]* 6.3 Write unit tests for loss functions
    - Test `lsgan_discriminator_loss` with all-ones real logits and all-zeros fake logits → expected value 0.0
    - Test `age_classification_loss` with perfect predictions → expected value near 0.0
    - Test `identity_loss` with identical generated and original → L1 term is 0.0
    - _Requirements: 4.1, 4.2, 4.3_

- [~] 7. Checkpoint: Ensure all tests pass so far
  - Run `pytest tests/test_config.py tests/test_transforms.py tests/test_dataset.py tests/test_generator.py tests/test_discriminator.py tests/test_losses.py -v` and fix any failures before proceeding.
  - Ask the user if any questions arise.

- [ ] 8. Training utilities — checkpoint save/load and sample grid
  - [x] 8.1 Implement checkpoint and sample grid utilities in `training/utils.py`
    - Implement `save_checkpoint(path, epoch, generator, discriminator, optimizer_g, optimizer_d, config)` saving the full checkpoint dict defined in the design
    - Implement `load_checkpoint(path, generator, discriminator, optimizer_g, optimizer_d, device)` restoring all states; raise `FileNotFoundError` if path missing; raise `RuntimeError` if load fails
    - Implement `save_sample_grid(path, input_imgs, generated_imgs, age_labels, n=8)` saving a grid of at least 8 image triplets as PNG using torchvision `make_grid`
    - Implement `set_seeds(seed: int)` setting PyTorch, NumPy, and Python random seeds
    - _Requirements: 5.4, 5.5, 5.6, 5.7, 8.3_

  - [ ]* 8.2 Write property tests for checkpoint round-trip
    - **Property 13: Checkpoint round-trip preserves all states**
    - **Validates: Requirements 5.5**
    - **Property 18: Seed setting produces reproducible results**
    - **Validates: Requirements 8.3**
    - Use Hypothesis to generate random model states; save and reload checkpoint; assert all weights and optimizer states are bit-for-bit identical; verify identical random operations after same seed produce identical results
    - _Test file: `tests/test_trainer.py`_

  - [ ]* 8.3 Write unit tests for training utilities
    - Test `load_checkpoint` raises `FileNotFoundError` for missing path
    - Test `load_checkpoint` raises `RuntimeError` for corrupt file
    - Test `save_sample_grid` produces a valid PNG file with correct dimensions
    - _Requirements: 5.6_

- [x] 9. Training pipeline — Trainer class
  - [x] 9.1 Implement `training/trainer.py` — `Trainer` class
    - Implement `__init__`: instantiate `UNetGenerator`, `DualHeadDiscriminator`, `VGGPerceptualLoss`; create Adam optimizers (lr=config['training']['lr'], betas=(0.5,0.999)); build `UTKFaceDataset` with `build_transforms(augment=True)` for train and `build_transforms(augment=False)` for val; split with seed=42 and val_split from config; create `DataLoader` instances
    - Implement `_train_epoch(epoch)`: iterate DataLoader; per batch: (1) D update — compute `L_D` on real + fake.detach(), call `optimizer_D.step()`; (2) G update — compute `L_G = λ_adv*L_adv + λ_id*(λ_l1*L_l1 + λ_perc*L_perc) + λ_age*L_age`, call `optimizer_G.step()`; return mean loss dict
    - Implement `_validate_epoch(epoch)`: run G and D in `eval()` mode on val DataLoader; return loss dict
    - Implement `_log_epoch(epoch, train_losses, val_losses)`: print to console and append to `training_log.txt` in output dir
    - Implement `_save_checkpoint` and `_save_sample_grid` wrappers calling utils functions
    - Implement `train()`: outer epoch loop calling `_train_epoch`, `_validate_epoch`, `_log_epoch`; save checkpoint every `checkpoint_every` epochs; save sample grid every `sample_every` epochs; handle `KeyboardInterrupt` by saving emergency checkpoint to `outputs/emergency_checkpoint.pt` then re-raising
    - Resume from checkpoint if `config['training']['resume_checkpoint']` is not null
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8, 5.9_

  - [ ]* 9.2 Write unit tests for Trainer
    - Test that Trainer raises `FileNotFoundError` when resume checkpoint path does not exist
    - Test that `KeyboardInterrupt` during training saves emergency checkpoint
    - Test that checkpoint is saved at correct epoch intervals (every 10 epochs)
    - Test that sample grid is saved at correct epoch intervals (every 5 epochs)
    - Test that `training_log.txt` is created and appended to after each epoch
    - _Requirements: 5.3, 5.4, 5.6, 5.7, 5.9_

- [~] 10. Checkpoint: Ensure all tests pass
  - Run `pytest tests/ -v` and fix any failures before proceeding.
  - Ask the user if any questions arise.

- [ ] 11. Inference predictor — AgeTransformPredictor
  - [x] 11.1 Implement `inference/predictor.py` — `AgeTransformPredictor`
    - Define `AGE_GROUP_MAP: dict[str, int]` with all 7 mappings as specified in the design
    - Implement `__init__(checkpoint_path, device)`: load Generator weights from checkpoint; set Generator to `eval()` mode; set `self.ready = True` on success, `False` on failure (log error on failure)
    - Implement `predict(image_bytes, age_group_str)`:
      1. Decode `image_bytes` → PIL Image → apply `build_transforms(augment=False)` → tensor `(1,3,128,128)`
      2. Map `age_group_str` via `AGE_GROUP_MAP`; raise `ValueError` for unknown string
      3. Run `Generator.forward(tensor, age_index)` under `torch.no_grad()`
      4. Denormalize output tensor from [-1,1] to [0,1] → clamp → multiply by 255 → PIL Image → encode as JPEG bytes
      5. Return JPEG bytes
    - _Requirements: 6.2, 6.3, 6.6, 6.9_

  - [ ]* 11.2 Write property tests for inference predictor
    - **Property 14: Inference preprocessing is consistent with training preprocessing**
    - **Validates: Requirements 6.2**
    - Use Hypothesis to generate random PIL images; preprocess via `build_transforms()` and via `AgeTransformPredictor` internal pipeline; assert tensors are identical within floating-point tolerance
    - _Test file: `tests/test_predictor.py`_

  - [ ]* 11.3 Write unit tests for inference predictor
    - Test that `predictor.ready` is `False` when checkpoint path is missing
    - Test that `predict` raises `ValueError` for unknown age group string
    - Test that `predict` returns valid JPEG bytes (decodable by Pillow) for a valid input
    - _Requirements: 6.6, 6.9_

- [x] 12. FastAPI service — app, routes, and schemas
  - [x] 12.1 Implement `api/schemas.py` — constants and Pydantic models
    - Define `VALID_AGE_GROUPS`, `MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024`, `ALLOWED_MIME_TYPES`
    - _Requirements: 6.1, 6.4, 6.5_

  - [x] 12.2 Implement `api/routes.py` — `/api/age-transform` and `/health`
    - Implement `age_transform` POST endpoint:
      - Validate `image.content_type` in `ALLOWED_MIME_TYPES` → HTTP 400 with `{"detail": "<reason>"}` on failure
      - Read file bytes; validate size ≤ `MAX_FILE_SIZE_BYTES` → HTTP 400 on failure
      - Validate `age_group` in `VALID_AGE_GROUPS` → HTTP 422 with `{"detail": "Invalid age_group. Valid values: ..."}` on failure
      - Return HTTP 503 `{"detail": "Model not available"}` if `predictor.ready` is False
      - Call `predictor.predict(image_bytes, age_group)` → return `Response(content=jpeg_bytes, media_type="image/jpeg")`
    - Implement `health` GET endpoint: return `{"status": "ok"}` (200) if predictor ready, `{"status": "unavailable"}` (503) otherwise
    - _Requirements: 6.1, 6.3, 6.4, 6.5, 6.7, 6.9_

  - [x] 12.3 Implement `api/main.py` — FastAPI app with lifespan handler
    - Implement `lifespan` async context manager: load `AgeTransformPredictor` from checkpoint path (from env var or config); store as `app.state.predictor`; log error and set ready=False if checkpoint missing
    - Create `FastAPI(title="GAN Face Aging API", lifespan=lifespan)` and include router
    - _Requirements: 6.6, 6.9_

  - [ ]* 12.4 Write property tests for API endpoints
    - **Property 15: API rejects invalid file uploads**
    - **Validates: Requirements 6.4**
    - **Property 16: API rejects invalid age group strings**
    - **Validates: Requirements 6.5**
    - Use Hypothesis to generate invalid MIME type strings and oversized file sizes; assert HTTP 400; generate arbitrary strings not in `VALID_AGE_GROUPS`; assert HTTP 422 with detail listing valid values
    - _Test file: `tests/test_api.py`_

  - [ ]* 12.5 Write unit tests for API endpoints
    - Test `/health` returns 200 `{"status": "ok"}` when predictor is ready
    - Test `/health` returns 503 `{"status": "unavailable"}` when predictor is not ready
    - Test `/api/age-transform` returns 503 when predictor not ready
    - Test `/api/age-transform` returns 400 for unsupported MIME type with `detail` field
    - Test `/api/age-transform` returns 400 for file exceeding 10 MB with `detail` field
    - Test `/api/age-transform` returns 422 for invalid age group with `detail` listing valid values
    - Use FastAPI `TestClient` with a mock predictor
    - _Requirements: 6.1, 6.4, 6.5, 6.7, 6.9_

- [x] 13. Web UI — index.html, style.css, app.js
  - [x] 13.1 Implement `ui/index.html` — form structure and image placeholders
    - Add `<input type="file" accept="image/jpeg,image/png,image/webp">` file upload control
    - Add `<select>` with all 7 age group options (0–10, 11–20, 21–30, 31–40, 41–50, 51–60, 61+)
    - Add submit button, loading spinner element (hidden by default), error message element
    - Add two `<img>` placeholders with labels "Original" and "Generated" for side-by-side display
    - _Requirements: 7.1, 7.2, 7.3, 7.7, 7.8_

  - [x] 13.2 Implement `ui/style.css` — responsive layout
    - Implement responsive two-column layout for side-by-side image comparison
    - Style the form, loading spinner, error message, and image containers
    - Ensure layout works on Chrome 120+, Firefox 120+, Safari 17+ without plugins
    - _Requirements: 7.7, 7.8_

  - [x] 13.3 Implement `ui/app.js` — client-side logic
    - Handle file selection: use `FileReader` to display preview of uploaded image; validate file size ≤ 10 MB client-side and show visible error message before submission if exceeded
    - Handle form submit: build `FormData` with image file and selected age group; create `AbortController` with 35-second timeout; send `fetch()` POST to `/api/age-transform`; disable submit button while in-flight
    - On success: display original and generated images side by side with labels; re-enable submit button
    - On error: parse JSON error body and display `detail` field as human-readable message; re-enable submit button
    - On timeout (35s): display timeout error message; re-enable submit button; cancel pending request via `AbortController.abort()`
    - _Requirements: 7.1, 7.2, 7.4, 7.5, 7.6, 7.8, 7.9_

- [ ] 14. CLI entry points — train.py and serve.py
  - [x] 14.1 Implement `train.py` — training CLI entry point
    - Use `argparse` to accept `--config` (path to YAML, required) and `--resume` (optional checkpoint path override)
    - Call `load_config(args.config)` (raises on invalid path or missing keys)
    - Call `set_seeds(config['seed'])` unconditionally before any other operations
    - Instantiate `Trainer(config, device)` and call `trainer.train()`
    - _Requirements: 8.2, 8.3, 8.4_

  - [x] 14.2 Implement `serve.py` — inference service CLI entry point
    - Use `argparse` to accept `--checkpoint` (path to Generator checkpoint) and `--host`/`--port` with defaults
    - Set checkpoint path as environment variable or pass to app config before starting Uvicorn
    - Start Uvicorn programmatically: `uvicorn.run("gan_face_aging.api.main:app", host=host, port=port)`
    - _Requirements: 6.6_

- [~] 15. Checkpoint: Ensure all tests pass
  - Run `pytest tests/ -v` and fix any failures before proceeding.
  - Ask the user if any questions arise.

- [ ] 16. Integration smoke test — 2-epoch training run
  - [~] 16.1 Write `tests/test_integration.py` — end-to-end smoke test
    - Create a minimal UTKFace-format dataset fixture with at least 20 synthetic images (valid filenames, random pixel data) covering all 7 age groups
    - Write a minimal config dict with epochs=2, batch_size=4, and a temp output directory
    - Instantiate `Trainer` with the minimal config and run `trainer.train()` for 2 epochs
    - Assert that `training_log.txt` exists and contains 2 epoch entries
    - Assert that a checkpoint file exists in the output directory
    - Assert that a sample grid PNG exists (since epoch 5 is not reached, verify checkpoint_every=1 for smoke test config)
    - Assert no exceptions are raised during the full 2-epoch run
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.7, 5.8_

- [~] 17. Final checkpoint — Ensure all tests pass
  - Run `pytest tests/ -v --tb=short` and fix any remaining failures.
  - Ask the user if any questions arise.

---

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP development
- Each task references specific requirements for traceability
- Checkpoints at tasks 7, 10, 15, and 17 ensure incremental validation
- Property tests use Hypothesis with `@settings(max_examples=100)` minimum; increase to 200 for critical properties (5, 7, 13)
- Unit tests use FastAPI `TestClient` with mock predictors to avoid requiring a real checkpoint during CI
- The design uses Python/PyTorch throughout — no language selection needed
- All property tests must include the comment tag: `# Feature: gan-face-aging, Property N: <title>`
- The integration smoke test (task 16) uses synthetic data and does not require the real UTKFace dataset

---

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "1.3"] },
    { "id": 1, "tasks": ["1.4", "2.1", "2.3"] },
    { "id": 2, "tasks": ["1.5", "1.6", "2.2", "2.4", "2.5", "3.1", "4.1", "5.1"] },
    { "id": 3, "tasks": ["3.2", "3.3", "4.2", "4.3", "6.1"] },
    { "id": 4, "tasks": ["6.2", "6.3", "8.1"] },
    { "id": 5, "tasks": ["8.2", "8.3", "9.1", "11.1", "12.1"] },
    { "id": 6, "tasks": ["9.2", "11.2", "11.3", "12.2", "12.3", "13.1", "13.2"] },
    { "id": 7, "tasks": ["12.4", "12.5", "13.3", "14.1", "14.2"] },
    { "id": 8, "tasks": ["16.1"] }
  ]
}
```
