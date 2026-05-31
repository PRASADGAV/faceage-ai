# Requirements Document

## Introduction

This feature is a Conditional Generative Adversarial Network (cGAN) system for face aging and de-aging. Given an input face image and a target age group, the system generates a photorealistic version of that face at the specified age. The system is intended as an academic deep learning submission and includes a full training pipeline, model architecture, and a web-based user interface for inference.

The model is trained from scratch on the UTKFace dataset (~20,000 labeled face images). The Generator uses a U-Net-style encoder-decoder conditioned on the target age group. The Discriminator performs dual classification: real/fake detection and age group prediction. The web UI allows users to upload a photo, select a target age group, and view the generated result.

---

## Glossary

- **System**: The complete GAN-based face aging application, including training pipeline, model, and web service.
- **Generator**: The U-Net-style encoder-decoder neural network that produces aged/de-aged face images conditioned on a target age group label.
- **Discriminator**: The dual-purpose neural network that classifies images as real or fake and predicts the age group of a given face image.
- **cGAN**: Conditional Generative Adversarial Network — a GAN variant where both Generator and Discriminator receive conditioning information (age group label).
- **Age_Group**: A discrete label representing a range of ages. Groups are: 0–10, 11–20, 21–30, 31–40, 41–50, 51–60, 61+.
- **UTKFace**: A publicly available face dataset of approximately 20,000 images labeled with age, gender, and ethnicity.
- **Perceptual_Loss**: A loss function computed using feature maps from a pre-trained VGG network to measure identity preservation between input and generated images.
- **Adversarial_Loss**: The standard GAN loss measuring how well the Generator fools the Discriminator.
- **Age_Classification_Loss**: A cross-entropy loss measuring how accurately the Discriminator predicts the age group of generated images.
- **Identity_Loss**: The combination of pixel-level L1 loss and Perceptual_Loss used to preserve facial identity across age transformations.
- **Checkpoint**: A saved snapshot of model weights and optimizer state at a given training epoch.
- **Inference_Service**: The backend web service (FastAPI) that loads a trained Generator and processes user requests.
- **Web_UI**: The browser-based frontend that allows users to upload face images, select a target Age_Group, and view generated results.
- **Training_Pipeline**: The end-to-end script that loads UTKFace data, trains the cGAN, logs metrics, and saves Checkpoints.
- **Preprocessor**: The component responsible for resizing, normalizing, and augmenting images before they are fed to the model.

---

## Requirements

### Requirement 1: Dataset Loading and Preprocessing

**User Story:** As a researcher, I want the system to load and preprocess the UTKFace dataset, so that training data is consistently formatted and ready for model consumption.

#### Acceptance Criteria

1. THE Preprocessor SHALL resize all input images to 128×128 pixels before feeding them to the Generator or Discriminator.
2. THE Preprocessor SHALL normalize pixel values to the range [-1, 1] using mean 0.5 and standard deviation 0.5 per channel.
3. WHEN loading a UTKFace image, THE Preprocessor SHALL parse the age label from the filename and map it to one of the seven Age_Group categories (0–10, 11–20, 21–30, 31–40, 41–50, 51–60, 61+).
4. IF a UTKFace filename does not conform to the expected naming convention `[age]_[gender]_[race]_[date&time].jpg` where age, gender, and race are non-negative integers, THEN THE Preprocessor SHALL skip that file and log a warning message identifying the filename.
5. WHILE the Training_Pipeline is in training mode, THE Preprocessor SHALL apply random horizontal flipping with probability 0.5 as a data augmentation step.
6. THE Training_Pipeline SHALL split the UTKFace dataset into a training set (90%) and a validation set (10%) using a fixed random seed of 42.
7. THE Preprocessor SHALL produce a valid Age_Group index in the range [0, 6] for every image whose parsed age is in the range [0, 116].
8. IF a UTKFace filename contains an age value outside the range [0, 116], THEN THE Preprocessor SHALL skip that file and log a warning message identifying the filename and the out-of-range age value.
9. IF the dataset directory is missing or empty when the Training_Pipeline starts, THEN THE Training_Pipeline SHALL halt immediately and raise a descriptive error before performing any dataset split.

---

### Requirement 2: Generator Architecture

**User Story:** As a researcher, I want a U-Net-style Generator conditioned on the target age group, so that the model can produce age-transformed face images while preserving structural detail.

#### Acceptance Criteria

1. THE Generator SHALL accept a face image tensor of shape (batch, 3, 128, 128) with pixel values in [-1, 1] and a target Age_Group label as an integer in [0, 6] as inputs.
2. THE Generator SHALL embed the target Age_Group label into a learned embedding vector of dimension 64 and concatenate it along the channel dimension with the bottleneck feature map before decoding.
3. THE Generator SHALL use an encoder with at least four downsampling stages, each consisting of a convolutional layer, batch normalization, and LeakyReLU activation.
4. THE Generator SHALL use a decoder with at least four upsampling stages, each consisting of a transposed convolutional layer, batch normalization, and ReLU activation.
5. THE Generator SHALL include skip connections between each encoder stage and its corresponding decoder stage using channel-dimension concatenation, following the U-Net architecture.
6. THE Generator SHALL produce an output image tensor of shape (batch, 3, 128, 128) with pixel values in the range [-1, 1] via a Tanh activation on the final layer.
7. THE Generator output tensor SHALL have the same spatial dimensions (128×128) as the input tensor for all input image tensors with pixel values in [-1, 1] and Age_Group labels in [0, 6].
8. IF the Age_Group label provided to the Generator is outside the range [0, 6], THEN THE Generator SHALL raise a ValueError before performing any forward pass computation.

---

### Requirement 3: Discriminator Architecture

**User Story:** As a researcher, I want a dual-purpose Discriminator that classifies images as real or fake and predicts age groups, so that the Generator is trained to produce both realistic and age-accurate outputs.

#### Acceptance Criteria

1. THE Discriminator SHALL accept a face image tensor of shape (batch, 3, 128, 128) with pixel values in [-1, 1] as input.
2. THE Discriminator SHALL produce two outputs from a shared convolutional backbone: a real/fake score tensor of shape (batch, 1) containing raw logits, and an Age_Group logit tensor of shape (batch, 7) containing raw unnormalized scores.
3. THE Discriminator SHALL use at least four convolutional layers with spectral normalization applied to each convolutional layer's weight matrix in the shared backbone.
4. THE Discriminator SHALL apply LeakyReLU activations with a negative slope of 0.2 throughout the shared backbone.
5. THE Discriminator SHALL NOT use batch normalization in the shared backbone, following PatchGAN and spectral normalization best practices.
6. THE Discriminator SHALL produce a real/fake score tensor of shape (batch, 1) and an Age_Group logit tensor of shape (batch, 7) without raising a runtime error for all input image tensors of shape (batch, 3, 128, 128).
7. IF the input image tensor contains values outside the range [-1, 1], THEN THE Discriminator SHALL raise a ValueError before performing any forward pass computation.

---

### Requirement 4: Loss Functions and Training Objective

**User Story:** As a researcher, I want the training objective to combine adversarial, identity preservation, and age classification losses, so that the Generator learns to produce realistic, identity-preserving, and age-accurate face transformations.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL compute Adversarial_Loss using the least-squares GAN (LSGAN) objective for both the Generator and Discriminator.
2. THE Training_Pipeline SHALL compute Age_Classification_Loss using cross-entropy between the Discriminator's predicted Age_Group logit tensor and the ground-truth Age_Group label for real images (Discriminator loss) and generated images with gradients flowing through the Discriminator's classifier head (Generator loss).
3. THE Training_Pipeline SHALL compute Identity_Loss as `λ_l1 * L1_Loss + λ_perc * Perceptual_Loss`, where L1_Loss is the mean absolute pixel difference between the generated image and the original input image, Perceptual_Loss is derived from VGG-16 feature maps at the relu3_3 layer comparing the generated image to the original input image, and default values are λ_l1 = 1.0 and λ_perc = 1.0.
4. THE Training_Pipeline SHALL compute the total Generator loss as: `L_G = λ_adv * Adversarial_Loss + λ_id * Identity_Loss + λ_age * Age_Classification_Loss`, where λ_adv, λ_id, and λ_age are configurable hyperparameters.
5. THE Training_Pipeline SHALL compute the total Discriminator loss as: `L_D = Adversarial_Loss + λ_age * Age_Classification_Loss` using real images only for the Age_Classification_Loss term.
6. WHERE the VGG-16 network is used for Perceptual_Loss, THE Training_Pipeline SHALL load VGG-16 with pre-trained ImageNet weights and freeze all its parameters during training.
7. THE Training_Pipeline SHALL use default hyperparameter values of λ_adv = 1.0, λ_id = 10.0, and λ_age = 5.0, where each λ value must be a positive finite real number greater than 0, configurable via a settings file.

---

### Requirement 5: Training Pipeline

**User Story:** As a researcher, I want a complete training pipeline with logging and checkpointing, so that I can monitor training progress and resume or evaluate the model at any point.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL train the Generator and Discriminator using the Adam optimizer with a learning rate of 0.0002 and beta values (0.5, 0.999).
2. THE Training_Pipeline SHALL alternate between one Discriminator update step and one Generator update step per training iteration.
3. WHEN an epoch completes during training, THE Training_Pipeline SHALL log Generator loss, Discriminator loss, Identity_Loss, and Age_Classification_Loss to the console and append them to a file named `training_log.txt` in the output directory.
4. WHEN every 10th epoch completes, THE Training_Pipeline SHALL save a Checkpoint containing Generator weights, Discriminator weights, optimizer states, and the current epoch number.
5. WHEN a Checkpoint path is provided at startup, THE Training_Pipeline SHALL resume training from that Checkpoint, restoring all model and optimizer states.
6. IF a provided Checkpoint path does not exist or cannot be loaded, THEN THE Training_Pipeline SHALL halt immediately and raise a descriptive error identifying the invalid path before training begins.
7. WHEN every 5th epoch completes, THE Training_Pipeline SHALL save a sample grid of at least 8 image triplets (input image, generated image, target age label) to disk in a file named `samples_epoch_{N}.png` in the output directory.
8. WHEN an epoch completes, THE Training_Pipeline SHALL evaluate and log Generator loss, Discriminator loss, Identity_Loss, and Age_Classification_Loss on the validation set alongside the training losses.
9. WHEN training is interrupted by a keyboard interrupt, THE Training_Pipeline SHALL save an emergency Checkpoint containing Generator weights, Discriminator weights, optimizer states, and the current epoch number before exiting.

---

### Requirement 6: Inference Service

**User Story:** As a user, I want a backend API that accepts a face image and a target age group and returns the generated aged image, so that I can integrate the model into the web UI.

#### Acceptance Criteria

1. THE Inference_Service SHALL expose a POST endpoint at `/api/age-transform` that accepts a multipart form request containing an image file (JPEG, PNG, or WebP, maximum 10 MB) and a target Age_Group label.
2. WHEN a request is received at `/api/age-transform`, THE Inference_Service SHALL preprocess the uploaded image using the same normalization and resizing steps as the Preprocessor.
3. WHEN a request is received at `/api/age-transform`, THE Inference_Service SHALL run the uploaded image through the Generator and return the generated image as a JPEG file in the HTTP response.
4. IF the uploaded file has a MIME type other than `image/jpeg`, `image/png`, or `image/webp`, or exceeds 10 MB, THEN THE Inference_Service SHALL return an HTTP 400 response with a JSON body containing a `detail` field describing the specific rejection reason.
5. IF the target Age_Group label is not one of the seven valid string values ("0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "61+"), THEN THE Inference_Service SHALL return an HTTP 422 response with a JSON body containing a `detail` field listing the valid Age_Group values.
6. THE Inference_Service SHALL load the Generator weights from a Checkpoint file at startup and keep the Generator in memory for the lifetime of the service.
7. THE Inference_Service SHALL expose a GET endpoint at `/health` that returns HTTP 200 with `{"status": "ok"}` when the Generator is loaded and HTTP 503 with `{"status": "unavailable"}` when the Generator is not loaded.
8. WHEN the Inference_Service receives a request, THE Inference_Service SHALL complete end-to-end processing (preprocessing + inference + response encoding) within 10 seconds on a CUDA-capable GPU or within 30 seconds on CPU.
9. IF the Generator Checkpoint file is missing or unloadable at startup, THEN THE Inference_Service SHALL log a descriptive error identifying the Checkpoint path and start in a degraded state where `/health` returns HTTP 503 and `/api/age-transform` returns HTTP 503 with `{"detail": "Model not available"}`.

---

### Requirement 7: Web UI

**User Story:** As a user, I want a browser-based interface where I can upload a face photo, select a target age group, and see the aged result, so that I can demonstrate the model's capabilities without using the command line.

#### Acceptance Criteria

1. THE Web_UI SHALL display a file upload control that accepts files with MIME types `image/jpeg`, `image/png`, and `image/webp` and rejects files exceeding 10 MB with a visible error message before submission.
2. WHEN a user selects an image file, THE Web_UI SHALL display a preview of the uploaded image before submission.
3. THE Web_UI SHALL display a selection control listing all seven Age_Group options (0–10, 11–20, 21–30, 31–40, 41–50, 51–60, 61+).
4. WHEN a user submits the form with a valid image and a selected Age_Group, THE Web_UI SHALL send a POST request to the Inference_Service at `/api/age-transform` and display the returned generated image.
5. WHILE a request to the Inference_Service is in progress, THE Web_UI SHALL display a loading indicator and disable the submit button to prevent duplicate submissions.
6. IF the Inference_Service returns an error response, THEN THE Web_UI SHALL display the `detail` field from the JSON error body as a human-readable error message without crashing.
7. THE Web_UI SHALL be accessible via Chrome 120+, Firefox 120+, and Safari 17+ without requiring any browser plugins or extensions.
8. WHEN the Inference_Service returns a successful response, THE Web_UI SHALL display both the original uploaded image and the generated image side by side with labels identifying each image.
9. IF the Inference_Service does not respond within 35 seconds, THEN THE Web_UI SHALL display a timeout error message, re-enable the submit button, and cancel the pending request.

---

### Requirement 8: Configuration and Reproducibility

**User Story:** As a researcher, I want all hyperparameters and paths to be configurable from a single settings file, so that experiments are reproducible and easy to modify.

#### Acceptance Criteria

1. THE System SHALL read all training hyperparameters (learning rate, batch size, number of epochs, λ_adv, λ_id, λ_age, image size, embedding dimension) from a single YAML configuration file.
2. THE Training_Pipeline SHALL accept the path to the YAML configuration file as a command-line argument.
3. THE Training_Pipeline SHALL set the PyTorch random seed, NumPy random seed, and Python random seed to the value specified in the configuration file at startup, unconditionally and before any other operations.
4. THE System SHALL log the full contents of the configuration file to stdout at the start of each training run.
5. IF a required configuration key is missing from the configuration file, THEN THE System SHALL raise a descriptive error that names the missing key before training begins.
6. IF the configuration file path provided as a command-line argument does not exist or is not a valid YAML file, THEN THE System SHALL raise a descriptive error identifying the invalid path before training begins.
