FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Download pretrained model weights at build time
RUN python -c "\
from huggingface_hub import hf_hub_download; \
import os; \
os.makedirs('pretrained/assets', exist_ok=True); \
hf_hub_download(repo_id='Robys01/face-aging', filename='best_unet_model.pth', local_dir='pretrained'); \
hf_hub_download(repo_id='Robys01/Face-Aging', filename='assets/mask1024.jpg', repo_type='space', local_dir='pretrained'); \
hf_hub_download(repo_id='Robys01/Face-Aging', filename='assets/mask512.jpg', repo_type='space', local_dir='pretrained'); \
print('Model downloaded successfully'); \
"

# Expose port 7860 (HuggingFace Spaces default)
EXPOSE 7860

# Start the FastAPI server
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
