"""Download pretrained model weights at build time."""
import os
from huggingface_hub import hf_hub_download

os.makedirs("pretrained/assets", exist_ok=True)

print("Downloading model weights...")
hf_hub_download(repo_id="Robys01/face-aging", filename="best_unet_model.pth", local_dir="pretrained")
hf_hub_download(repo_id="Robys01/Face-Aging", filename="assets/mask1024.jpg", repo_type="space", local_dir="pretrained")
hf_hub_download(repo_id="Robys01/Face-Aging", filename="assets/mask512.jpg",  repo_type="space", local_dir="pretrained")
print("Model downloaded successfully.")
