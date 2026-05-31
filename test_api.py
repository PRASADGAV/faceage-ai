"""Quick test of the pretrained face aging API."""
import io
import urllib.request
from PIL import Image, ImageDraw

# Create a simple test face-like image (solid skin tone)
img = Image.new("RGB", (400, 400), color=(210, 170, 130))
draw = ImageDraw.Draw(img)
# Draw rough face features
draw.ellipse([100, 80, 300, 320], fill=(210, 170, 130), outline=(180, 140, 100), width=3)
draw.ellipse([140, 150, 180, 180], fill=(80, 60, 40))  # left eye
draw.ellipse([220, 150, 260, 180], fill=(80, 60, 40))  # right eye
draw.arc([160, 220, 240, 260], start=0, end=180, fill=(150, 80, 80), width=3)  # mouth

buf = io.BytesIO()
img.save(buf, format="JPEG")
img_bytes = buf.getvalue()

# Build multipart form
import requests
resp = requests.post(
    "http://localhost:8000/api/age-transform",
    files={"image": ("face.jpg", img_bytes, "image/jpeg")},
    data={"age_group": "61+"},
    timeout=120,
)
print("Status:", resp.status_code)
if resp.status_code == 200:
    with open("test_output.jpg", "wb") as f:
        f.write(resp.content)
    print("Saved test_output.jpg, size:", len(resp.content), "bytes")
else:
    print("Error:", resp.text)
