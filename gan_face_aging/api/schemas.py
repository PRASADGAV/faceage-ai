"""Pydantic request/response models and validation constants for the API."""

VALID_AGE_GROUPS = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "61+"]
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
