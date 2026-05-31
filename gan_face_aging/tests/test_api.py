"""Tests for FastAPI endpoints: file validation, age group validation, and responses (Properties 15, 16)."""

import io
from contextlib import asynccontextmanager

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from gan_face_aging.api.routes import router
from gan_face_aging.api.schemas import (
    ALLOWED_MIME_TYPES,
    MAX_FILE_SIZE_BYTES,
    VALID_AGE_GROUPS,
)


# ---------------------------------------------------------------------------
# Mock predictor (as specified in the task)
# ---------------------------------------------------------------------------

class MockPredictor:
    def __init__(self, ready=True):
        self.ready = ready

    def predict(self, image_bytes, age_group_str):
        return b"fake_jpeg_bytes"


# ---------------------------------------------------------------------------
# App factory helpers
# ---------------------------------------------------------------------------

def _make_app(predictor_ready: bool = True) -> FastAPI:
    """Create a FastAPI test app with a MockPredictor injected into app.state."""
    mock_predictor = MockPredictor(ready=predictor_ready)

    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        app.state.predictor = mock_predictor
        yield

    test_app = FastAPI(lifespan=_lifespan)
    test_app.include_router(router)
    return test_app


# ---------------------------------------------------------------------------
# Minimal valid JPEG bytes (1×1 pixel) for use in tests
# ---------------------------------------------------------------------------

def _minimal_jpeg() -> bytes:
    """Return a minimal valid JPEG image as bytes."""
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGB", (1, 1), color=(128, 64, 32))
    img.save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Unit tests — /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_ok_when_ready(self):
        """Unit: /health returns 200 {"status": "ok"} when predictor is ready."""
        with TestClient(_make_app(predictor_ready=True)) as client:
            response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_health_unavailable_when_not_ready(self):
        """Unit: /health returns 503 {"status": "unavailable"} when predictor is not ready."""
        with TestClient(_make_app(predictor_ready=False)) as client:
            response = client.get("/health")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}


# ---------------------------------------------------------------------------
# Unit tests — /api/age-transform
# ---------------------------------------------------------------------------

class TestAgeTransformEndpoint:
    def test_returns_503_when_predictor_not_ready(self):
        """Unit: /api/age-transform returns 503 when predictor not ready."""
        with TestClient(_make_app(predictor_ready=False)) as client:
            response = client.post(
                "/api/age-transform",
                files={"image": ("face.jpg", _minimal_jpeg(), "image/jpeg")},
                data={"age_group": "21-30"},
            )
        assert response.status_code == 503
        assert response.json()["detail"] == "Model not available"

    def test_returns_400_for_unsupported_mime_type(self):
        """Unit: /api/age-transform returns 400 for unsupported MIME type (text/plain)."""
        with TestClient(_make_app(predictor_ready=True)) as client:
            response = client.post(
                "/api/age-transform",
                files={"image": ("face.txt", b"hello", "text/plain")},
                data={"age_group": "21-30"},
            )
        assert response.status_code == 400
        body = response.json()
        assert "detail" in body
        assert len(body["detail"]) > 0

    def test_returns_400_for_file_exceeding_10mb(self):
        """Unit: /api/age-transform returns 400 for file > 10 MB."""
        with TestClient(_make_app(predictor_ready=True)) as client:
            oversized = b"x" * (MAX_FILE_SIZE_BYTES + 1)
            response = client.post(
                "/api/age-transform",
                files={"image": ("big.jpg", oversized, "image/jpeg")},
                data={"age_group": "21-30"},
            )
        assert response.status_code == 400
        body = response.json()
        assert "detail" in body
        assert len(body["detail"]) > 0

    def test_returns_422_for_invalid_age_group(self):
        """Unit: /api/age-transform returns 422 for invalid age group; detail lists valid values."""
        with TestClient(_make_app(predictor_ready=True)) as client:
            response = client.post(
                "/api/age-transform",
                files={"image": ("face.jpg", _minimal_jpeg(), "image/jpeg")},
                data={"age_group": "not-a-valid-group"},
            )
        assert response.status_code == 422
        body = response.json()
        assert "detail" in body
        detail = body["detail"]
        for valid_group in VALID_AGE_GROUPS:
            assert valid_group in detail, (
                f"Expected valid age group '{valid_group}' to appear in detail: {detail!r}"
            )

    def test_returns_200_jpeg_on_success(self):
        """Unit: /api/age-transform returns 200 image/jpeg when predictor is ready and inputs are valid."""
        with TestClient(_make_app(predictor_ready=True)) as client:
            response = client.post(
                "/api/age-transform",
                files={"image": ("face.jpg", _minimal_jpeg(), "image/jpeg")},
                data={"age_group": "21-30"},
            )
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content == b"fake_jpeg_bytes"


# ---------------------------------------------------------------------------
# Property 15: API rejects invalid file uploads
# Validates: Requirements 6.4
# ---------------------------------------------------------------------------

# Strategy: MIME types that are NOT in ALLOWED_MIME_TYPES (non-empty strings only)
_invalid_mime_types = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="/-+."),
    min_size=1,
    max_size=50,
).filter(lambda s: s not in ALLOWED_MIME_TYPES)


# Feature: gan-face-aging, Property 15: API rejects invalid file uploads
@given(mime_type=_invalid_mime_types)
@settings(max_examples=20, deadline=None)
def test_property_15_invalid_mime_type_rejected(mime_type: str):
    """**Validates: Requirements 6.4**

    For any uploaded file whose MIME type is not one of {image/jpeg, image/png, image/webp},
    the /api/age-transform endpoint SHALL return HTTP 400 with a non-empty detail field.
    """
    with TestClient(_make_app(predictor_ready=True)) as client:
        response = client.post(
            "/api/age-transform",
            files={"image": ("file", b"fake_content", mime_type)},
            data={"age_group": "21-30"},
        )
    assert response.status_code == 400, (
        f"Expected 400 for MIME type {mime_type!r}, got {response.status_code}"
    )
    body = response.json()
    assert "detail" in body
    assert len(body["detail"]) > 0


# Feature: gan-face-aging, Property 15: API rejects oversized file uploads
@given(extra_bytes=st.integers(min_value=1, max_value=1024))
@settings(max_examples=20, deadline=None)
def test_property_15_oversized_file_rejected(extra_bytes: int):
    """**Validates: Requirements 6.4**

    For any uploaded file whose size exceeds 10 MB,
    the /api/age-transform endpoint SHALL return HTTP 400 with a non-empty detail field.
    """
    with TestClient(_make_app(predictor_ready=True)) as client:
        oversized = b"x" * (MAX_FILE_SIZE_BYTES + extra_bytes)
        response = client.post(
            "/api/age-transform",
            files={"image": ("big.jpg", oversized, "image/jpeg")},
            data={"age_group": "21-30"},
        )
    assert response.status_code == 400, (
        f"Expected 400 for oversized file ({len(oversized)} bytes), got {response.status_code}"
    )
    body = response.json()
    assert "detail" in body
    assert len(body["detail"]) > 0


# ---------------------------------------------------------------------------
# Property 16: API rejects invalid age group strings
# Validates: Requirements 6.5
# ---------------------------------------------------------------------------

_valid_age_groups_set = set(VALID_AGE_GROUPS)

# Filter out empty strings — FastAPI returns its own 422 "Field required" for those,
# which does not contain our custom valid-values list.
_invalid_age_group_strings = st.text(
    min_size=1,
    max_size=30,
).filter(lambda s: s not in _valid_age_groups_set)


# Feature: gan-face-aging, Property 16: API rejects invalid age group strings
@given(age_group=_invalid_age_group_strings)
@settings(max_examples=20, deadline=None)
def test_property_16_invalid_age_group_rejected(age_group: str):
    """**Validates: Requirements 6.5**

    For any non-empty string that is not one of the seven valid age group values,
    the /api/age-transform endpoint SHALL return HTTP 422 with a detail field
    that lists all valid age group values.
    """
    with TestClient(_make_app(predictor_ready=True)) as client:
        response = client.post(
            "/api/age-transform",
            files={"image": ("face.jpg", b"fake_content", "image/jpeg")},
            data={"age_group": age_group},
        )
    assert response.status_code == 422, (
        f"Expected 422 for age_group={age_group!r}, got {response.status_code}"
    )
    body = response.json()
    assert "detail" in body
    detail = body["detail"]
    for valid_group in VALID_AGE_GROUPS:
        assert valid_group in detail, (
            f"Expected valid age group '{valid_group}' to appear in detail: {detail!r}"
        )
