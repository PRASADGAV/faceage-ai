"""API route handlers: /api/age-transform (POST) and /health (GET)."""

import logging

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from gan_face_aging.api.schemas import (
    ALLOWED_MIME_TYPES,
    MAX_FILE_SIZE_BYTES,
    VALID_AGE_GROUPS,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/api/age-transform", response_class=Response)
async def age_transform(
    request: Request,
    image: UploadFile = File(...),
    age_group: str = Form(...),
) -> Response:
    """Transform a face image to the target age group.

    Validates MIME type, file size, and age group string before calling the predictor.

    Returns:
        HTTP 200 with JPEG image bytes on success.
        HTTP 400 if MIME type is invalid or file exceeds 10 MB.
        HTTP 422 if age_group is not a valid value.
        HTTP 503 if the predictor is not ready.
    """
    # Validate MIME type
    if image.content_type not in ALLOWED_MIME_TYPES:
        return JSONResponse(
            status_code=400,
            content={
                "detail": (
                    f"Unsupported file type '{image.content_type}'. "
                    f"Allowed types: {', '.join(sorted(ALLOWED_MIME_TYPES))}"
                )
            },
        )

    # Read file bytes and validate size
    image_bytes = await image.read()
    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        return JSONResponse(
            status_code=400,
            content={
                "detail": (
                    f"File size {len(image_bytes)} bytes exceeds the maximum allowed "
                    f"size of {MAX_FILE_SIZE_BYTES} bytes (10 MB)."
                )
            },
        )

    # Validate age group
    if age_group not in VALID_AGE_GROUPS:
        return JSONResponse(
            status_code=422,
            content={
                "detail": (
                    "Invalid age_group. Valid values: "
                    + ", ".join(VALID_AGE_GROUPS)
                )
            },
        )

    # Check predictor readiness
    predictor = request.app.state.predictor
    if not predictor.ready:
        return JSONResponse(
            status_code=503,
            content={"detail": "Model not available"},
        )

    # Run inference
    jpeg_bytes = predictor.predict(image_bytes, age_group)
    return Response(content=jpeg_bytes, media_type="image/jpeg")


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    """Return service health status.

    Returns:
        HTTP 200 {"status": "ok"} if the predictor is ready.
        HTTP 503 {"status": "unavailable"} if the predictor is not ready.
    """
    predictor = request.app.state.predictor
    if predictor.ready:
        return JSONResponse(status_code=200, content={"status": "ok"})
    return JSONResponse(status_code=503, content={"status": "unavailable"})
