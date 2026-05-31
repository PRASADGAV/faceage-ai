"""FastAPI application entry point with lifespan handler for predictor initialisation."""

import logging
import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from gan_face_aging.api.routes import router
from gan_face_aging.inference.pretrained_predictor import PretrainedAgePredictor

logger = logging.getLogger(__name__)

_DEFAULT_CHECKPOINT_PATH = "outputs/checkpoint_epoch_100.pt"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Load the PretrainedAgePredictor at startup."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Loading pretrained predictor on device '%s'", device)

    predictor = PretrainedAgePredictor(device=device)

    if not predictor.ready:
        logger.error("Pretrained predictor failed to load.")

    app.state.predictor = predictor

    yield

    app.state.predictor = None
    logger.info("Predictor released.")


app = FastAPI(title="GAN Face Aging API", lifespan=lifespan)

# Allow all origins so the web UI can reach the API from any host
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
