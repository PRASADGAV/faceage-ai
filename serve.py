#!/usr/bin/env python
"""CLI entry point for the GAN Face Aging inference service."""
import argparse
import os
import uvicorn

def main():
    parser = argparse.ArgumentParser(description="Serve GAN Face Aging inference API")
    parser.add_argument("--checkpoint", default="outputs/checkpoint_epoch_100.pt",
                        help="Path to Generator checkpoint")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    args = parser.parse_args()

    # Pass checkpoint path to the FastAPI app via environment variable
    os.environ["CHECKPOINT_PATH"] = args.checkpoint

    uvicorn.run(
        "gan_face_aging.api.main:app",
        host=args.host,
        port=args.port,
        reload=False,
    )

if __name__ == "__main__":
    main()
