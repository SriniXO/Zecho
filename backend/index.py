"""Entry point for Vercel, which looks for a FastAPI ``app`` in a few fixed file names."""

from app.api.main import app

__all__ = ["app"]
