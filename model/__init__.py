"""Spam detection package: text preprocessing + model inference."""

from .predict import inference
from .preprocess import preprocess_text

__all__ = ["inference", "preprocess_text"]
