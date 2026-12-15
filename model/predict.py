"""Inference logic: load the trained TF-IDF + LinearSVC pipeline and classify an email."""

from functools import lru_cache
from pathlib import Path

import joblib

from .preprocess import preprocess_text

MODEL_PATH = Path(__file__).parent / "SVM_classifier_pipe.joblib"

SPAM = 1  # label used during training: spam = 1, ham = 0


@lru_cache(maxsize=1)
def load_model():
    """Load the saved pipeline once and reuse it on every call."""
    return joblib.load(MODEL_PATH)


def inference(data):
    """Classify a raw email text (`data`).

    Returns a dict with:
        is_spam      -> True if the email is spam, False if ham
        label        -> "spam" or "ham"
        cleaned_text -> the text after preprocessing (what the model actually saw)

    Returns None if nothing meaningful is left after preprocessing.
    """
    cleaned = preprocess_text(data)

    if not cleaned.strip():
        return None

    prediction = load_model().predict([cleaned])[0]
    is_spam = int(prediction) == SPAM

    return {
        "is_spam": is_spam,
        "label": "spam" if is_spam else "ham",
        "cleaned_text": cleaned,
    }
