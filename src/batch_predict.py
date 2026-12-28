"""Validate and classify uploaded CSV rows while retaining invalid rows."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.predict import predict_text

MAX_INPUT_CHARS = 2_000
MAX_BATCH_ROWS = 10_000


def predict_batch(frame: pd.DataFrame, predictor: dict[str, Any], config_path: str | Path) -> pd.DataFrame:
    """Return input rows in order with predictions or a reason for skipping."""
    if "text" not in frame.columns:
        raise ValueError("The uploaded CSV needs a column named text.")
    if len(frame) > MAX_BATCH_ROWS:
        raise ValueError(f"Batch uploads are limited to {MAX_BATCH_ROWS:,} rows.")
    output = frame.copy()
    results = []
    for value in frame["text"]:
        if pd.isna(value) or not str(value).strip():
            results.append((None, None, None, "Skipped: empty text"))
            continue
        text = str(value)
        try:
            result = predict_text(text[:MAX_INPUT_CHARS], predictor, config_path)
            status = "Truncated to 2,000 characters" if len(text) > MAX_INPUT_CHARS else "OK"
            results.append((result.label, result.confidence, result.cleaned_text, status))
        except ValueError as error:
            results.append((None, None, None, f"Skipped: {error}"))
    for index, column in enumerate(("predicted_label", "model_score", "cleaned_text", "prediction_status")):
        output[column] = [row[index] for row in results]
    return output
