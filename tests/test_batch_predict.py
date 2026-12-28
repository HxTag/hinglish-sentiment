from io import StringIO

import pandas as pd
import pytest

from src.batch_predict import MAX_INPUT_CHARS, predict_batch
from src.predict import Prediction


def test_batch_retains_blank_rows_and_exports_status(monkeypatch):
    def fake_predict(text, predictor, config_path):
        return Prediction("positive", 0.8, {"positive": 0.8}, text.lower())

    monkeypatch.setattr("src.batch_predict.predict_text", fake_predict)
    source = pd.DataFrame({"id": [1, 2, 3, 4], "text": ["Good", None, "   ", "a" * (MAX_INPUT_CHARS + 1)]})
    result = predict_batch(source, {}, "config.yaml")
    exported = pd.read_csv(StringIO(result.to_csv(index=False)))
    assert exported["id"].tolist() == [1, 2, 3, 4]
    assert exported["predicted_label"].iloc[0] == "positive"
    assert exported["prediction_status"].tolist() == ["OK", "Skipped: empty text", "Skipped: empty text", "Truncated to 2,000 characters"]
    assert pd.isna(exported["predicted_label"].iloc[1])


def test_batch_requires_text_column():
    with pytest.raises(ValueError, match="column named text"):
        predict_batch(pd.DataFrame({"comment": ["hello"]}), {}, "config.yaml")
