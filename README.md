# Hinglish Sentiment Analysis

A Streamlit application that classifies Hindi-English code-mixed text as
**positive**, **negative**, or **neutral**. Analyze one comment at a time or
upload a CSV to predict multiple comments and download the results.

## Run the app on Windows

Install Python 3.12, open PowerShell in the project folder, and run:

```powershell
python -m venv .candidate-venv
.candidate-venv\Scripts\python.exe -m pip install -r requirements-app.txt
.candidate-venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('CobuildX-AI/cbx-indic-sentiment-classifier-58M', local_dir='models/cbx_indic_58m', allow_patterns=['*.json','*.safetensors','*.py','LICENSE','NOTICE'])"
.candidate-venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501.
The first setup requires internet access and disk space for PyTorch and the
model. Model files, datasets and virtual environments are not stored in this
repository.

## Make predictions

1. Select an available model in the sidebar. **Indic Sentiment** is the default
   when its files and app environment are installed.
2. Enter a comment and click **Analyze**, or click one of the examples.
3. View the predicted label and scores for all three sentiments.

The scores are model outputs, not guarantees that a prediction is correct.
Long inputs can be truncated; the app limits each comment to 2,000 characters
and models have their own token limits.

## Batch prediction

1. Prepare a CSV with a column named `text`. You can use
   [batch_prediction_examples.csv](data/sample/batch_prediction_examples.csv)
   as a starting point.
2. Upload it under **Batch prediction**.
3. Click **Download predictions CSV** to save the results.

The output retains the original columns and adds `predicted_label`,
`model_score`, `cleaned_text`, and `prediction_status`. Blank or invalid rows
are kept and marked as skipped. Files are limited to 10,000 rows.

## Models and evaluation

The default [CobuildX Indic sentiment classifier (58M)](https://huggingface.co/CobuildX-AI/cbx-indic-sentiment-classifier-58M)
is licensed under Apache-2.0 and is designed for multilingual, romanized and
code-mixed text. An optional **Mendeley Hinglish** model is shown if its local
checkpoint is present.

On the project's 407-row Mendeley test split, Indic Sentiment scored 0.443
macro-F1 and Mendeley Hinglish scored 0.803. The models use different sentiment
conventions; these scores do not establish how well either model will work on
your own data. The Indic model performed better on a small set of short everyday
examples, but both models can make mistakes.

The Mendeley model uses [Hinglish_dataset](https://data.mendeley.com/datasets/wtp7htm3ss/1)
by Adeeb Karbhari Adeeb and coauthors (2026), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data is not
included here. The training script is `scripts/train_hinglish_dataset.py`;
it also requires the original logistic regression checkpoint for comparison.
The original training workflows use `requirements.txt`, a separate environment
from `requirements-app.txt`.

## Tests

With the app environment installed, run:

```powershell
.candidate-venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
```

## Project files

```text
app/                 Streamlit interface
src/                 Prediction, batch processing and training code
data/sample/         Sample CSV files
scripts/             Training and evaluation scripts
tests/               Automated tests and fixtures
config.yaml          Project configuration
requirements-app.txt App dependencies
requirements.txt     Original training dependencies
```

Predictions can be unreliable for sarcasm, mixed sentiment, uncommon spellings,
and text unlike the models' training data. Review results before relying on them.
