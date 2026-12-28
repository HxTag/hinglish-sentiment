"""Compare the candidate and current model on the existing held-out split."""
import argparse
import importlib.util
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from src.data_loader import load_config
from src.preprocessing import clean_text
from src.predict import load_predictor

parser = argparse.ArgumentParser()
parser.add_argument('--model-dir', default='models/cbx_indic_candidate')
args = parser.parse_args()
model_path = Path(args.model_dir)
spec = importlib.util.spec_from_file_location('cbx_sentiment', model_path / 'cbx_sentiment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

config = load_config('config.yaml')
data = pd.read_csv('data/raw/Hinglish.csv')[['text', 'sentiment']].dropna()
data.columns = ['text', 'label']
data['text'] = data.text.map(lambda s: clean_text(s, config['preprocessing']))
data = data[data.text.ne('')]
conflicts = data.groupby('text').label.nunique()
data = data[~data.text.isin(conflicts[conflicts > 1].index)].drop_duplicates('text')
_, rest = train_test_split(data, test_size=.3, random_state=42, stratify=data.label)
_, test = train_test_split(rest, test_size=.5, random_state=42, stratify=rest.label)
model = module.SentimentClassifier(model_path, device='cpu')
pred = [r['label'] for r in model.classify(test.text.tolist())]
old = load_predictor('mendeley_hinglish')
old_pred = old['model'].predict(old['features'].transform(test.text))
print('candidate macro-f1:', f1_score(test.label, pred, average='macro'))
print('current macro-f1:', f1_score(test.label, old_pred, average='macro'))
print(classification_report(test.label, pred, zero_division=0))
