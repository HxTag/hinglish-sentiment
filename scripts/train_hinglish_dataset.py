"""Train and evaluate a separate model on the Mendeley Hinglish dataset."""
import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split

from src.baseline import build_features, build_models
from src.data_loader import load_config
from src.preprocessing import clean_text


def main():
    config = load_config('config.yaml')
    data = pd.read_csv('data/raw/Hinglish.csv')
    data = data[['text', 'sentiment']].dropna().copy()
    data.columns = ['text', 'label']
    data['text'] = data.text.map(lambda s: clean_text(s, config['preprocessing']))
    data = data[data.text.ne('')]
    # Remove all conflicting examples and group exact duplicates before splitting.
    conflicts = data.groupby('text').label.nunique()
    data = data[~data.text.isin(conflicts[conflicts > 1].index)].drop_duplicates('text')
    train, rest = train_test_split(data, test_size=.30, random_state=42, stratify=data.label)
    validation, test = train_test_split(rest, test_size=.50, random_state=42, stratify=rest.label)
    features = build_features(config)
    x_train = features.fit_transform(train.text)
    x_val = features.transform(validation.text)
    candidates = build_models(42)
    scores = {}
    for name, model in candidates.items():
        model.fit(x_train, train.label)
        scores[name] = float(f1_score(validation.label, model.predict(x_val), average='macro'))
    winner = max(scores, key=scores.get)
    model = candidates[winner]
    combined = pd.concat([train, validation])
    features = build_features(config)
    model.fit(features.fit_transform(combined.text), combined.label)
    predicted = model.predict(features.transform(test.text))
    with open('models/logistic_regression.pkl', 'rb') as handle:
        old = pickle.load(handle)
    old_pred = old['model'].predict(old['features'].transform(test.text))
    metrics = {'dataset_rows_after_deduplication': len(data), 'train': len(train), 'validation': len(validation), 'test': len(test), 'validation_macro_f1': scores, 'selected': winner,
               'new_test_accuracy': accuracy_score(test.label, predicted), 'new_test_macro_f1': f1_score(test.label, predicted, average='macro'),
               'old_test_accuracy': accuracy_score(test.label, old_pred), 'old_test_macro_f1': f1_score(test.label, old_pred, average='macro'),
               'new_report': classification_report(test.label, predicted, output_dict=True, zero_division=0)}
    Path('results/mendeley_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with open('models/mendeley_hinglish.pkl', 'wb') as handle:
        pickle.dump({'features': features, 'model': model, 'labels': list(config['label_order'])}, handle)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
