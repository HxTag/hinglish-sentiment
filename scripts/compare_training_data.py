"""Compare training sets on the Mendeley validation split."""
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from src.baseline import build_features, build_models
from src.data_loader import load_config
from src.preprocessing import clean_text

config = load_config('config.yaml')
data = pd.read_csv('data/raw/Hinglish.csv')[['text', 'sentiment']].dropna()
data.columns = ['text', 'label']
data['text'] = data.text.map(lambda s: clean_text(s, config['preprocessing']))
data = data[data.text.ne('')]
conflicts = data.groupby('text').label.nunique()
data = data[~data.text.isin(conflicts[conflicts > 1].index)].drop_duplicates('text')
train, rest = train_test_split(data, test_size=.3, random_state=42, stratify=data.label)
validation, test = train_test_split(rest, test_size=.5, random_state=42, stratify=rest.label)
other = pd.read_csv('data/processed/train.csv')[['text','label']].dropna()
other = other[~other.text.isin(data.text)]
examples = ['bahut accha hai', 'bahut bura hai', 'I hate this', 'Yeh movie bahut acchi hai', 'Service bahut kharab hai', 'App baar baar crash ho raha hai, very bad.', 'Aaj meeting 5 baje hai']
for name, frame in [('mendeley',train),('combined',pd.concat([train,other]))]:
    features=build_features(config)
    x=features.fit_transform(frame.text)
    xv=features.transform(validation.text)
    for model_name, model in build_models(42).items():
        model.fit(x,frame.label)
        pred=model.predict(xv)
        print(name,model_name,'macro_f1',round(f1_score(validation.label,pred,average='macro'),4))
        print('examples:',list(zip(examples,model.predict(features.transform(examples)))))
        print(classification_report(validation.label,pred,zero_division=0))
