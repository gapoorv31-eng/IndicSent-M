"""Build the shared train/val/test split from Memotion 3 train.csv.
Usage: python prep_data.py --csv PATH/train.csv --out PATH/splits
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ap = argparse.ArgumentParser()
ap.add_argument('--csv', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

df = pd.read_csv(a.csv)
if 'Unnamed: 0' in df.columns:
    df = df.rename(columns={'Unnamed: 0': 'idx'})
else:
    df['idx'] = np.arange(len(df))          # file number == row number

MAP = {'negative': 0, 'very_negative': 0, 'neutral': 1,
       'positive': 2, 'very_positive': 2}
df['label'] = df['overall'].map(MAP)
assert df['label'].notna().all(), 'unexpected label values'

df['text'] = (df['ocr'].fillna('').astype(str)
              .str.replace('\\n', ' ', regex=False)
              .apply(lambda s: ' '.join(s.split())))

# identical text -> same group (templates); empty text -> own group
df['group'] = np.where(df['text'].str.lower() == '',
                       'empty_' + df['idx'].astype(str), df['text'].str.lower())

def carve(d, n):
    sg = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=a.seed)
    rest, held = next(sg.split(d, d['label'], d['group']))
    return d.iloc[rest], d.iloc[held]

trainval, test = carve(df, 7)
train, val = carve(trainval, 6)

cols = ['idx', 'text', 'label', 'overall']
for n, p in [('train', train), ('val', val), ('test', test)]:
    p[cols].to_csv(f'{a.out}/{n}.csv', index=False)
    print(n, len(p), p['label'].value_counts(normalize=True).sort_index().round(3).to_dict())
assert not set(train.group) & set(val.group)
assert not set(train.group) & set(test.group)
assert not set(val.group) & set(test.group)
print('empty-text rows  train/val/test:',
      [int((p['text'] == '').sum()) for p in (train, val, test)])
print('OK: no template group shared across splits')
