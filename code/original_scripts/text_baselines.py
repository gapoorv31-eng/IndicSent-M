"""B0 (majority) and T1 (TF-IDF + LR). Usage: python text_baselines.py --splits PATH/splits --out PATH/results"""
import argparse, os, json
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument('--splits', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tr, va, te = [pd.read_csv(f'{a.splits}/{s}.csv').fillna({'text': ''}) for s in ['train', 'val', 'test']]

def report(name, y, p):
    m = dict(model=name, acc=accuracy_score(y, p), macro_f1=f1_score(y, p, average='macro'),
             weighted_f1=f1_score(y, p, average='weighted'))
    print(json.dumps({k: (round(v, 4) if not isinstance(v, str) else v) for k, v in m.items()}))
    return m

# B0
maj = int(tr.label.mode()[0])
report('B0_majority', te.label, np.full(len(te), maj))

# T1
word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
char = TfidfVectorizer(lowercase=True, analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
Xtr = hstack([word.fit_transform(tr.text), char.fit_transform(tr.text)]).tocsr()
Xva = hstack([word.transform(va.text), char.transform(va.text)]).tocsr()
Xte = hstack([word.transform(te.text), char.transform(te.text)]).tocsr()
best = (-1, None)
for C in [0.1, 0.3, 1, 3, 10]:
    clf = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xtr, tr.label)
    f = f1_score(va.label, clf.predict(Xva), average='macro'); print('C', C, 'val macro_f1', round(f, 4))
    if f > best[0]: best = (f, C)
clf = LogisticRegression(C=best[1], max_iter=3000, class_weight='balanced').fit(Xtr, tr.label)
p = clf.predict(Xte)
report(f'T1_tfidf_lr_C{best[1]}', te.label, p)
print(classification_report(te.label, p, target_names=['neg', 'neu', 'pos'], digits=3))
print(confusion_matrix(te.label, p))
pd.DataFrame({'idx': te.idx, 'label': te.label, 'pred': p}).to_csv(f'{a.out}/T1_tfidf_lr_test_preds.csv', index=False)
