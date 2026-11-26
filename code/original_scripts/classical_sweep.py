"""CPU-only classical sweep: {word, char, word+char} TF-IDF x {LR, LinearSVC, ComplementNB}.
Best config chosen on VAL macro F1; test scored once. Usage: python classical_sweep.py --splits S --out R
"""
import argparse, os, json, itertools
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ap = argparse.ArgumentParser(); ap.add_argument('--splits', required=True); ap.add_argument('--out', required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tr, va, te = [pd.read_csv(f'{a.splits}/{s}.csv').fillna({'text': ''}) for s in ['train', 'val', 'test']]

def vecs(kind):
    w = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(lowercase=True, analyzer='char_wb', ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return {'word': [w], 'char': [c], 'word+char': [w, c]}[kind]
def feats(kind):
    vs = vecs(kind)
    X = [hstack([v.fit_transform(tr.text) for v in vs]).tocsr()]
    X += [hstack([v.transform(d.text) for v in vs]).tocsr() for d in (va, te)]
    return X
grids = {'LR': (lambda p: LogisticRegression(C=p, max_iter=3000, class_weight='balanced'), [0.03, 0.1, 0.3, 1, 3]),
         'SVM': (lambda p: LinearSVC(C=p, class_weight='balanced'), [0.003, 0.01, 0.03, 0.1, 0.3]),
         'CNB': (lambda p: ComplementNB(alpha=p), [0.1, 0.3, 1, 3])}
rows, best = [], None
for kind in ['word', 'char', 'word+char']:
    Xtr, Xva, Xte = feats(kind)
    for name, (mk, grid) in grids.items():
        for p in grid:
            m = mk(p).fit(Xtr, tr.label)
            f = f1_score(va.label, m.predict(Xva), average='macro'); rows.append((kind, name, p, f))
            if best is None or f > best[0]: best = (f, kind, name, p, Xtr, Xte)
df = pd.DataFrame(rows, columns=['features', 'model', 'param', 'val_macro_f1'])
print(df.loc[df.groupby(['features', 'model']).val_macro_f1.idxmax()].round(4).to_string(index=False))
f, kind, name, p, Xtr, Xte = best
pred = grids[name][0](p).fit(Xtr, tr.label).predict(Xte)
tag = f'T1b_classical_{kind}_{name}_p{p}'
res = dict(model=tag, kind='classical_sweep', val_macro_f1=f, test_acc=accuracy_score(te.label, pred),
           test_macro_f1=f1_score(te.label, pred, average='macro'), test_weighted_f1=f1_score(te.label, pred, average='weighted'))
print('BEST by val:', json.dumps(res, indent=1))
print(classification_report(te.label, pred, target_names=['neg', 'neu', 'pos'], digits=3, zero_division=0)); print(confusion_matrix(te.label, pred))
with open(f'{a.out}/results.jsonl', 'a') as fh: fh.write(json.dumps(res) + '\n')
pd.DataFrame({'idx': te.idx, 'label': te.label, 'pred': pred}).to_csv(f'{a.out}/{tag}_test_preds.csv', index=False)
