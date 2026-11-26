"""Bootstrap 95% CIs for macro F1 and paired differences vs a reference model.
Reads every *_test_preds.csv (columns idx,label,pred) in --results.
Usage: python compare_models.py --results PATH/results --ref T1_tfidf
"""
import argparse, glob, os
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

ap = argparse.ArgumentParser()
ap.add_argument('--results', required=True); ap.add_argument('--ref', default='T1_tfidf')
ap.add_argument('--n', type=int, default=2000)
a = ap.parse_args()

preds, y = {}, None
for f in sorted(glob.glob(f'{a.results}/*_test_preds.csv')):
    d = pd.read_csv(f).sort_values('idx')
    name = os.path.basename(f).replace('_test_preds.csv', '')
    if y is None: y, idx0 = d.label.values, d.idx.values
    assert (d.idx.values == idx0).all(), f'{name}: different test rows'
    preds[name] = d.pred.values
ref = next((k for k in preds if k.startswith(a.ref)), None)
print('models:', len(preds), '| reference:', ref)

rng = np.random.default_rng(0)
N = len(y); boots = {k: [] for k in preds}
for _ in range(a.n):
    ii = rng.integers(0, N, N)
    for k, p in preds.items():
        boots[k].append(f1_score(y[ii], p[ii], average='macro'))
rows = []
for k, p in preds.items():
    b = np.array(boots[k]); r = dict(model=k, macro_f1=round(f1_score(y, p, average='macro'), 4),
                                     ci95=f'[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]')
    if ref and k != ref:
        d = b - np.array(boots[ref])
        r['diff_vs_ref'] = round(d.mean(), 4)
        r['diff_ci95'] = f'[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]'
        r['P(diff<=0)'] = round(float((d <= 0).mean()), 3)
    rows.append(r)
print(pd.DataFrame(rows).sort_values('macro_f1', ascending=False).to_string(index=False))
