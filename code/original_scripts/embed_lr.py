"""Frozen-encoder baseline: mean-pooled embeddings from a pretrained model + Logistic Regression.
Stable alternative when fine-tuning collapses.
Usage: python embed_lr.py --splits PATH/splits --out PATH/results --model google/muril-base-cased --maxlen 128
"""
import argparse, os, json
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument('--splits', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--model', default='google/muril-base-cased'); ap.add_argument('--maxlen', type=int, default=128)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
tag = f"frozen_{a.model.split('/')[-1]}_ml{a.maxlen}"
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
tr, va, te = [pd.read_csv(f'{a.splits}/{s}.csv').fillna({'text': ''}) for s in ['train', 'val', 'test']]
tok = AutoTokenizer.from_pretrained(a.model)
enc = AutoModel.from_pretrained(a.model).to(dev).eval()
if dev == 'cuda': enc = enc.half()

@torch.no_grad()
def embed(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], truncation=True, max_length=a.maxlen, padding=True, return_tensors='pt').to(dev)
        h = enc(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
        out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy())
    return np.vstack(out)

Xtr, Xva, Xte = [embed(d.text.tolist()) for d in (tr, va, te)]
sc = StandardScaler().fit(Xtr); Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
best = (-1, None)
for C in [0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]:
    clf = LogisticRegression(C=C, max_iter=3000, class_weight='balanced').fit(Xtr, tr.label)
    f = f1_score(va.label, clf.predict(Xva), average='macro'); print('C', C, 'val macro_f1', round(f, 4))
    if f > best[0]: best = (f, C)
clf = LogisticRegression(C=best[1], max_iter=3000, class_weight='balanced').fit(Xtr, tr.label)
p = clf.predict(Xte)
res = dict(model=tag, kind='frozen_lr', C=best[1], val_macro_f1=best[0], test_acc=accuracy_score(te.label, p),
           test_macro_f1=f1_score(te.label, p, average='macro'), test_weighted_f1=f1_score(te.label, p, average='weighted'))
print(json.dumps(res, indent=1))
print(classification_report(te.label, p, target_names=['neg', 'neu', 'pos'], digits=3, zero_division=0))
print(confusion_matrix(te.label, p))
pd.DataFrame({'idx': te.idx, 'label': te.label, 'pred': p}).to_csv(f'{a.out}/{tag}_test_preds.csv', index=False)
with open(f'{a.out}/results.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')
