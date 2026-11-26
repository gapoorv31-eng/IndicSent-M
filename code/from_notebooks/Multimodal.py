# Extracted from notebook: Multimodal.ipynb

# %% ===== cell 0 =====
from google.colab import drive
drive.mount('/content/drive')
import os, glob, json, sys
base = '/content/drive/MyDrive/IndicSent-M'

# 1. Environment record (for reproducibility notes)
try:
    import torch, timm, transformers, sklearn
    print('torch', torch.__version__, '| timm', timm.__version__,
          '| transformers', transformers.__version__, '| sklearn', sklearn.__version__)
    print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')
except Exception as e:
    print('version check failed:', e)

# 2. Split files: columns and a sample row
import pandas as pd
for s in ['train', 'val', 'test']:
    df = pd.read_csv(f'{base}/splits/{s}.csv')
    print(f'\n{s}: {df.shape}, columns = {list(df.columns)}')
    if s == 'train':
        print(df.head(2).to_string())

# 3. Results folder and prediction-file format
print('\nresults/:')
for f in sorted(glob.glob(f'{base}/results/*')):
    print(' ', os.path.basename(f), os.path.getsize(f) // 1024, 'KB')
for f in sorted(glob.glob(f'{base}/results/*_test_preds.csv'))[:1]:
    p = pd.read_csv(f)
    print('\nexample preds file:', os.path.basename(f), list(p.columns), p.shape)
with open(f'{base}/results/results.jsonl') as fh:
    lines = fh.readlines()
print('\nresults.jsonl:', len(lines), 'lines; first:', lines[0][:300])

# 4. Any cached features / checkpoints already on Drive?
print('\nCandidate feature/ckpt files:')
for pat in ['**/*.npy', '**/*.npz', '**/*.pt', '**/*.pth']:
    for f in glob.glob(f'{base}/{pat}', recursive=True):
        if 'archive' not in f:
            print(' ', f.replace(base + '/', ''), os.path.getsize(f) // (1024 * 1024), 'MB')

# 5. Where are the extracted images?
print('\nDataset/memotion3 contents:', os.listdir(f'{base}/Dataset/memotion3'))

# %% ===== cell 1 =====
from google.colab import drive
drive.mount('/content/drive')
import os, glob, re, zipfile, pandas as pd
base = '/content/drive/MyDrive/IndicSent-M'
ds = f'{base}/Dataset/memotion3'

# 1. Raw dataset files: columns + sample rows
for f in ['train.csv', 'test.csv']:
    df = pd.read_csv(f'{ds}/{f}')
    print(f, df.shape, list(df.columns))
    print(df.head(2).to_string()[:600], '\n')

# 2. Image naming: zip contents (names only) and extracted test folder
z = zipfile.ZipFile(f'{ds}/trainImages.zip')
names = z.namelist()
print('trainImages.zip:', len(names), 'entries; first 5:', names[:5])
tdir = f'{ds}/testImages'
print('testImages dir:', len(os.listdir(tdir)), 'files; first 5:', sorted(os.listdir(tdir))[:5])
print('/content now has:', [d for d in os.listdir('/content') if d != 'drive'])

# 3. How do earlier scripts load images/models? (print matching lines only)
pat = re.compile(r'create_model|pretrained|resolve_data_config|transforms|Resize|Normalize|'
                 r'image|\.jpg|\.png|zip|from_pretrained|max_length|pool|mean|\[CLS\]|cls|hidden', re.I)
for s in ['train_image.py', 'embed_lr.py']:
    print(f'\n===== {s} =====')
    for i, line in enumerate(open(f'{base}/code/{s}'), 1):
        if pat.search(line):
            print(f'{i:3d}: {line.rstrip()[:160]}')

# 4. Does idx in the splits map onto the image names?
sp = pd.concat([pd.read_csv(f'{base}/splits/{s}.csv').assign(split=s) for s in ['train', 'val', 'test']])
print('\nsplit idx range:', sp.idx.min(), sp.idx.max(), '| unique:', sp.idx.nunique(), 'of', len(sp))

# %% ===== cell 2 =====
from google.colab import drive
drive.mount('/content/drive')
import os, zipfile, shutil, time, numpy as np, pandas as pd, torch, timm, transformers
from PIL import Image
from torchvision import transforms as T
from transformers import AutoTokenizer, AutoModel

base = '/content/drive/MyDrive/IndicSent-M'
fdir = f'{base}/features'; os.makedirs(fdir, exist_ok=True)
loc = '/content/feats_tmp'; os.makedirs(loc, exist_ok=True)
dev = 'cuda'
print('torch', torch.__version__, '| timm', timm.__version__, '| transformers', transformers.__version__,
      '| GPU', torch.cuda.get_device_name(0))

splits = {s: pd.read_csv(f'{base}/splits/{s}.csv') for s in ['train', 'val', 'test']}

def done(names):  # skip-if-exists on Drive
    return all(os.path.exists(f'{fdir}/{n}') for n in names)

def publish(n):   # local tmp -> Drive, only after a shard is complete
    shutil.copy(f'{loc}/{n}', f'{fdir}/{n}.part'); os.replace(f'{fdir}/{n}.part', f'{fdir}/{n}')

# ---------- Stage 1: ViT-B/16 image features ----------
img_names = lambda s: [f'{s}_vit_cls.npy', f'{s}_vit_patch7x7.npy']
if not all(done(img_names(s)) for s in splits):
    if not os.path.isdir('/content/trainImages') or len(os.listdir('/content/trainImages')) < 7000:
        t = time.time()
        shutil.copy(f'{base}/Dataset/memotion3/trainImages.zip', '/content/trainImages.zip')
        zipfile.ZipFile('/content/trainImages.zip').extractall('/content')
        print(f'unzipped in {time.time()-t:.0f}s')
    vit = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=0).to(dev).eval()
    cfg = timm.data.resolve_data_config({}, model=vit)
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(cfg['mean'], cfg['std'])])
    npfx = vit.num_prefix_tokens

    class DS(torch.utils.data.Dataset):
        def __init__(s, idx): s.idx = list(idx)
        def __len__(s): return len(s.idx)
        def __getitem__(s, i): return tf(Image.open(f'/content/trainImages/{s.idx[i]}.jpg').convert('RGB'))

    for s, df in splits.items():
        if done(img_names(s)): print(s, 'images: skip'); continue
        t = time.time(); N = len(df)
        cls = np.lib.format.open_memmap(f'{loc}/{s}_vit_cls.npy', 'w+', np.float32, (N, 768))
        pat = np.lib.format.open_memmap(f'{loc}/{s}_vit_patch7x7.npy', 'w+', np.float16, (N, 49, 768))
        dl = torch.utils.data.DataLoader(DS(df.idx), batch_size=64, num_workers=2)
        i = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for x in dl:
                h = vit.forward_features(x.to(dev))                      # (B, 197, 768), after final norm
                B = h.shape[0]
                p = h[:, npfx:].reshape(B, 14, 14, 768).permute(0, 3, 1, 2)
                p = torch.nn.functional.avg_pool2d(p.float(), 2).flatten(2).transpose(1, 2)  # (B,49,768)
                cls[i:i+B] = h[:, 0].float().cpu().numpy()
                pat[i:i+B] = p.half().cpu().numpy(); i += B
        cls.flush(); pat.flush(); del cls, pat
        for n in img_names(s): publish(n)
        print(f'{s} images done: {N} in {time.time()-t:.0f}s')
    del vit; torch.cuda.empty_cache()

# ---------- Stage 2: XLM-R text features ----------
txt_names = lambda s: [f'{s}_xlmr_mean.npy', f'{s}_xlmr_tok.npy', f'{s}_xlmr_mask.npy']
if not all(done(txt_names(s)) for s in splits):
    tok = AutoTokenizer.from_pretrained('xlm-roberta-base')
    enc = AutoModel.from_pretrained('xlm-roberta-base').to(dev).eval()
    for s, df in splits.items():
        if done(txt_names(s)): print(s, 'text: skip'); continue
        t = time.time(); texts = df.text.fillna('').astype(str).tolist(); N = len(texts)
        L = min(128, max(len(x) for x in tok(texts, truncation=True, max_length=128)['input_ids']))
        mean = np.lib.format.open_memmap(f'{loc}/{s}_xlmr_mean.npy', 'w+', np.float32, (N, 768))
        tk = np.lib.format.open_memmap(f'{loc}/{s}_xlmr_tok.npy', 'w+', np.float16, (N, L, 768))
        mk = np.lib.format.open_memmap(f'{loc}/{s}_xlmr_mask.npy', 'w+', np.uint8, (N, L))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            for i in range(0, N, 64):
                b = tok(texts[i:i+64], truncation=True, max_length=128, padding='max_length',
                        return_tensors='pt')
                ids, am = b['input_ids'][:, :L].to(dev), b['attention_mask'][:, :L].to(dev)
                h = enc(input_ids=ids, attention_mask=am).last_hidden_state.float()
                m = am.unsqueeze(-1).float()
                mean[i:i+len(ids)] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()   # masked mean
                tk[i:i+len(ids)] = h.half().cpu().numpy(); mk[i:i+len(ids)] = am.cpu().numpy()
        mean.flush(); tk.flush(); mk.flush(); del mean, tk, mk
        for n in txt_names(s): publish(n)
        print(f'{s} text done: N={N}, L={L}, {time.time()-t:.0f}s')

# ---------- Sanity check (CPU, seconds) ----------
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
y = {s: splits[s].label.values for s in splits}
for name, key in [('XLM-R mean  (expect ~0.42)', 'xlmr_mean'), ('ViT CLS      (expect ~0.37)', 'vit_cls')]:
    X = {s: np.load(f'{fdir}/{s}_{key}.npy') for s in splits}
    sc = StandardScaler().fit(X['train'])
    lr = LogisticRegression(max_iter=2000, C=0.1).fit(sc.transform(X['train']), y['train'])
    print(f'{name}: val F1 {f1_score(y["val"], lr.predict(sc.transform(X["val"])), average="macro"):.3f} | '
          f'test F1 {f1_score(y["test"], lr.predict(sc.transform(X["test"])), average="macro"):.3f}')
print('\nfiles:', sorted(os.listdir(fdir)))

# %% ===== cell 3 =====
from google.colab import drive
drive.mount('/content/drive')
import re, numpy as np, pandas as pd, itertools, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore')
base = '/content/drive/MyDrive/IndicSent-M'; fdir = f'{base}/features'

# 1. How do the earlier scripts set up LR? (matching lines only)
for s in ['embed_lr.py', 'train_image.py']:
    print(f'== {s} ==')
    for i, l in enumerate(open(f'{base}/code/{s}'), 1):
        if re.search(r'LogisticRegression|class_weight|StandardScaler|weight=|CrossEntropy|C=', l):
            print(f'{i:3d}: {l.rstrip()[:170]}')

# 2. LR variants on cached features; selection on VAL only
y = {s: pd.read_csv(f'{base}/splits/{s}.csv').label.values for s in ['train', 'val', 'test']}
print('\nclass share (train):', np.round(np.bincount(y['train']) / len(y['train']), 3))
for name, key in [('XLM-R mean', 'xlmr_mean'), ('ViT CLS', 'vit_cls')]:
    X = {s: np.load(f'{fdir}/{s}_{key}.npy') for s in y}
    rows = []
    for scale, cw, C in itertools.product([True, False], [None, 'balanced'], [0.01, 0.1, 1.0]):
        A = {s: X[s] for s in X}
        if scale:
            sc = StandardScaler().fit(X['train']); A = {s: sc.transform(X[s]) for s in X}
        m = LogisticRegression(max_iter=3000, C=C, class_weight=cw).fit(A['train'], y['train'])
        f = lambda s: f1_score(y[s], m.predict(A[s]), average='macro')
        rows.append((f('val'), f('test'), scale, cw, C))
    rows.sort(reverse=True)
    print(f'\n== {name}: top 4 by VAL macro F1 ==')
    for v, t, sc_, cw, C in rows[:4]:
        print(f'val {v:.3f} | test {t:.3f} | scale={sc_} cw={cw} C={C}')

# %% ===== cell 4 =====
from google.colab import drive
drive.mount('/content/drive')
import re, time, numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore')
base = '/content/drive/MyDrive/IndicSent-M'; fdir = f'{base}/features'
S = ['train', 'val', 'test']
df = {s: pd.read_csv(f'{base}/splits/{s}.csv') for s in S}
y = {s: df[s].label.values for s in S}

# 1. Your C grid from embed_lr.py
print('== embed_lr.py, lines 30-40 ==')
for i, l in enumerate(open(f'{base}/code/embed_lr.py'), 1):
    if 30 <= i <= 40: print(f'{i:3d}: {l.rstrip()[:150]}')

# 2. Integrity checks
print('\n== Integrity ==')
for s in S:
    N = len(df[s])
    cls = np.load(f'{fdir}/{s}_vit_cls.npy'); pat = np.load(f'{fdir}/{s}_vit_patch7x7.npy', mmap_mode='r')
    mean = np.load(f'{fdir}/{s}_xlmr_mean.npy'); mk = np.load(f'{fdir}/{s}_xlmr_mask.npy')
    tk = np.load(f'{fdir}/{s}_xlmr_tok.npy', mmap_mode='r')
    shapes_ok = (cls.shape[0] == pat.shape[0] == mean.shape[0] == mk.shape[0] == tk.shape[0] == N)
    finite = all(np.isfinite(a).all() for a in [cls, mean]) and np.isfinite(np.asarray(pat[:200], dtype=np.float32)).all()
    # cached mean vs masked mean of cached token states (first 200 rows; fp16 tolerance)
    h = np.asarray(tk[:200], dtype=np.float32); m = mk[:200, :, None].astype(np.float32)
    rec = (h * m).sum(1) / m.sum(1)
    err = np.abs(rec - mean[:200]).max()
    # patch mean should be close to CLS-scale (rough)
    ps = np.asarray(pat[:200], dtype=np.float32).mean((0, 1, 2)); cs = cls[:200].mean()
    print(f'{s}: N={N} shapes_ok={shapes_ok} finite={finite} | mean-vs-token max err={err:.4f} '
          f'| empty-text rows={(mk.sum(1) == 0).sum()} | patch/cls mean {ps:.3f}/{cs:.3f}')
    # alignment: same text -> same row? check texts that are duplicated in the split have identical features
    dup = df[s].text.fillna('').duplicated(keep=False)
    if dup.sum() > 1:
        g = df[s][dup].assign(k=df[s][dup].text.fillna('')).groupby('k').indices
        d = max((np.abs(mean[v[0]] - mean[v[1]]).max() for v in g.values() if len(v) > 1), default=0)
        print(f'   duplicate-text rows: {dup.sum()}, max feature diff between duplicates = {d:.5f} (expect ~0)')

# 3. Your recipe: scaled + balanced, C grid, selection on val
print('\n== Your recipe (scaled, balanced), C picked on val ==')
for name, key, ref in [('XLM-R mean', 'xlmr_mean', 0.421), ('ViT CLS', 'vit_cls', 0.373)]:
    X = {s: np.load(f'{fdir}/{s}_{key}.npy') for s in S}
    sc = StandardScaler().fit(X['train']); A = {s: sc.transform(X[s]) for s in S}
    best = None
    for C in [0.001, 0.003, 0.01, 0.03]:
        t = time.time()
        m = LogisticRegression(C=C, max_iter=500, tol=1e-3, class_weight='balanced').fit(A['train'], y['train'])
        v = f1_score(y['val'], m.predict(A['val']), average='macro')
        te = f1_score(y['test'], m.predict(A['test']), average='macro')
        print(f'  {name} C={C}: val {v:.3f} | test {te:.3f} | {time.time()-t:.0f}s')
        if best is None or v > best[0]: best = (v, te, C)
    print(f'  -> {name} selected C={best[2]}: val {best[0]:.3f}, test {best[1]:.3f} (your earlier ~{ref})')

# %% ===== cell 5 =====
import numpy as np, pandas as pd
base = '/content/drive/MyDrive/IndicSent-M'; fdir = f'{base}/features'
for s in ['train', 'val', 'test']:
    d = pd.read_csv(f'{base}/splits/{s}.csv'); d['t'] = d.text.fillna('').astype(str)
    mean = np.load(f'{fdir}/{s}_xlmr_mean.npy')
    worst, n = 0.0, 0
    for _, g in d.groupby('t'):
        pos = g.index.values                      # original row positions
        if len(pos) > 1:
            n += 1; worst = max(worst, np.abs(mean[pos] - mean[pos[0]]).max())
    print(f'{s}: {n} duplicated texts, max feature diff = {worst:.5f} (expect < 0.01)')

# %% ===== cell 6 =====
from google.colab import drive
drive.mount('/content/drive')
import os, json, time, warnings, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
warnings.filterwarnings('ignore')
base = '/content/drive/MyDrive/IndicSent-M'; fdir = f'{base}/features'; res = f'{base}/results'
S = ['train', 'val', 'test']

# skip-if-done
rj = f'{res}/results.jsonl'
if os.path.exists(rj) and any('"fusion_f1"' in l for l in open(rj)):
    print('F1 already recorded in results.jsonl -> skipping (delete those lines to force a rerun)')
    raise SystemExit

df = {s: pd.read_csv(f'{base}/splits/{s}.csv') for s in S}
y = {s: df[s].label.values for s in S}
F = lambda yt, p: f1_score(yt, p, average='macro')
xl = {s: np.load(f'{fdir}/{s}_xlmr_mean.npy') for s in S}
vi = {s: np.load(f'{fdir}/{s}_vit_cls.npy') for s in S}
cat = {s: np.hstack([xl[s], vi[s]]) for s in S}

def prep(X):
    sc = StandardScaler().fit(X['train']); return {s: sc.transform(X[s]) for s in S}

def fit_lr(A, Cs=(0.0003, 0.001, 0.003, 0.01, 0.03)):
    best = None
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=500, tol=1e-3, class_weight='balanced').fit(A['train'], y['train'])
        pv = m.predict_proba(A['val']); v = F(y['val'], pv.argmax(1))
        if best is None or v > best['val']:
            best = dict(C=C, val=v, pv=pv, pt=m.predict_proba(A['test']))
    best['test'] = F(y['test'], best['pt'].argmax(1)); return best

R = {}  # tag -> dict(val, test, pv, pt, extra)
t0 = time.time()
R['xlmr_only'] = fit_lr(prep(xl)); R['vit_only'] = fit_lr(prep(vi)); R['concat_lr'] = fit_lr(prep(cat))
print(f'LR fits done in {time.time()-t0:.0f}s')

# T1b refit (approximate: char 2-5 TF-IDF + LR C=0.1; your exact vectorizer settings not seen)
txt = {s: df[s].text.fillna('').astype(str).values for s in S}
tv = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), sublinear_tf=True, min_df=2).fit(txt['train'])
T = {s: tv.transform(txt[s]) for s in S}
bt = None
for cw in [None, 'balanced']:
    m = LogisticRegression(C=0.1, max_iter=1000, class_weight=cw).fit(T['train'], y['train'])
    pv = m.predict_proba(T['val']); v = F(y['val'], pv.argmax(1))
    if bt is None or v > bt['val']: bt = dict(val=v, pv=pv, pt=m.predict_proba(T['test']), cw=cw)
bt['test'] = F(y['test'], bt['pt'].argmax(1)); R['t1b_refit'] = bt
print(f"T1b refit: val {bt['val']:.3f} (recorded T1b val 0.440, test 0.441), cw={bt['cw']}")

def blend(a, b):  # weight on a chosen on val
    best = None
    for w in [0.5, 0.6, 0.7, 0.8]:
        pv = w * a['pv'] + (1 - w) * b['pv']; v = F(y['val'], pv.argmax(1))
        if best is None or v > best['val']:
            best = dict(w=w, val=v, pv=pv, pt=w * a['pt'] + (1 - w) * b['pt'])
    best['test'] = F(y['test'], best['pt'].argmax(1)); return best

R['late_xlmr_vit'] = blend(R['xlmr_only'], R['vit_only'])
R['late_t1b_vit'] = blend(R['t1b_refit'], R['vit_only'])
txt2 = dict(pv=(R['xlmr_only']['pv'] + R['t1b_refit']['pv']) / 2, pt=(R['xlmr_only']['pt'] + R['t1b_refit']['pt']) / 2)
txt2['val'] = F(y['val'], txt2['pv'].argmax(1)); txt2['test'] = F(y['test'], txt2['pt'].argmax(1)); R['text_xlmr+t1b'] = txt2
R['late_3way'] = blend(txt2, R['vit_only'])

# MLP on concat, 3 seeds
A = prep(cat); d = A['train'].shape[1]
Xt, Xv, Xe = [torch.tensor(A[s], dtype=torch.float32) for s in S]; yt = torch.tensor(y['train'])
cw = torch.tensor(len(yt) / (3 * np.bincount(y['train'])), dtype=torch.float32)
def mlp(seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.5), nn.Linear(256, 3))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2); lf = nn.CrossEntropyLoss(weight=cw)
    best = (-1, None, None)
    for ep in range(40):
        net.train(); perm = torch.randperm(len(yt))
        for i in range(0, len(yt), 128):
            b = perm[i:i + 128]; opt.zero_grad(); lf(net(Xt[b]), yt[b]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = F(y['val'], net(Xv).argmax(1).numpy())
            if v > best[0]: best = (v, torch.softmax(net(Xe), 1).numpy(), ep)
    return best
mlp_runs = {}
for sd in [42, 43, 44]:
    v, pt, ep = mlp(sd); mlp_runs[sd] = (v, F(y['test'], pt.argmax(1)), ep, pt)
    print(f'MLP seed {sd}: val {v:.3f} | test {mlp_runs[sd][1]:.3f} | best epoch {ep}')
mt = [mlp_runs[s][1] for s in mlp_runs]

# Paired bootstrap (1000 resamples) of fusion vs its text-only control
rng = np.random.default_rng(0); n = len(y['test']); idx = rng.integers(0, n, (1000, n))
def boot(a, b):
    pa, pb = R[a]['pt'].argmax(1), R[b]['pt'].argmax(1)
    d = np.array([F(y['test'][i], pa[i]) - F(y['test'][i], pb[i]) for i in idx])
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)

# Summary
print('\n=== F1 summary (C / blend weight chosen on VAL; test reported once) ===')
print(f"{'model':16s} {'val':>6s} {'test':>6s}  extra")
for k in ['xlmr_only', 'vit_only', 'concat_lr', 't1b_refit', 'text_xlmr+t1b', 'late_xlmr_vit', 'late_t1b_vit', 'late_3way']:
    ex = {q: R[k][q] for q in ['C', 'w'] if q in R[k]}
    print(f"{k:16s} {R[k]['val']:6.3f} {R[k]['test']:6.3f}  {ex}")
print(f"{'mlp_concat':16s} {np.mean([mlp_runs[s][0] for s in mlp_runs]):6.3f} {np.mean(mt):6.3f}  +/- {np.std(mt):.3f} (3 seeds)")
print('\nPaired bootstrap, test macro F1 difference [95% CI]:')
for a, b in [('concat_lr', 'xlmr_only'), ('late_xlmr_vit', 'xlmr_only'), ('late_t1b_vit', 't1b_refit'), ('late_3way', 't1b_refit')]:
    m_, lo, hi = boot(a, b); print(f'  {a} - {b}: {m_:+.3f} [{lo:+.3f}, {hi:+.3f}]')

# Save (once, at the end)
with open(rj, 'a') as fh:
    for k, r in R.items():
        fh.write(json.dumps(dict(kind='fusion_f1', model=k, val_macro_f1=r['val'], test_macro_f1=r['test'],
                 test_acc=float(accuracy_score(y['test'], r['pt'].argmax(1))),
                 **{q: r[q] for q in ['C', 'w'] if q in r})) + '\n')
    for sd, (v, t_, ep, pt) in mlp_runs.items():
        fh.write(json.dumps(dict(kind='fusion_f1', model='mlp_concat', seed=sd, val_macro_f1=v, test_macro_f1=t_,
                 best_epoch=ep, test_acc=float(accuracy_score(y['test'], pt.argmax(1))))) + '\n')
np.savez(f'{res}/F1_probs.npz', **{f'{k}_{s}': R[k][p] for k in R for s, p in [('val', 'pv'), ('test', 'pt')]})
for k in ['concat_lr', 'late_xlmr_vit', 'late_t1b_vit', 'late_3way']:
    pd.DataFrame(dict(idx=df['test'].idx, label=y['test'], pred=R[k]['pt'].argmax(1))).to_csv(
        f'{res}/F1_{k}_test_preds.csv', index=False)
print(f'\nSaved to results.jsonl, F1_probs.npz and 4 pred CSVs. Total time {time.time()-t0:.0f}s')

# %% ===== cell 7 =====
from google.colab import drive
drive.mount('/content/drive')
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
base = '/content/drive/MyDrive/IndicSent-M'; res = f'{base}/results'
P = np.load(f'{res}/F1_probs.npz')
y = {s: pd.read_csv(f'{base}/splits/{s}.csv').label.values for s in ['val', 'test']}
F = lambda yt, p: f1_score(yt, p, average='macro')
rng = np.random.default_rng(0)

for text_key in ['t1b_refit', 'xlmr_only']:
    print(f'\n================ text = {text_key} vs image = vit_only ================')
    for s in ['val', 'test']:
        pt, pv = P[f'{text_key}_{s}'], P[f'vit_only_{s}']
        t, v = pt.argmax(1), pv.argmax(1); yy = y[s]
        tc, vc = t == yy, v == yy
        wrong = ~tc
        # 1. Complementarity
        rescue = (wrong & vc).mean()                 # text wrong AND vit right
        indep = wrong.mean() * vc.mean()             # expected if errors were independent
        print(f'\n[{s}] text acc {tc.mean():.3f} | vit acc {vc.mean():.3f} | both right {(tc & vc).mean():.3f} '
              f'| both wrong {(wrong & ~vc).mean():.3f}')
        print(f'  vit right where text wrong: {rescue:.3f} of all rows (independence would give {indep:.3f}); '
              f'among text errors: {vc[wrong].mean():.3f}')
        # 2. Oracle upper bound (uses labels: NOT achievable, only a ceiling)
        orc = np.where(wrong & vc, v, t)
        print(f'  ORACLE ceiling (pick vit whenever text wrong & vit right): acc {(orc == yy).mean():.3f}, '
              f'macro F1 {F(yy, orc):.3f}  vs text-only F1 {F(yy, t):.3f}')
        # 3. Is text confidence informative about its own errors?
        conf = pt.max(1)
        lo = conf <= np.median(conf)
        print(f'  text acc on low-confidence half {tc[lo].mean():.3f} | high-confidence half {tc[~lo].mean():.3f}')

    # 4. Realistic gate: use vit when text confidence < threshold (threshold picked on VAL)
    best = (-1, None)
    for th in np.arange(0.35, 0.80, 0.05):
        g = np.where(P[f'{text_key}_val'].max(1) < th, P['vit_only_val'].argmax(1), P[f'{text_key}_val'].argmax(1))
        f = F(y['val'], g)
        if f > best[0]: best = (f, th)
    th = best[1]
    gt = np.where(P[f'{text_key}_test'].max(1) < th, P['vit_only_test'].argmax(1), P[f'{text_key}_test'].argmax(1))
    base_t = F(y['test'], P[f'{text_key}_test'].argmax(1))
    # paired bootstrap of gate vs text-only
    a = P[f'{text_key}_test'].argmax(1); n = len(a); idx = rng.integers(0, n, (1000, n))
    d = np.array([F(y['test'][i], gt[i]) - F(y['test'][i], a[i]) for i in idx])
    print(f'\n  CONFIDENCE GATE (threshold {th:.2f} picked on val, val F1 {best[0]:.3f}): '
          f'test F1 {F(y["test"], gt):.3f} vs text-only {base_t:.3f} | diff {d.mean():+.3f} '
          f'[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]')
    print(f'  gate switches to ViT on {(P[f"{text_key}_test"].max(1) < th).mean():.1%} of test rows')

# %% ===== cell 8 =====
from google.colab import drive
drive.mount('/content/drive')
import os, json, time, copy, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score
base = '/content/drive/MyDrive/IndicSent-M'; fdir = f'{base}/features'; res = f'{base}/results'
rj = f'{res}/results.jsonl'; dev = 'cuda'; S = ['train', 'val', 'test']; SEED = 42
print('GPU:', torch.cuda.get_device_name(0), '| torch', torch.__version__)

# skip-if-done
done = {}
if os.path.exists(rj):
    for l in open(rj):
        r = json.loads(l)
        if r.get('kind') == 'fusion_f2lite': done[r['model']] = r
df = {s: pd.read_csv(f'{base}/splits/{s}.csv') for s in S}
y = {s: torch.tensor(df[s].label.values).to(dev) for s in S}
F = lambda yt, p: f1_score(yt, p, average='macro')

tok = {s: torch.from_numpy(np.load(f'{fdir}/{s}_xlmr_tok.npy')).to(dev) for s in S}      # fp16 (N,128,768)
msk = {s: torch.from_numpy(np.load(f'{fdir}/{s}_xlmr_mask.npy')).to(dev).bool() for s in S}
img = {s: torch.from_numpy(np.load(f'{fdir}/{s}_vit_patch7x7.npy')).to(dev) for s in S}   # fp16 (N,49,768)
cnt = np.bincount(df['train'].label.values)
cw = torch.tensor(len(df['train']) / (3 * cnt), dtype=torch.float32, device=dev)

class Head(nn.Module):
    def __init__(s, mode, d=256, p=0.3):
        super().__init__(); s.mode = mode
        s.tp = nn.Sequential(nn.LayerNorm(768), nn.Dropout(p), nn.Linear(768, d))
        s.ip = nn.Sequential(nn.LayerNorm(768), nn.Dropout(p), nn.Linear(768, d))
        s.pos = nn.Parameter(torch.zeros(1, 49, d))
        s.att = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True); s.ln = nn.LayerNorm(d)
        s.cls = nn.Sequential(nn.Dropout(p), nn.Linear(d, 3))
    def forward(s, t, m, im):
        q = s.tp(t.float())
        if s.mode != 'textonly':
            k = s.ip(im.float()) + s.pos
            a, _ = s.att(q, k, k); q = s.ln(q + a)
        mf = m.unsqueeze(-1).float()
        return s.cls((q * mf).sum(1) / mf.sum(1).clamp(min=1))

def predict(net, s, imgs):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(y[s]), 256):
            out.append(torch.softmax(net(tok[s][i:i+256], msk[s][i:i+256], imgs[s][i:i+256]).float(), 1))
    return torch.cat(out).cpu().numpy()

def run(mode):
    tag = f'f2lite_{mode}_s{SEED}'
    if tag in done:
        r = done[tag]; print(f'{tag}: already done (val {r["val_macro_f1"]:.3f}, test {r["test_macro_f1"]:.3f}) -> skip'); return r
    torch.manual_seed(SEED); np.random.seed(SEED); t0 = time.time()
    imgs = img
    if mode == 'shuffle':
        rng = np.random.default_rng(0)
        imgs = {s: img[s][torch.tensor(rng.permutation(len(img[s]))).to(dev)] for s in S}
    net = Head(mode).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2); lf = nn.CrossEntropyLoss(weight=cw)
    best, bad, N = (-1, None, -1), 0, len(y['train'])
    for ep in range(25):
        net.train(); perm = torch.randperm(N, device=dev)
        for i in range(0, N, 64):
            b = perm[i:i+64]
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lf(net(tok['train'][b], msk['train'][b], imgs['train'][b]).float(), y['train'][b])
            opt.zero_grad(); loss.backward(); opt.step()
        v = F(y['val'].cpu().numpy(), predict(net, 'val', imgs).argmax(1))
        if v > best[0]: best, bad = (v, copy.deepcopy(net.state_dict()), ep), 0
        else: bad += 1
        if ep % 5 == 0: print(f'  {mode} ep{ep} val {v:.3f}')
        if bad >= 7: break
    net.load_state_dict(best[1]); pt = predict(net, 'test', imgs); yt = y['test'].cpu().numpy()
    r = dict(kind='fusion_f2lite', model=tag, mode=mode, seed=SEED, val_macro_f1=float(best[0]), best_epoch=best[2],
             test_macro_f1=float(F(yt, pt.argmax(1))), test_acc=float(accuracy_score(yt, pt.argmax(1))))
    with open(rj, 'a') as fh: fh.write(json.dumps(r) + '\n')
    if mode == 'real':
        pd.DataFrame(dict(idx=df['test'].idx, label=yt, pred=pt.argmax(1))).to_csv(f'{res}/{tag}_test_preds.csv', index=False)
    print(f'{tag}: val {best[0]:.3f} (ep {best[2]}) | test {r["test_macro_f1"]:.3f} | {time.time()-t0:.0f}s'); return r

R = {m: run(m) for m in ['textonly', 'shuffle', 'real']}
v = {m: R[m]['val_macro_f1'] for m in R}
print('\n=== F2-lite (single seed 42) ===')
for m in R: print(f'{m:9s} val {R[m]["val_macro_f1"]:.3f} | test {R[m]["test_macro_f1"]:.3f}')
gap = v['real'] - max(v['textonly'], v['shuffle'])
print(f'\nStop rule: real - best control (val) = {gap:+.3f} -> ' +
      ('PASS (>= 0.01): worth 3 seeds' if gap >= 0.01 else 'NOT passed: report as null, do not repeat'))

# %% ===== cell 9 =====
from google.colab import drive
drive.mount('/content/drive')
import os, json, time, copy, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score
base = '/content/drive/MyDrive/IndicSent-M'; fdir = f'{base}/features'; res = f'{base}/results'
rj = f'{res}/results.jsonl'; dev = 'cuda'; S = ['train', 'val', 'test']

def load_done():
    d = {}
    for l in open(rj):
        r = json.loads(l)
        if r.get('kind') == 'fusion_f2lite': d[r['model']] = r
    return d
done = load_done()
df = {s: pd.read_csv(f'{base}/splits/{s}.csv') for s in S}
y = {s: torch.tensor(df[s].label.values).to(dev) for s in S}
F = lambda yt, p: f1_score(yt, p, average='macro')
tok = {s: torch.from_numpy(np.load(f'{fdir}/{s}_xlmr_tok.npy')).to(dev) for s in S}
msk = {s: torch.from_numpy(np.load(f'{fdir}/{s}_xlmr_mask.npy')).to(dev).bool() for s in S}
img = {s: torch.from_numpy(np.load(f'{fdir}/{s}_vit_patch7x7.npy')).to(dev) for s in S}
cnt = np.bincount(df['train'].label.values)
cw = torch.tensor(len(df['train']) / (3 * cnt), dtype=torch.float32, device=dev)

class Head(nn.Module):
    def __init__(s, mode, d=256, p=0.3):
        super().__init__(); s.mode = mode
        s.tp = nn.Sequential(nn.LayerNorm(768), nn.Dropout(p), nn.Linear(768, d))
        s.ip = nn.Sequential(nn.LayerNorm(768), nn.Dropout(p), nn.Linear(768, d))
        s.pos = nn.Parameter(torch.zeros(1, 49, d))
        s.att = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True); s.ln = nn.LayerNorm(d)
        s.cls = nn.Sequential(nn.Dropout(p), nn.Linear(d, 3))
    def forward(s, t, m, im):
        q = s.tp(t.float())
        if s.mode != 'textonly':
            k = s.ip(im.float()) + s.pos
            a, _ = s.att(q, k, k); q = s.ln(q + a)
        mf = m.unsqueeze(-1).float()
        return s.cls((q * mf).sum(1) / mf.sum(1).clamp(min=1))

def predict(net, s, imgs):
    net.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(y[s]), 256):
            out.append(torch.softmax(net(tok[s][i:i+256], msk[s][i:i+256], imgs[s][i:i+256]).float(), 1))
    return torch.cat(out).cpu().numpy()

def run(mode, seed):
    tag = f'f2lite_{mode}_s{seed}'
    if tag in done: print(f'{tag}: already done -> skip'); return
    torch.manual_seed(seed); np.random.seed(seed); t0 = time.time(); imgs = img
    if mode == 'shuffle':
        rng = np.random.default_rng(seed)
        imgs = {s: img[s][torch.tensor(rng.permutation(len(img[s]))).to(dev)] for s in S}
    net = Head(mode).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2); lf = nn.CrossEntropyLoss(weight=cw)
    best, bad, N = (-1, None, -1), 0, len(y['train'])
    for ep in range(25):
        net.train(); perm = torch.randperm(N, device=dev)
        for i in range(0, N, 64):
            b = perm[i:i+64]
            with torch.autocast('cuda', dtype=torch.float16):
                loss = lf(net(tok['train'][b], msk['train'][b], imgs['train'][b]).float(), y['train'][b])
            opt.zero_grad(); loss.backward(); opt.step()
        v = F(y['val'].cpu().numpy(), predict(net, 'val', imgs).argmax(1))
        if v > best[0]: best, bad = (v, copy.deepcopy(net.state_dict()), ep), 0
        else: bad += 1
        if bad >= 7: break
    net.load_state_dict(best[1]); pt = predict(net, 'test', imgs); yt = y['test'].cpu().numpy()
    r = dict(kind='fusion_f2lite', model=tag, mode=mode, seed=seed, val_macro_f1=float(best[0]), best_epoch=best[2],
             test_macro_f1=float(F(yt, pt.argmax(1))), test_acc=float(accuracy_score(yt, pt.argmax(1))))
    with open(rj, 'a') as fh: fh.write(json.dumps(r) + '\n')
    print(f'{tag}: val {best[0]:.3f} (ep {best[2]}) | test {r["test_macro_f1"]:.3f} | {time.time()-t0:.0f}s')

for seed in [43, 44]:
    for mode in ['textonly', 'shuffle', 'real']: run(mode, seed)

# Summary over all seeds on record (42, 43, 44)
done = load_done(); print('\n=== F2-lite, mean +/- SD over seeds (test macro F1) ===')
T = {}
for m in ['textonly', 'shuffle', 'real']:
    rs = sorted([r for r in done.values() if r['mode'] == m], key=lambda r: r['seed'])
    T[m] = {r['seed']: r for r in rs}
    t = [r['test_macro_f1'] for r in rs]; v = [r['val_macro_f1'] for r in rs]
    print(f'{m:9s} test {np.mean(t):.3f} +/- {np.std(t):.3f} {[round(x, 3) for x in t]} | val {np.mean(v):.3f} {[round(x, 3) for x in v]}')
print('\nPer-seed paired differences (test / val):')
for a, b in [('real', 'textonly'), ('real', 'shuffle')]:
    ss = sorted(set(T[a]) & set(T[b]))
    print(f'  {a} - {b}: ' + ' | '.join(
        f's{s} {T[a][s]["test_macro_f1"]-T[b][s]["test_macro_f1"]:+.3f}/{T[a][s]["val_macro_f1"]-T[b][s]["val_macro_f1"]:+.3f}' for s in ss))

# %% ===== cell 10 =====
from google.colab import drive
drive.mount('/content/drive')
import os, re, glob, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
base = '/content/drive/MyDrive/IndicSent-M'; res = f'{base}/results'
te = pd.read_csv(f'{base}/splits/test.csv')
y = te.label.values; idx = te.idx.values

def score(pred):
    return dict(acc=accuracy_score(y, pred), macro=f1_score(y, pred, average='macro'),
                weighted=f1_score(y, pred, average='weighted'))

rows = []
# 1. Saved prediction files (idx,label,pred)
for f in sorted(glob.glob(f'{res}/*_test_preds.csv')):
    p = pd.read_csv(f)
    name = os.path.basename(f).replace('_test_preds.csv', '')
    ok = len(p) == len(te) and (p.idx.values == idx).all() and (p.label.values == y).all()
    if not ok:
        print('ALIGNMENT PROBLEM, skipped:', name); continue
    group = re.sub(r'_s4\d(?=_|$)', '', name)           # strip seed tag for grouping
    seed = re.search(r'_s(4\d)(?=_|$)', name)
    rows.append(dict(group=group, run=name, seed=seed.group(1) if seed else '-', **score(p.pred.values)))

# 2. F1 probabilities saved earlier (argmax of test probs)
P = np.load(f'{res}/F1_probs.npz')
for k in sorted({k[:-5] for k in P.files if k.endswith('_test')}):
    rows.append(dict(group=f'F1_{k}', run=f'F1_{k}', seed='-', **score(P[f'{k}_test'].argmax(1))))

# 3. Majority baseline (always the most common train class)
tr = pd.read_csv(f'{base}/splits/train.csv'); maj = tr.label.value_counts().idxmax()
rows.append(dict(group='majority_class', run='majority_class', seed='-', **score(np.full(len(y), maj))))

d = pd.DataFrame(rows)
# per-group summary: mean +/- SD over runs with seeds
g = d.groupby('group').agg(n=('run', 'count'), acc=('acc', 'mean'), macro=('macro', 'mean'),
                           macro_sd=('macro', 'std'), weighted=('weighted', 'mean'),
                           weighted_sd=('weighted', 'std')).round(3).reset_index()
g = g.sort_values('weighted', ascending=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print('== Per model group (mean over available seeds), test n=1001 ==')
print(g.to_string(index=False))
print('\n== Per run ==')
print(d.drop(columns='group').round(3).sort_values('run').to_string(index=False))

# 4. Cross-check against metrics stored in results.jsonl (where present)
print('\n== results.jsonl rows that already have test_weighted_f1 ==')
for l in open(f'{res}/results.jsonl'):
    r = json.loads(l)
    if 'test_weighted_f1' in r:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
               if k in ('model', 'kind', 'arch', 'mode', 'seed', 'test_acc', 'test_macro_f1', 'test_weighted_f1')})

d.to_csv(f'{res}/metric_matched_test.csv', index=False)
print('\nSaved results/metric_matched_test.csv')

# %% ===== cell 11 =====
from google.colab import drive
drive.mount('/content/drive')
import re, glob, os, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, accuracy_score
base = '/content/drive/MyDrive/IndicSent-M'; res = f'{base}/results'; fdir = f'{base}/features'
sp = {s: pd.read_csv(f'{base}/splits/{s}.csv') for s in ['train', 'val', 'test']}
norm = lambda t: re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9\u0900-\u097f ]', ' ', str(t).lower())).strip()
txt = {s: sp[s].text.fillna('').map(norm).values for s in sp}
y = {s: sp[s].label.values for s in sp}

# --- 1. Exact and near-duplicate TEXT (char TF-IDF cosine), train vs val/test
tv = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=1).fit(txt['train'])
Ttr = tv.transform(txt['train'])
flag = {}
for s in ['val', 'test']:
    sim = (tv.transform(txt[s]) @ Ttr.T).toarray()
    mx, nn = sim.max(1), sim.argmax(1)
    exact = np.array([t != '' and t in set(txt['train']) for t in txt[s]])
    agree = (y['train'][nn] == y[s])
    print(f'\n[{s}] n={len(mx)} | exact text match in train: {exact.sum()} | max-sim >=0.9: {(mx >= .9).sum()} '
          f'| >=0.8: {(mx >= .8).sum()} | >=0.7: {(mx >= .7).sum()}')
    for th in [0.9, 0.8]:
        m = mx >= th
        if m.sum(): print(f'   sim>={th}: label of nearest train neighbour equals own label in {agree[m].mean():.0%} of {m.sum()} cases (chance ~35-40%)')
    flag[s] = dict(text=(mx >= 0.9) | exact, text80=(mx >= 0.8), mx=mx)

# --- 2. Near-duplicate IMAGES via cached ViT CLS cosine (train vs test)
c = {s: np.load(f'{fdir}/{s}_vit_cls.npy') for s in ['train', 'test']}
n = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
isim = n(c['test']) @ n(c['train']).T
imx, inn = isim.max(1), isim.argmax(1)
print('\n[test] image near-duplicates in train (ViT CLS cosine):',
      {th: int((imx >= th).sum()) for th in [0.99, 0.98, 0.95]})
m = imx >= 0.98
if m.sum(): print(f'   sim>=0.98: nearest train image has the same label in {(y["train"][inn][m] == y["test"][m]).mean():.0%} of {m.sum()} cases')
flag['test']['img'] = imx >= 0.98
leak = flag['test']['text'] | flag['test']['img']
print(f'\nTest rows with a near-duplicate (text>=0.9/exact or image>=0.98) in train: {leak.sum()} of {len(leak)} ({leak.mean():.1%})')

# --- 3. Re-score saved predictions: all test vs clean (no near-dup) vs flagged only
def sc(yt, p):
    return (f1_score(yt, p, average='macro'), f1_score(yt, p, average='weighted')) if len(yt) else (np.nan, np.nan)
te = sp['test']; yt = y['test']
pats = ['T1b_classical*', 'T1_tfidf*', 'xlm-roberta-base_lr5e-06_s4*', 'frozen_xlm-roberta*', 'img_vit_base_patch16_224_finetune_s4*',
        'img_vit_base_patch16_224_linear_probe_s4*', 'F1_concat_lr*', 'F1_late_t1b_vit*', 'f2lite_real_s42*']
print(f'\n{"model":55s} {"all macro/wtd":>16s} {"clean macro/wtd":>17s} {"dup-only macro":>15s}')
rows = []
for pat in pats:
    for f in sorted(glob.glob(f'{res}/{pat}_test_preds.csv')):
        p = pd.read_csv(f)
        if not ((p.idx.values == te.idx.values).all()): continue
        pr = p.pred.values
        a, cl, du = sc(yt, pr), sc(yt[~leak], pr[~leak]), sc(yt[leak], pr[leak])
        nm = os.path.basename(f).replace('_test_preds.csv', '')[:55]
        print(f'{nm:55s} {a[0]:.3f}/{a[1]:.3f}      {cl[0]:.3f}/{cl[1]:.3f}       {du[0]:.3f}')
mj = np.full(len(yt), pd.Series(y['train']).value_counts().idxmax())
print(f'{"majority class":55s} {sc(yt, mj)[0]:.3f}/{sc(yt, mj)[1]:.3f}      {sc(yt[~leak], mj[~leak])[0]:.3f}/{sc(yt[~leak], mj[~leak])[1]:.3f}')
print(f'\nclean subset size: {(~leak).sum()} (bootstrap CI half-width grows to about +/-{1.96*0.5/np.sqrt((~leak).sum()):.3f}-ish)')

# %% ===== cell 12 =====
from google.colab import drive
drive.mount('/content/drive')
import os, re, json, shutil, hashlib, platform, sys, time, importlib, warnings
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
warnings.filterwarnings('ignore')

INCLUDE_FEATURES = False    # cached features, ~1.5-2 GB; only needed to rerun fusion
INCLUDE_IMAGE_ZIP = False   # trainImages.zip, ~176 MB
MAKE_ZIP = True

root = Path('/content/drive/MyDrive'); base = root / 'IndicSent-M'
pkg = root / 'IndicSent-M_report_package'
for d in ['code/original_scripts', 'code/from_notebooks', 'notebooks', 'results', 'splits', 'data', 'analysis', 'docs']:
    (pkg / d).mkdir(parents=True, exist_ok=True)
log = []
def note(m): print(m); log.append(m)
def cp(src, dst):
    src, dst = Path(src), Path(dst)
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); return True
    note(f'MISSING: {src}'); return False

# ---------- 1. Copy existing files (no checkpoints, no archive, no images) ----------
for s in ['train', 'val', 'test']: cp(base / 'splits' / f'{s}.csv', pkg / 'splits' / f'{s}.csv')
for f in sorted((base / 'code').glob('*.py')): cp(f, pkg / 'code/original_scripts' / f.name)
for f in (base / 'results').glob('*'):
    if f.is_file(): cp(f, pkg / 'results' / f.name)
ds = base / 'Dataset' / 'memotion3'
for n in ['train.csv', 'test.csv', 'README.txt', 'format.py']: cp(ds / n, pkg / 'data' / n)
if INCLUDE_IMAGE_ZIP: cp(ds / 'trainImages.zip', pkg / 'data' / 'trainImages.zip')
cp(base / 'PROJECT_STATUS.md', pkg / 'docs' / 'PROJECT_STATUS.md')
if INCLUDE_FEATURES: shutil.copytree(base / 'features', pkg / 'features', dirs_exist_ok=True)

# ---------- 2. Colab notebooks: copy and extract code cells ----------
markers = {'F0 feature caching': 'vit_patch7x7', 'F1 fusion baselines': 'fusion_f1',
           'D1 complementarity/gate': 'CONFIDENCE GATE', 'F2-lite cross-attention': 'fusion_f2lite',
           'M1 metric-matched table': 'metric_matched_test', 'L1 leakage check': 'Test rows with a near-duplicate'}
found = {k: [] for k in markers}; nb_count = 0
for p in root.rglob('*.ipynb'):
    if '.ipynb_checkpoints' in str(p) or str(p).startswith(str(pkg)): continue
    try: nb = json.load(open(p, encoding='utf-8'))
    except Exception: continue
    cells = [''.join(c['source']) if isinstance(c['source'], list) else c['source']
             for c in nb.get('cells', []) if c.get('cell_type') == 'code']
    if not any('IndicSent-M' in c for c in cells): continue
    nb_count += 1; shutil.copy2(p, pkg / 'notebooks' / p.name)
    out = [f'# Extracted from notebook: {p.name}\n']
    for i, c in enumerate(cells):
        lines = [('# ' + l if l.lstrip().startswith(('!', '%')) else l) for l in c.split('\n')]
        out.append(f'\n# %% ===== cell {i} =====\n' + '\n'.join(lines) + '\n')
    (pkg / 'code/from_notebooks' / (p.stem + '.py')).write_text(''.join(out), encoding='utf-8')
    for k, m in markers.items():
        if any(m in c for c in cells): found[k].append(p.name)
print(f'\nNotebooks mentioning IndicSent-M: {nb_count}')
for k, v in found.items():
    print(f'  {k:28s} -> {v if v else "NOT FOUND in any saved notebook"}')

# ---------- 3. Environment and split details ----------
env = dict(captured_at=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), python=sys.version.split()[0],
           platform=platform.platform(), note='captured at packaging time; the experiments used torch 2.14.1, timm 1.0.31, transformers 5.22.1, sklearn 1.6.1 on a Tesla T4')
for m in ['torch', 'torchvision', 'timm', 'transformers', 'sklearn', 'pandas', 'numpy']:
    try: env[m] = importlib.import_module(m).__version__
    except Exception: env[m] = 'n/a'
try:
    import torch; env['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none (CPU runtime)'
except Exception: pass
json.dump(env, open(pkg / 'analysis/environment.json', 'w'), indent=2)

sp = {s: pd.read_csv(base / 'splits' / f'{s}.csv') for s in ['train', 'val', 'test']}
stats = {}
for s, d in sp.items():
    vc = d.label.value_counts().sort_index()
    stats[s] = dict(n=len(d), class_counts={int(k): int(v) for k, v in vc.items()},
                    class_share={int(k): round(v / len(d), 4) for k, v in vc.items()},
                    md5=hashlib.md5(open(base / 'splits' / f'{s}.csv', 'rb').read()).hexdigest())
stats['label_map'] = {'0': 'negative', '1': 'neutral', '2': 'positive'}
stats['idx_overlap'] = {f'{a}_{b}': int(len(set(sp[a].idx) & set(sp[b].idx))) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
json.dump(stats, open(pkg / 'analysis/split_stats.json', 'w'), indent=2)
print('\nSplit stats:', {k: stats[k] for k in ['train', 'val', 'test']}, '| overlaps:', stats['idx_overlap'])

# ---------- 4. Results tables recomputed from saved files ----------
rows = [json.loads(l) for l in open(base / 'results/results.jsonl') if l.strip()]
pd.json_normalize(rows).to_csv(pkg / 'results/results_jsonl_flat.csv', index=False)
te = sp['test']; y = te.label.values
def metrics(name, pr):
    cm = confusion_matrix(y, pr, labels=[0, 1, 2]); f1c = f1_score(y, pr, average=None, labels=[0, 1, 2])
    return dict(run=name, acc=accuracy_score(y, pr), macro_f1=f1_score(y, pr, average='macro'),
                weighted_f1=f1_score(y, pr, average='weighted'), f1_neg=f1c[0], f1_neu=f1c[1], f1_pos=f1c[2],
                **{f'cm_true{i}_pred{j}': int(cm[i, j]) for i in range(3) for j in range(3)})
recs, preds = [], {}
for f in sorted((base / 'results').glob('*_test_preds.csv')):
    p = pd.read_csv(f); name = f.name.replace('_test_preds.csv', '')
    if not (len(p) == len(te) and (p.idx.values == te.idx.values).all() and (p.label.values == y).all()):
        note(f'skipped (alignment): {f.name}'); continue
    preds[name] = p.pred.values; recs.append(metrics(name, p.pred.values))
P = np.load(base / 'results/F1_probs.npz')
for k in sorted({k[:-5] for k in P.files if k.endswith('_test')}):
    preds[f'F1prob_{k}'] = P[f'{k}_test'].argmax(1); recs.append(metrics(f'F1prob_{k}', preds[f'F1prob_{k}']))
M = pd.DataFrame(recs); M['group'] = M.run.str.replace(r'_s4\d(?=_|$)', '', regex=True)
M.round(4).to_csv(pkg / 'results/metrics_from_predictions.csv', index=False)
G = M.groupby('group').agg(n_runs=('run', 'count'), acc=('acc', 'mean'), macro_f1=('macro_f1', 'mean'),
                           macro_sd=('macro_f1', 'std'), weighted_f1=('weighted_f1', 'mean'), weighted_sd=('weighted_f1', 'std'))
G.round(4).sort_values('macro_f1', ascending=False).to_csv(pkg / 'results/metrics_grouped_by_model.csv')
print(f'\nRecomputed metrics for {len(M)} runs -> metrics_from_predictions.csv, metrics_grouped_by_model.csv')

# ---------- 5. Analysis numbers that only existed as notebook output ----------
F = lambda a, b: f1_score(a, b, average='macro')
yv = sp['val'].label.values; ana = {}
for tk in ['t1b_refit', 'xlmr_only']:
    for s, yy in [('val', yv), ('test', y)]:
        t, v = P[f'{tk}_{s}'].argmax(1), P['vit_only_' + s].argmax(1)
        wrong, vc = t != yy, v == yy
        ana[f'complementarity_{tk}_{s}'] = dict(text_acc=float((~wrong).mean()), vit_acc=float(vc.mean()),
            vit_right_where_text_wrong=float((wrong & vc).mean()), expected_if_independent=float(wrong.mean() * vc.mean()))
rng = np.random.default_rng(0); n = len(y); idx = rng.integers(0, n, (1000, n))
for a, b in [('concat_lr', 'xlmr_only'), ('late_xlmr_vit', 'xlmr_only'), ('late_t1b_vit', 't1b_refit'), ('late_3way', 't1b_refit')]:
    pa, pb = P[f'{a}_test'].argmax(1), P[f'{b}_test'].argmax(1)
    d = np.array([F(y[i], pa[i]) - F(y[i], pb[i]) for i in idx])
    ana[f'bootstrap_{a}_minus_{b}'] = dict(mean=float(d.mean()), ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)))
t1b = next((k for k in preds if k.startswith('T1b_classical')), None)
if t1b:
    r2 = np.random.default_rng(1).integers(0, n, (1000, n)); bs = np.array([F(y[i], preds[t1b][i]) for i in r2])
    ana['T1b_test_macro_f1_bootstrap_ci'] = dict(point=float(F(y, preds[t1b])), ci_lo=float(np.percentile(bs, 2.5)), ci_hi=float(np.percentile(bs, 97.5)))
print('Complementarity (test, T1b refit): ', ana['complementarity_t1b_refit_test'])

try:  # leakage check (needs cached features for the image part)
    from sklearn.feature_extraction.text import TfidfVectorizer
    norm = lambda t: re.sub(r'\s+', ' ', re.sub(r'[^a-z0-9\u0900-\u097f ]', ' ', str(t).lower())).strip()
    txt = {s: sp[s].text.fillna('').map(norm).values for s in sp}
    tv = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5)).fit(txt['train']); Ttr = tv.transform(txt['train'])
    trset, ytr = set(txt['train']), sp['train'].label.values; lk = {}
    for s in ['val', 'test']:
        sim = (tv.transform(txt[s]) @ Ttr.T).toarray(); mx, nn = sim.max(1), sim.argmax(1)
        exact = np.array([t != '' and t in trset for t in txt[s]]); ag = ytr[nn] == sp[s].label.values
        lk[s] = dict(n=int(len(mx)), exact_match=int(exact.sum()), sim_ge_0_9=int((mx >= .9).sum()), sim_ge_0_8=int((mx >= .8).sum()),
                     label_agree_sim_ge_0_9=float(ag[mx >= .9].mean()) if (mx >= .9).any() else None)
        if s == 'test': text_flag = (mx >= .9) | exact
    ctr, cte = [np.load(base / f'features/{s}_vit_cls.npy') for s in ['train', 'test']]
    nz = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    imx = (nz(cte) @ nz(ctr).T).max(1); leak = text_flag | (imx >= 0.98)
    lk['test']['image_sim_ge_0_98'] = int((imx >= .98).sum()); lk['test']['flagged_any'] = int(leak.sum())
    rows2 = [dict(run=k, macro_all=F(y, v), macro_clean=F(y[~leak], v[~leak])) for k, v in preds.items()]
    pd.DataFrame(rows2).round(4).to_csv(pkg / 'results/leakage_clean_vs_all.csv', index=False)
    ana['leakage'] = lk; print('Leakage:', lk)
except Exception as e:
    note(f'leakage check skipped: {e}')

ana['recorded_from_session_output (not recomputed here)'] = dict(
    class_weighting_check={'xlmr_mean_no_weights_C0.1_val_test': [0.362, 0.374], 'xlmr_mean_balanced_C0.001_val_test': [0.388, 0.415],
                           'vit_cls_no_weights_C0.1_val_test': [0.358, 0.348], 'vit_cls_balanced_C0.001_val_test': [0.392, 0.370]},
    confidence_gate={'vs_t1b_refit': [-0.011, -0.030, 0.009], 'vs_xlmr_only': [-0.006, -0.036, 0.023]},
    feature_checks='shapes/finite OK; cached mean vs token max err <0.004; duplicate texts identical features',
    paper_reported={'weighted_f1_task_a': 33.28, 'overview_best_task_a_F1': 34.41, 'overview_metric_unverified': True})
json.dump(ana, open(pkg / 'analysis/analysis_numbers.json', 'w'), indent=2)

# ---------- 6. README + manifest + zip ----------
readme = f"""# IndicSent-M report package (created {env['captured_at']})
Hinglish meme sentiment, Memotion 3 (3-class). Frozen split 5003/996/1001. Primary metric: test macro F1.
## Folders
- splits/            frozen train/val/test CSVs (do NOT regenerate)
- data/              raw Memotion 3 CSVs (train.csv labelled, test.csv unlabelled) and dataset README
- code/original_scripts/   scripts from Drive code/ (text, image, classical baselines)
- code/from_notebooks/     code cells extracted from Colab notebooks that mention IndicSent-M
- notebooks/         copies of those notebooks
- results/           results.jsonl (+ flat csv), *_test_preds.csv, F1_probs.npz, recomputed metrics tables
- analysis/          environment, split stats, bootstrap/complementarity/leakage numbers
- docs/              PROJECT_STATUS.md if it was on Drive
## Caveats
- results.jsonl has stale rows (e.g. majority-class rows labelled MuRIL); prefer metrics_from_predictions.csv.
- Some runs have no saved predictions (ViT fine-tune s44, XLM-R fine-tune s44, MLP seeds, cross-attention text-only/shuffled controls); their metrics are in results.jsonl only.
- TF-IDF refit (t1b_refit) is approximate; the recorded T1b (0.441 test macro F1) is the reference.
- Claude Docs (reports) and the .tex paper are not in Drive; export them separately.
"""
(pkg / 'README_PACKAGE.md').write_text(readme, encoding='utf-8')
man = [dict(path=str(f.relative_to(pkg)), size_kb=round(f.stat().st_size / 1024, 1)) for f in sorted(pkg.rglob('*')) if f.is_file()]
pd.DataFrame(man).to_csv(pkg / 'MANIFEST.csv', index=False)
tot = sum(m['size_kb'] for m in man) / 1024
print(f'\nPackage: {len(man)} files, {tot:.1f} MB at {pkg}')
if MAKE_ZIP and tot < 500: print('Zip:', shutil.make_archive(str(pkg), 'zip', str(pkg)))
if log: print('\nNotes/warnings:', *log, sep='\n  ')
