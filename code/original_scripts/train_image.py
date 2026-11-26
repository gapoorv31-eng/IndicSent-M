"""Image-only baselines (ResNet50 / ViT-B/16) with Drive checkpoints, auto-resume, skip-if-done.
Usage: python train_image.py --splits S --out R --img_root /content/train_images --arch resnet50 --mode finetune --seed 42
"""
import argparse, os, json, shutil
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

ap = argparse.ArgumentParser()
ap.add_argument('--splits', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--img_root', required=True)
ap.add_argument('--arch', default='resnet50', help='resnet50 | vit_base_patch16_224')
ap.add_argument('--mode', default='finetune', choices=['linear_probe', 'finetune'])
ap.add_argument('--seed', type=int, default=42); ap.add_argument('--bs', type=int, default=32)
ap.add_argument('--epochs', type=int, default=0); ap.add_argument('--lr', type=float, default=0)
ap.add_argument('--save_every', type=int, default=3)
a = ap.parse_args()
tag = f'img_{a.arch}_{a.mode}_s{a.seed}'
os.makedirs(a.out, exist_ok=True)
preds_path = f'{a.out}/{tag}_test_preds.csv'
if os.path.exists(preds_path):
    print(f'SKIP: {tag} already done'); raise SystemExit(0)
probe = a.mode == 'linear_probe'
epochs = a.epochs or (10 if probe else 15)
lr = a.lr or (1e-3 if probe else (1e-4 if a.arch == 'resnet50' else 2e-5))
ckpt_dir = f'{a.out}/ckpt/{tag}'; ckpt_path = f'{ckpt_dir}/state.pt'
torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'; amp = dev == 'cuda'

index = {}
for root, _, files in os.walk(a.img_root):
    for f in files:
        s, e = os.path.splitext(f)
        if e.lower() == '.jpg' and s.isdigit(): index[int(s)] = os.path.join(root, f)
tr, va, te = [pd.read_csv(f'{a.splits}/{s}.csv') for s in ['train', 'val', 'test']]
missing = [i for d in (tr, va, te) for i in d.idx if int(i) not in index]
assert not missing, f'{len(missing)} images missing under {a.img_root} (unzip the TRAIN image zip only)'

model = timm.create_model(a.arch, pretrained=True, num_classes=3).to(dev)
cfg = timm.data.resolve_data_config({}, model=model); norm = T.Normalize(cfg['mean'], cfg['std'])
for p in model.parameters(): p.requires_grad = not probe
if probe:
    for p in model.get_classifier().parameters(): p.requires_grad = True
train_tf = T.Compose([T.Resize((224, 224)), T.RandomResizedCrop(224, scale=(0.8, 1.0)),
                      T.ColorJitter(0.1, 0.1, 0.1), T.ToTensor(), norm])   # no flips: would mirror printed text
eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])

class Memes(Dataset):
    def __init__(self, df, tf): self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(index[int(r.idx)]).convert('RGB')), int(r.label)
mk = lambda d, tf, sh: DataLoader(Memes(d, tf), batch_size=a.bs if sh else 64, shuffle=sh, num_workers=2, pin_memory=amp)
L = dict(train=mk(tr, train_tf, True), val=mk(va, eval_tf, False), test=mk(te, eval_tf, False))

w = torch.tensor(len(tr) / (3 * np.bincount(tr.label, minlength=3)), dtype=torch.float).to(dev)
loss_fn = torch.nn.CrossEntropyLoss(weight=w)
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(L['train']), pct_start=0.1)
try: scaler = torch.amp.GradScaler(dev, enabled=amp)
except TypeError: scaler = torch.cuda.amp.GradScaler(enabled=amp)

@torch.no_grad()
def evaluate(name):
    model.eval(); ys, ps = [], []
    for x, y in L[name]:
        ps += model(x.to(dev)).argmax(-1).cpu().tolist(); ys += y.tolist()
    ys, ps = np.array(ys), np.array(ps)
    return f1_score(ys, ps, average='macro'), f1_score(ys, ps, average='weighted'), accuracy_score(ys, ps), ps

start, best_f1, best_state = 0, -1.0, None
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
    scaler.load_state_dict(ck['scaler']); start, best_f1, best_state = ck['epoch'] + 1, ck['best_f1'], ck['best_state']
    print(f'RESUMING {tag} from epoch {start}')
else: print(f'starting fresh: {tag} | lr={lr} epochs={epochs}')

for ep in range(start, epochs):
    model.train()
    for x, y in L['train']:
        x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev, enabled=amp): loss = loss_fn(model(x), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
    mf1, wf1, acc, _ = evaluate('val')
    print(f'epoch {ep+1}/{epochs} val macro_f1={mf1:.4f} weighted_f1={wf1:.4f} acc={acc:.4f}', flush=True)
    if mf1 > best_f1: best_f1, best_state = mf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if (ep + 1) % a.save_every == 0 and ep + 1 < epochs:
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(dict(epoch=ep, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), best_f1=best_f1, best_state=best_state), ckpt_path + '.tmp')
        os.replace(ckpt_path + '.tmp', ckpt_path)

model.load_state_dict(best_state)
tm, tw, ta, pred = evaluate('test')
res = dict(model=tag, kind='image', arch=a.arch, mode=a.mode, lr=lr, epochs=epochs, seed=a.seed,
           val_macro_f1=best_f1, test_acc=ta, test_macro_f1=tm, test_weighted_f1=tw)
print(json.dumps(res, indent=1))
print(classification_report(te.label, pred, target_names=['neg', 'neu', 'pos'], digits=3, zero_division=0))
print(confusion_matrix(te.label, pred))
with open(f'{a.out}/results.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')
pd.DataFrame({'idx': te.idx, 'label': te.label, 'pred': pred}).to_csv(preds_path, index=False)  # done marker
shutil.rmtree(ckpt_dir, ignore_errors=True)
