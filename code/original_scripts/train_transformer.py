"""T2/T3: fine-tune MuRIL or XLM-R.
Usage: python train_transformer.py --splits PATH/splits --out PATH/results --model google/muril-base-cased --lr 2e-5 --seed 42
"""
import argparse, os, json, shutil
import numpy as np, pandas as pd, torch
from datasets import Dataset
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, set_seed)
from transformers.trainer_utils import get_last_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument('--splits', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--model', default='google/muril-base-cased')
ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--maxlen', type=int, default=64); ap.add_argument('--epochs', type=int, default=5)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--grad_accum', type=int, default=1)
ap.add_argument('--freeze_embeddings', action='store_true', help='freeze word embeddings (saves ~1.5GB on 4GB GPUs)')
ap.add_argument('--ckpt_dir', default=None, help='default: <out>/ckpt/<tag> on Drive so runs survive disconnects')
a = ap.parse_args(); set_seed(a.seed)
tag = f"{a.model.split('/')[-1]}_lr{a.lr}_s{a.seed}" + f'_ml{a.maxlen}_ep{a.epochs}' + ('_fe' if a.freeze_embeddings else '')
os.makedirs(a.out, exist_ok=True)
preds_path = f'{a.out}/{tag}_test_preds.csv'
if os.path.exists(preds_path):                      # finished earlier -> skip
    print(f'SKIP: {tag} already done ({preds_path})'); raise SystemExit(0)
ckpt_dir = a.ckpt_dir or f'{a.out}/ckpt/{tag}'

tr, va, te = [pd.read_csv(f'{a.splits}/{s}.csv').fillna({'text': ''}) for s in ['train', 'val', 'test']]
tok = AutoTokenizer.from_pretrained(a.model)
lens = [len(x) for x in tok(tr.text.tolist())['input_ids']]
print('token length p50/p95/p99/max:', np.percentile(lens, [50, 95, 99]).round(1), max(lens), '| maxlen =', a.maxlen)

def enc(df):
    ds = Dataset.from_pandas(df[['text', 'label']].reset_index(drop=True))
    return ds.map(lambda b: tok(b['text'], truncation=True, max_length=a.maxlen), batched=True, remove_columns=['text'])
dtr, dva, dte = enc(tr), enc(va), enc(te)

counts = np.bincount(tr.label, minlength=3)
weights = torch.tensor(len(tr) / (3 * counts), dtype=torch.float)

class WTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        y = inputs.pop('labels'); out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits, y, weight=weights.to(out.logits.device))
        return (loss, out) if return_outputs else loss

def metrics(p):
    pr = p.predictions.argmax(-1)
    return dict(macro_f1=f1_score(p.label_ids, pr, average='macro'),
                weighted_f1=f1_score(p.label_ids, pr, average='weighted'),
                acc=accuracy_score(p.label_ids, pr))

steps_per_epoch = -(-len(tr) // (a.bs * a.grad_accum))
warmup = int(0.1 * steps_per_epoch * a.epochs)   # 10% warmup, version-proof
kw = dict(output_dir=ckpt_dir, learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_accum,
          per_device_eval_batch_size=64, num_train_epochs=a.epochs, warmup_steps=warmup, weight_decay=0.01,
          max_grad_norm=1.0, save_strategy='epoch', load_best_model_at_end=True,
          metric_for_best_model='macro_f1', save_total_limit=2, disable_tqdm=True, logging_strategy='epoch', fp16=torch.cuda.is_available(),
          seed=a.seed, report_to='none')
import inspect
ev_key = 'eval_strategy' if 'eval_strategy' in inspect.signature(TrainingArguments.__init__).parameters else 'evaluation_strategy'
args = TrainingArguments(**{ev_key: 'epoch'}, **kw)

model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3)
if a.freeze_embeddings:
    for n, p in model.named_parameters():
        if 'embeddings.word_embeddings' in n:
            p.requires_grad = False
print('trainable params (M):', round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 1))
trainer = WTrainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva,
                   data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
last = get_last_checkpoint(ckpt_dir) if os.path.isdir(ckpt_dir) else None
print('RESUMING from', last) if last else print('starting fresh')
trainer.train(resume_from_checkpoint=last)
val_best = max(h['eval_macro_f1'] for h in trainer.state.log_history if 'eval_macro_f1' in h)
pred = trainer.predict(dte).predictions.argmax(-1)
res = dict(model=a.model, freeze_embeddings=a.freeze_embeddings, lr=a.lr, seed=a.seed, maxlen=a.maxlen, epochs=a.epochs, bs=a.bs * a.grad_accum, val_macro_f1=val_best,
           test_acc=accuracy_score(te.label, pred),
           test_macro_f1=f1_score(te.label, pred, average='macro'),
           test_weighted_f1=f1_score(te.label, pred, average='weighted'))
print(json.dumps(res, indent=1))
print(classification_report(te.label, pred, target_names=['neg', 'neu', 'pos'], digits=3))
print(confusion_matrix(te.label, pred))
with open(f'{a.out}/results.jsonl', 'a') as f: f.write(json.dumps(res) + '\n')
pd.DataFrame({'idx': te.idx, 'label': te.label, 'pred': pred}).to_csv(preds_path, index=False)  # written last = "done" marker
shutil.rmtree(ckpt_dir, ignore_errors=True)         # free ~6GB of Drive
