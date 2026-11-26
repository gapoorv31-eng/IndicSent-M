# Extracted from notebook: text-only-model.ipynb

# %% ===== cell 0 =====
from google.colab import drive; drive.mount('/content/drive')

# %% ===== cell 1 =====
import os, glob
R="/content/drive/MyDrive/IndicSent-M/results"
print("results folder exists:", os.path.isdir(R))
print(sorted(os.path.basename(f) for f in glob.glob(f"{R}/*_test_preds.csv")))

# %% ===== cell 2 =====
# !find "/content/drive/MyDrive/IndicSent-M/Dataset/memotion3" -name "*.csv"

# %% ===== cell 3 =====
# %cd /content/drive/MyDrive/IndicSent-M/code

# %% ===== cell 4 =====
# !python prep_data.py --csv "/content/drive/MyDrive/IndicSent-M/Dataset/memotion3/train.csv" --out "/content/drive/MyDrive/IndicSent-M/splits"

# %% ===== cell 5 =====
# !python text_baselines.py --splits "/content/drive/MyDrive/IndicSent-M/splits" --out "/content/drive/MyDrive/IndicSent-M/results"

# %% ===== cell 6 =====
# %cd /content/drive/MyDrive/IndicSent-M/code
# !pip install -q transformers datasets accelerate

# %% ===== cell 7 =====
S="/content/drive/MyDrive/IndicSent-M/splits"; R="/content/drive/MyDrive/IndicSent-M/results"
# !python train_transformer.py --splits $S --out $R --model google/muril-base-cased --lr 2e-5 --seed 42 --maxlen 128

# %% ===== cell 8 =====
S="/content/drive/MyDrive/IndicSent-M/splits"; R="/content/drive/MyDrive/IndicSent-M/results"
for lr in ["1e-5","2e-5","3e-5"]:
#     !python train_transformer.py --splits $S --out $R --model google/muril-base-cased --lr $lr --seed 42

# %% ===== cell 9 =====
import pandas as pd
r = pd.read_json(f"{R}/results.jsonl", lines=True)
print(r[["model","lr","seed","val_macro_f1","test_macro_f1","test_acc"]].sort_values("val_macro_f1", ascending=False))

# %% ===== cell 10 =====
import pandas as pd
r = pd.read_json(f"{R}/results.jsonl", lines=True)
print(r[["model","lr","seed","val_macro_f1","test_macro_f1","test_acc"]].sort_values("val_macro_f1", ascending=False))

# %% ===== cell 11 =====
r = pd.read_json(f"{R}/results.jsonl", lines=True)
print(r.groupby(["model","lr"])[["val_macro_f1","test_macro_f1","test_weighted_f1","test_acc"]].agg(["mean","std"]).round(4))

# %% ===== cell 12 =====


# %% ===== cell 13 =====
S="/content/drive/MyDrive/IndicSent-M/splits"; R="/content/drive/MyDrive/IndicSent-M/results"
for lr in ["5e-6","1e-5"]:
#     !python train_transformer.py --splits $S --out $R --model google/muril-base-cased --lr $lr --seed 42 --maxlen 128 --epochs 8

# %% ===== cell 14 =====
# !python embed_lr.py --splits $S --out $R --model google/muril-base-cased --maxlen 128
# !python embed_lr.py --splits $S --out $R --model xlm-roberta-base --maxlen 128

# %% ===== cell 15 =====
for seed in [43, 44]:
#     !python train_transformer.py --splits $S --out $R --model google/muril-base-cased --lr 5e-6 --seed $seed --maxlen 128 --epochs 8

# %% ===== cell 16 =====
# !python train_transformer.py --splits $S --out $R --model xlm-roberta-base --lr 5e-6 --seed 42 --maxlen 128 --epochs 8

# %% ===== cell 17 =====
# !python compare_models.py --results $R --ref T1_tfidf

# %% ===== cell 18 =====
import os, glob, shutil
R="/content/drive/MyDrive/IndicSent-M/results"
os.makedirs(f"{R}/archive", exist_ok=True)
for f in glob.glob(f"{R}/muril-base-cased_lr*_test_preds.csv"):
    if "_ml" not in os.path.basename(f):
        shutil.move(f, f"{R}/archive/"); print("archived", os.path.basename(f))
if os.path.exists(f"{R}/results.jsonl"):
    shutil.copy(f"{R}/results.jsonl", f"{R}/archive/results_old_mixed.jsonl")

# %% ===== cell 19 =====
# %cd /content/drive/MyDrive/IndicSent-M/code
S="/content/drive/MyDrive/IndicSent-M/splits"; R="/content/drive/MyDrive/IndicSent-M/results"
# !python compare_models.py --results $R --ref T1_tfidf

# %% ===== cell 20 =====
# %cd /content/drive/MyDrive/IndicSent-M/code
# !pip install -q transformers datasets accelerate sentencepiece
S="/content/drive/MyDrive/IndicSent-M/splits"; R="/content/drive/MyDrive/IndicSent-M/results"
for seed in [43, 44]:
#     !python train_transformer.py --splits $S --out $R --model xlm-roberta-base --lr 5e-6 --seed $seed --maxlen 128 --epochs 8

# %% ===== cell 21 =====
# %cd /content/drive/MyDrive/IndicSent-M/code
S="/content/drive/MyDrive/IndicSent-M/splits"; R="/content/drive/MyDrive/IndicSent-M/results"
# !python classical_sweep.py --splits $S --out $R
# !python compare_models.py --results $R --ref T1_tfidf

# %% ===== cell 22 =====

