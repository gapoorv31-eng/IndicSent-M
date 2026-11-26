# Extracted from notebook: Image-Only.ipynb

# %% ===== cell 0 =====
from google.colab import drive
drive.mount('/content/drive')

import os, subprocess
base = '/content/drive/MyDrive/IndicSent-M'
print(subprocess.run('nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv', shell=True, capture_output=True, text=True).stdout or 'NO GPU')
print(os.listdir(f'{base}/Dataset/memotion3'))
print(os.listdir(f'{base}/splits'), os.listdir(f'{base}/code'))

# %% ===== cell 1 =====
import os, subprocess, glob
base = '/content/drive/MyDrive/IndicSent-M'
# !pip install -q timm
# !mkdir -p /content/train_images
# !unzip -q -o {base}/Dataset/memotion3/trainImages.zip -d /content/train_images
n = sum(1 for r,_,fs in os.walk('/content/train_images') for f in fs if f.lower().endswith('.jpg') and f[:-4].isdigit())
print('numeric .jpg count:', n, '(expect 7000)')
print('train_image.py on Drive:', os.path.exists(f'{base}/code/train_image.py'))

# %% ===== cell 2 =====
import os, timm
base = '/content/drive/MyDrive/IndicSent-M'
print('script on Drive:', os.path.exists(f'{base}/code/train_image.py'))
timm.create_model('resnet50', pretrained=True, num_classes=3); print('resnet50 weights OK')

# %% ===== cell 3 =====
# !python {base}/code/train_image.py --splits {base}/splits --out {base}/results --img_root /content/train_images --arch resnet50 --mode linear_probe --seed 42

# %% ===== cell 4 =====
# !python {base}/code/train_image.py --splits {base}/splits --out {base}/results --img_root /content/train_images --arch resnet50 --mode finetune --seed 42

# %% ===== cell 5 =====
# !python {base}/code/train_image.py --splits {base}/splits --out {base}/results --img_root /content/train_images --arch vit_base_patch16_224 --mode linear_probe --seed 42

# %% ===== cell 6 =====
# !python {base}/code/train_image.py --splits {base}/splits --out {base}/results --img_root /content/train_images --arch vit_base_patch16_224 --mode finetune --seed 42

# %% ===== cell 7 =====
for arch in ['resnet50', 'vit_base_patch16_224']:
    for seed in [43, 44]:
#         !python {base}/code/train_image.py --splits {base}/splits --out {base}/results --img_root /content/train_images --arch {arch} --mode linear_probe --seed {seed} 2>&1 | tail -n 22

# %% ===== cell 8 =====
for arch in ['resnet50', 'vit_base_patch16_224']:
    for seed in [43, 44]:
#         !python {base}/code/train_image.py --splits {base}/splits --out {base}/results --img_root /content/train_images --arch {arch} --mode finetune --seed {seed} 2>&1 | tail -n 22

# %% ===== cell 9 =====
import pandas as pd, json
base = '/content/drive/MyDrive/IndicSent-M'
rows = [json.loads(l) for l in open(f'{base}/results/results.jsonl') if '"kind": "image"' in l]
df = pd.DataFrame(rows).drop_duplicates('model')
g = df.groupby(['arch', 'mode']).agg(n=('seed', 'count'), seeds=('seed', lambda s: sorted(s)),
    val_mean=('val_macro_f1', 'mean'), test_mean=('test_macro_f1', 'mean'), test_sd=('test_macro_f1', 'std')).round(3)
print(g.to_string())
print(df[['model', 'val_macro_f1', 'test_macro_f1', 'test_acc']].round(4).sort_values('model').to_string(index=False))

# %% ===== cell 10 =====
for seed in [43, 44]:
#     !python {base}/code/train_transformer.py --splits {base}/splits --out {base}/results --model xlm-roberta-base --lr 5e-6 --maxlen 128 --epochs 8 --seed {seed} 2>&1 | tail -n 25

# %% ===== cell 11 =====

