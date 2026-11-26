# IndicSent-M: image-text fusion for Hinglish meme sentiment
Memotion 3 (Task A, 3-class sentiment), frozen split 5,003 / 996 / 1,001, macro F1 as the main metric.

**Result:** the best multimodal model (frozen XLM-R + ViT-B/16, concatenated, logistic regression) scores 0.412 test macro F1
(weighted F1 41.3%). Text-only models score 0.419 to 0.441 and the image-only best is 0.376, so the image added no detectable gain.
The original paper's 33.28% weighted F1 is on a different test set, so the numbers are indicative only.

## Contents
- `code/`: original scripts and code extracted from the Colab notebooks
- `notebooks/`: the Colab notebooks
- `results/`, `analysis/`: logged runs, recomputed metrics, bootstrap, leakage and complementarity numbers
- `splits_ids.csv`: which meme index is in train / val / test
- `demo/`: trained model weights (`concat_lr_model.npz`); the Gradio app is `app.py`

## Data
The Memotion 3 data is not included. Get it from the original authors and put `train.csv` and the images under `data/`.
Rebuild the splits from `splits_ids.csv` (the `idx` column is the row number in `train.csv`).
