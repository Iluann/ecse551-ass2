# ECSE 551 Assignment 2 (RIVAL10 image classification)

```
data/
  fall-2026-ecse-551-task-1/   Kaggle dataset (git-ignored, see "Data" below)
  split.csv                    shared 70/15/15 train/val/test split (stratified, seed 0); ALL models use it
notebooks/
  cnn.ipynb                    Task 1(a), step 1: small 3-layer CNN at 64x64, one change at a time (85.5 % val)
  cnn_deep.ipynb               Task 1(a), final CNN: 5 blocks of 2 convolutions at 224x224, same method, parts e and g
  vit.ipynb                    Task 1(b): ViT with convolutional stem, parts e and g
  compare.ipynb                Task 1(f): CNN vs ViT on the same test images (contingency table, McNemar test)
  task2.ipynb                  Task 2: frozen DINOv2 / SigLIP2 / ConvNeXt features, linear probes, ensemble
outputs/
  weights/                     final weights (cnn.pth, cnn_deep.pth, vit.pt, task2.pth)
  preds/                       predictions on our own test split, read by compare.ipynb
  submissions/                 Kaggle CSVs, format id,label_name (00042.png -> 42)
  ablation*.json               finished training runs of the CNN experiments (a rerun skips them)
  colab_run1/                  ViT hyperparameter search results
  features/                    Task 2 feature cache (git-ignored)
report/main.tex                IEEE report (compile on Overleaf), figures in report/figures/
```

Notebooks run from `notebooks/`, so every path in them starts with `../`. On Colab, put the Kaggle zip and `data/split.csv` in `MyDrive/ecse551/`: the first cell of each notebook mounts Drive, unzips the data and saves `outputs/` to Drive. The final submission is merged into one notebook at the end.

## Setup (Mac, Apple GPU)

```bash
uv venv .venv && uv pip install --python .venv torch numpy pandas pillow matplotlib scikit-learn ipykernel seaborn transformers torchvision
```
Pick `.venv` as the notebook kernel. (`requirements.txt` is the Linux/CUDA environment.)

## Data

Download the competition zip (Kaggle → Data → Download All) and unzip it into `data/fall-2026-ecse-551-task-1/` (git-ignored):

```
fall-2026-ecse-551-task-1/
  train.csv  test.csv  sample_submission.csv
  archive/RIVAL10_Kaggle/train/ordinary/            images (224×224) + *_merged_mask.JPEG object masks
  archive/RIVAL10_Kaggle/test/test_images|test_masks/
```

Label encoding (shared by all notebooks): truck 0, frog 1, cat 2, plane 3, bird 4, car 5, equine 6, ship 7, deer 8, dog 9.
