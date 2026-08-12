# COL780 Assignment 3 – Land-use Classification with CNNs and Vision Transformers

Multiclass land-use classification on Sentinel-2 satellite imagery using ResNet-18,
ResNet-18 + Squeeze-and-Excitation blocks, DeiT-3 Small, and DeiT-3 Small + Dynamic Tanh.

---

## File Structure

```
.
├── utils.py            # Shared dataset, models, losses, training loop, helpers
├── train_t1_1.py       # Task 1.1 – ResNet-18 training
├── test_t1_1.py        # Task 1.1 – ResNet-18 evaluation
├── train_t1_2.py       # Task 1.2 – ResNet-18 + SE training
├── test_t1_2.py        # Task 1.2 – ResNet-18 + SE evaluation
├── train_t2_1.py       # Task 2.1 – DeiT-3 Small training
├── test_t2_1.py        # Task 2.1 – DeiT-3 Small evaluation
├── train_t2_2.py       # Task 2.2 – DeiT-3 Small + DyT training
├── test_t2_2.py        # Task 2.2 – DeiT-3 Small + DyT evaluation
├── bonus_gradcam.py    # Bonus 3.1 – Grad-CAM visualisations
├── bonus_attn.py       # Bonus 3.2 – Attention-map visualisations
├── requirements.txt
└── README.md
```

---

## Setup

**Python 3.9** is required (as per course policy).

```bash
# Create a virtual environment
python3.9 -m venv venv
source venv/bin/activate          # Linux / macOS
# venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Dataset

The dataset directory should look like:

```
A3_Dataset/
├── train.csv
├── validation.csv
├── test.csv
└── <image files referenced in the CSVs>
```

Pass the path to this directory via `--data_root`.  
By default, the scripts look for `<data_root>/train.csv`, `<data_root>/validation.csv`, and `<data_root>/test.csv`.  
You can override each CSV path individually with `--train_csv`, `--val_csv`, `--test_csv`.

---

## Task 1.1 – ResNet-18

### Training

**CrossEntropyLoss (default):**
```bash
python train_t1_1.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t1_1 \
    --loss ce \
    --epochs 10 \
    --lr 1e-4 \
    --batch 32 \
    --workers 4
```

**Focal Loss (ablation):**
```bash
python train_t1_1.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t1_1 \
    --loss focal \
    --focal_alpha 0.5 \
    --focal_gamma 1.4 \
    --epochs 10
```

### Evaluation

```bash
# Evaluate CE checkpoint
python test_t1_1.py \
    --data_root /path/to/A3_Dataset \
    --weights runs/t1_1/t1_1_ce_best.pt \
    --out_dir runs/t1_1 \
    --loss ce

# Evaluate Focal checkpoint
python test_t1_1.py \
    --data_root /path/to/A3_Dataset \
    --weights runs/t1_1/t1_1_focal_best.pt \
    --out_dir runs/t1_1 \
    --loss focal
```

---

## Task 1.2 – ResNet-18 + Squeeze-and-Excitation Blocks

### Training

**CrossEntropyLoss:**
```bash
python train_t1_2.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t1_2 \
    --loss ce \
    --epochs 10 \
    --lr 1e-4 \
    --batch 32
```

**Focal Loss (ablation):**
```bash
python train_t1_2.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t1_2 \
    --loss focal \
    --focal_alpha 0.75 \
    --focal_gamma 2.5
```

### Evaluation

```bash
python test_t1_2.py \
    --data_root /path/to/A3_Dataset \
    --weights runs/t1_2/t1_2_ce_best.pt \
    --out_dir runs/t1_2 \
    --loss ce
```

---

## Task 2.1 – DeiT-3 Small (Fine-tuning)

> **Note:** DeiT-3 uses 384×384 inputs. Keep `--batch` ≤ 32 per GPU to avoid OOM.

### Training

**CrossEntropyLoss:**
```bash
python train_t2_1.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t2_1 \
    --loss ce \
    --epochs 10 \
    --lr 1e-4 \
    --batch 32
```

**Focal Loss (ablation):**
```bash
python train_t2_1.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t2_1 \
    --loss focal \
    --focal_alpha 0.25 \
    --focal_gamma 1.25
```

### Evaluation

```bash
python test_t2_1.py \
    --data_root /path/to/A3_Dataset \
    --weights runs/t2_1/t2_1_ce_best.pt \
    --out_dir runs/t2_1 \
    --loss ce
```

---

## Task 2.2 – DeiT-3 Small + Dynamic Tanh (DyT)

All LayerNorm layers in DeiT-3 are replaced with `DynamicTanh(x) = tanh(α·x)`
where `α` is a learnable per-channel parameter.

### Training

**CrossEntropyLoss:**
```bash
python train_t2_2.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t2_2 \
    --loss ce \
    --epochs 10 \
    --lr 1e-4 \
    --batch 32
```

**Focal Loss (ablation):**
```bash
python train_t2_2.py \
    --data_root /path/to/A3_Dataset \
    --out_dir runs/t2_2 \
    --loss focal \
    --focal_alpha 0.6 \
    --focal_gamma 1.4
```

### Evaluation

```bash
python test_t2_2.py \
    --data_root /path/to/A3_Dataset \
    --weights runs/t2_2/t2_2_ce_best.pt \
    --out_dir runs/t2_2 \
    --loss ce
```

---

## Bonus 3.1 – Grad-CAM Visualisations

Produces a 2×5 grid of Grad-CAM overlays (one column per class) for both
Task 1.1 and Task 1.2 models.

```bash
python bonus_gradcam.py \
    --data_root /path/to/A3_Dataset \
    --weights_t1_1 runs/t1_1/t1_1_ce_best.pt \
    --weights_t1_2 runs/t1_2/t1_2_ce_best.pt \
    --out_dir runs/bonus
```

Output files:
- `runs/bonus/gradcam_t1_1_all_classes.png`
- `runs/bonus/gradcam_t1_2_all_classes.png`

---

## Bonus 3.2 – Attention Map Visualisations

Extracts [CLS]-token attention from the last Transformer block of the Task 2.1
DeiT-3 model and overlays it on the original image.

```bash
python bonus_attn.py \
    --data_root /path/to/A3_Dataset \
    --weights_t2_1 runs/t2_1/t2_1_ce_best.pt \
    --out_dir runs/bonus
```

Output file:
- `runs/bonus/attn_t2_1_all_classes.png`

---

## All Argument Reference

| Argument | Applies to | Default | Description |
|---|---|---|---|
| `--data_root` | all | *(required)* | Root directory of A3_Dataset |
| `--train_csv` | train scripts | `<data_root>/train.csv` | Override train CSV path |
| `--val_csv` | train scripts | `<data_root>/validation.csv` | Override validation CSV path |
| `--test_csv` | all | `<data_root>/test.csv` | Override test CSV path |
| `--out_dir` | all | task-specific | Output directory for checkpoints, logs, images |
| `--weights` | test scripts | *(required)* | Path to checkpoint `.pt` file |
| `--epochs` | train scripts | `10` | Number of training epochs |
| `--batch` | all | `32` | Batch size per GPU |
| `--lr` | train scripts | `1e-4` | Adam learning rate |
| `--workers` | all | `4` | DataLoader worker processes |
| `--seed` | train scripts | `0` | Random seed for reproducibility |
| `--loss` | train/test scripts | `ce` | `ce` for CrossEntropy, `focal` for Focal Loss |
| `--focal_alpha` | train scripts | task-specific | Focal Loss α parameter |
| `--focal_gamma` | train scripts | task-specific | Focal Loss γ parameter |
| `--weights_t1_1` | bonus_gradcam | *(required)* | Task 1.1 checkpoint |
| `--weights_t1_2` | bonus_gradcam | *(required)* | Task 1.2 checkpoint |
| `--weights_t2_1` | bonus_attn | *(required)* | Task 2.1 checkpoint |

---

## Output Files

Each training run saves the following to `--out_dir`:

| File | Description |
|---|---|
| `t*_*_<loss>_best.pt` | Best model checkpoint (by val AUC) |
| `t*_*_<loss>_results.json` | Train/val/test metrics for the run |
| `t*_*_<loss>_before.png` | 2×3 prediction grid before training |
| `t*_*_<loss>_after.png` | 2×3 prediction grid after training |
| `t*_*_<loss>_test_preds.png` | 2×3 prediction grid from test script |

---

## Notes

- The best checkpoint is selected by **highest macro ROC-AUC on the validation set** (early stopping).
- All metrics (macro F1, accuracy, macro AUC) are computed with `sklearn` using `multiclass='ovr'` and `average='macro'` for AUC.
- Multi-GPU training via `nn.DataParallel` is enabled automatically when more than one GPU is detected.
- Model weights larger than 25 MB should be uploaded to a file-sharing service before submission.
