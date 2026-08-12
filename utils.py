"""
utils.py  –  Shared utilities for COL780 Assignment 3.
Covers: dataset, transforms, losses, models, training loop, evaluation,
        checkpoint helpers, and visualisation.
"""

import copy
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ── Label map ─────────────────────────────────────────────────────────────────
LABEL_MAP = {
    0: "AnnualCrop",
    1: "Forest",
    2: "HerbVeg",
    3: "Highway",
    4: "Industrial",
    5: "Pasture",
    6: "PermCrop",
    7: "Residential",
    8: "River",
    9: "SeaLake",
}

NUM_CLASSES = len(LABEL_MAP)


# ── Dataset ───────────────────────────────────────────────────────────────────
class CropData(Dataset):
    """Loads RGB satellite chips from a CSV that has 'Filename' and 'Label' columns."""

    def __init__(self, img_dir: str, csv_path: str, img_size: int = 224):
        self.img_dir = img_dir
        self.df = pd.read_csv(csv_path)
        self.transform = _compose_transform(img_size)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = cv2.imread(os.path.join(self.img_dir, row["Filename"]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return self.transform(img), torch.tensor(row["Label"]).long()


# ── Transforms ────────────────────────────────────────────────────────────────
def _compose_transform(size: int):
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


# ── DataLoader helpers ────────────────────────────────────────────────────────
def build_loaders(img_dir, train_csv, val_csv, test_csv, batch, workers, img_size):
    """Return (train_loader, val_loader, test_loader)."""
    kw = dict(num_workers=workers, pin_memory=True)

    def _dl(csv, shuffle):
        ds = CropData(img_dir, csv, img_size)
        return DataLoader(ds, batch_size=batch, shuffle=shuffle, **kw)

    return _dl(train_csv, True), _dl(val_csv, False), _dl(test_csv, False)


def build_single_loader(img_dir, csv_path, batch, workers, img_size, shuffle=False):
    ds = CropData(img_dir, csv_path, img_size)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle,
                      num_workers=workers, pin_memory=True)


# ── Losses ────────────────────────────────────────────────────────────────────
class FocalLoss(nn.Module):
    """Multi-class Focal Loss: L = -alpha * (1-p_t)^gamma * log(p_t)."""

    def __init__(self, alpha: float = 0.5, gamma: float = 1.5):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        lp = F.log_softmax(logits, dim=1)
        p = torch.exp(lp)
        pt = p.gather(1, targets.view(-1, 1)).squeeze(1)
        lpt = lp.gather(1, targets.view(-1, 1)).squeeze(1)
        return (-self.alpha * (1.0 - pt).pow(self.gamma) * lpt).mean()


def select_loss(loss_name: str, alpha: float = 0.5, gamma: float = 1.5) -> nn.Module:
    if loss_name == "focal":
        return FocalLoss(alpha=alpha, gamma=gamma)
    return nn.CrossEntropyLoss()


# ── SE Block ──────────────────────────────────────────────────────────────────
class SEBlock(nn.Module):
    """Squeeze-and-Excitation block (channel-wise attention)."""

    def __init__(self, channels: int, r: int = 16):
        super().__init__()
        sq = max(1, channels // r)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, sq, bias=False)
        self.fc2 = nn.Linear(sq, channels, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.shape
        g = self.pool(x).view(b, c)
        g = self.relu(self.fc1(g))
        g = self.sigmoid(self.fc2(g)).view(b, c, 1, 1)
        return (x * g).contiguous()


# ── CNN models ────────────────────────────────────────────────────────────────
def create_resnet18(num_classes: int = NUM_CLASSES):
    """Pretrained ResNet-18 with a replaced FC head."""
    from torchvision.models import ResNet18_Weights, resnet18

    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


class ResNet18SE(nn.Module):
    """ResNet-18 backbone with SE blocks after each residual stage."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        bb = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.conv1 = bb.conv1
        self.bn1 = bb.bn1
        self.relu = bb.relu
        self.maxpool = bb.maxpool
        self.layer1 = bb.layer1
        self.layer2 = bb.layer2
        self.layer3 = bb.layer3
        self.layer4 = bb.layer4
        self.avgpool = bb.avgpool
        self.fc = nn.Linear(bb.fc.in_features, num_classes)
        # SE blocks for channels 64 / 128 / 256 / 512
        self.se1 = SEBlock(64)
        self.se2 = SEBlock(128)
        self.se3 = SEBlock(256)
        self.se4 = SEBlock(512)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.se1(self.layer1(x))
        x = self.se2(self.layer2(x))
        x = self.se3(self.layer3(x))
        x = self.se4(self.layer4(x))
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def create_cnn(kind: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """Factory: kind='plain' → ResNet-18, kind='se' → ResNet-18+SE."""
    if kind == "se":
        return ResNet18SE(num_classes)
    return create_resnet18(num_classes)


# ── Vision Transformer models ─────────────────────────────────────────────────
class DynamicTanh(nn.Module):
    """Replaces LayerNorm: DyT(x) = tanh(alpha * x) with learnable alpha."""

    def __init__(self, normalized_shape, init_alpha: float = 0.5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.alpha = nn.Parameter(torch.full(tuple(normalized_shape), init_alpha))

    def forward(self, x):
        return torch.tanh(self.alpha * x)


def replace_layernorms(module: nn.Module) -> None:
    """Recursively swap every nn.LayerNorm in *module* with DynamicTanh in-place."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, DynamicTanh(child.normalized_shape))
        else:
            replace_layernorms(child)


def create_transformer(kind: str, num_classes: int = NUM_CLASSES) -> nn.Module:
    """
    Factory for ViT models.
    kind='plain' → DeiT-3 Small (standard LayerNorm)
    kind='dyt'   → DeiT-3 Small with LayerNorm replaced by DynamicTanh
    """
    import timm

    m = timm.create_model(
        "deit3_small_patch16_384.fb_in1k", pretrained=True, num_classes=num_classes
    )
    if kind == "dyt":
        replace_layernorms(m)
    return m


# ── Multi-GPU helpers ─────────────────────────────────────────────────────────
def wrap_multi_gpu(model: nn.Module) -> nn.Module:
    if torch.cuda.device_count() > 1:
        print(f"  → Using DataParallel across {torch.cuda.device_count()} GPUs")
        return nn.DataParallel(model)
    return model


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


# ── Device / seed ─────────────────────────────────────────────────────────────
def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sync_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(loader, model, device) -> dict:
    """Return dict with macro_f1, acc, macro_auc."""
    model.eval()
    truths, probs_list, preds = [], [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        p = torch.softmax(model(images), dim=1)
        truths.append(targets.numpy())
        probs_list.append(p.cpu().numpy())
        preds.append(p.argmax(1).cpu().numpy())
    y = np.concatenate(truths)
    prob = np.concatenate(probs_list)
    pred = np.concatenate(preds)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "acc": float(accuracy_score(y, pred)),
        "macro_auc": float(
            roc_auc_score(y, prob, multi_class="ovr", average="macro")
        ),
    }


# ── Training loop ─────────────────────────────────────────────────────────────
def train_model(train_loader, val_loader, model, loss_fn, optimizer,
                test_loader, epochs, device, verbose=True) -> dict:
    """
    Train for *epochs* epochs.  Early-stopping criterion: best val macro_auc.
    Returns dict with best_epoch, val_metrics, test_metrics.
    """
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    best_auc, best_state, best_epoch, best_val = -1.0, None, -1, None

    for ep in range(1, epochs + 1):
        model.train()
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = loss_fn(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_m = evaluate(val_loader, model, device)
        if verbose:
            print(
                f"[ep {ep}/{epochs}] val acc={val_m['acc']:.4f} "
                f"f1={val_m['macro_f1']:.4f} auc={val_m['macro_auc']:.4f}"
            )

        if val_m["macro_auc"] > best_auc:
            best_auc = val_m["macro_auc"]
            best_epoch = ep
            best_val = val_m
            best_state = copy.deepcopy(unwrap(model).state_dict())

    unwrap(model).load_state_dict(best_state)
    test_m = evaluate(test_loader, model, device)
    if verbose:
        print(
            f"[best ep {best_epoch}] test acc={test_m['acc']:.4f} "
            f"f1={test_m['macro_f1']:.4f} auc={test_m['macro_auc']:.4f}"
        )
    return {"best_epoch": best_epoch, "val_metrics": best_val, "test_metrics": test_m}


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(path, model, optimizer, extra: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"net": unwrap(model).state_dict(), "opt": optimizer.state_dict(), "extra": extra},
        path,
    )


def load_checkpoint(path, model, map_loc="cpu") -> dict:
    ckpt = torch.load(path, map_location=map_loc)
    unwrap(model).load_state_dict(ckpt["net"], strict=True)
    return ckpt


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# ── Visualisation helper ──────────────────────────────────────────────────────
_MEAN = np.array([0.485, 0.456, 0.406])
_STD = np.array([0.229, 0.224, 0.225])


@torch.no_grad()
def save_prediction_grid(model, loader, device, save_path: str, title: str = "") -> None:
    """Save a 2×3 grid of test predictions with GT and predicted labels."""
    model.eval()
    imgs, tgts = next(iter(loader))
    n = min(6, imgs.size(0))
    preds = model(imgs[:n].to(device)).argmax(1).cpu()
    tiles = []
    for i in range(n):
        img = np.clip((imgs[i].numpy().transpose(1, 2, 0) * _STD + _MEAN) * 255, 0, 255).astype(
            np.uint8
        )
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"GT:{LABEL_MAP.get(tgts[i].item(), '?')}", (3, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        cv2.putText(img, f"PR:{LABEL_MAP.get(preds[i].item(), '?')}", (3, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        tiles.append(img)
    while len(tiles) < 6:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), grid)
    print(f"Saved: {save_path}  ({title})")
