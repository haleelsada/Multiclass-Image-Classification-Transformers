"""
bonus_attn.py  –  Bonus 3.2: Attention-map visualisations for Task 2.1 (DeiT-3 Small).

Extracts [CLS]-token attention from the last Transformer block, averages across
heads, overlays on the original image using the Viridis colormap.

Saves: <out_dir>/attn_t2_1_all_classes.png

Example:
    python bonus_attn.py \
        --data_root /path/to/A3_Dataset \
        --weights_t2_1 runs/t2_1/t2_1_ce_best.pt \
        --out_dir runs/bonus
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from utils import (
    LABEL_MAP,
    build_single_loader,
    choose_device,
    create_transformer,
    load_checkpoint,
    unwrap,
)

_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])


# ── Attention extraction ──────────────────────────────────────────────────────
def get_last_block_attn(model: torch.nn.Module, img_tensor: torch.Tensor) -> torch.Tensor:
    """
    Monkey-patch the last Transformer block's attention forward to capture weights,
    then restore the original forward.  Returns attention tensor [H, N, N].
    """
    m = unwrap(model)
    last_block = m.blocks[-1]
    original_forward = last_block.attn.forward
    captured = {}

    def patched_forward(x, attn_mask=None):
        B, N, C = x.shape
        nh = last_block.attn.num_heads
        head_dim = C // nh
        qkv = last_block.attn.qkv(x)
        qkv = qkv.reshape(B, N, 3, nh, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scale = head_dim ** -0.5
        attn  = (q @ k.transpose(-2, -1)) * scale
        attn  = attn.softmax(dim=-1)
        captured["attn"] = attn.detach().cpu()
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = last_block.attn.proj(x)
        x = last_block.attn.proj_drop(x)
        return x

    last_block.attn.forward = patched_forward
    with torch.no_grad():
        _ = model(img_tensor)
    last_block.attn.forward = original_forward
    return captured["attn"][0]  # [H, N, N]


def cls_attn_map(attn_weights: torch.Tensor, patch_hw: int) -> np.ndarray:
    """Average over heads, take [CLS]→patch row, reshape to (patch_hw, patch_hw)."""
    avg = attn_weights.mean(0)       # [N, N]
    cls = avg[0, 1:]                 # [num_patches]
    cls = cls - cls.min()
    cls = cls / (cls.max() + 1e-8)
    return cls.reshape(patch_hw, patch_hw).numpy()


# ── Main ──────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(description="Bonus 3.2 – Attention maps for Task 2.1")
    p.add_argument("--data_root",    required=True)
    p.add_argument("--test_csv",     default="")
    p.add_argument("--weights_t2_1", required=True, help="Checkpoint for Task 2.1")
    p.add_argument("--out_dir",      default="runs/bonus")
    p.add_argument("--batch",        type=int, default=32)
    p.add_argument("--workers",      type=int, default=4)
    return p.parse_args()


def main():
    args      = get_args()
    device    = choose_device()
    test_csv  = args.test_csv or f"{args.data_root}/test.csv"
    out_path  = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 384×384 input → patch size 16 → 24×24 patch grid
    IMG_SIZE = 384
    PATCH_HW = IMG_SIZE // 16  # = 24

    loader = build_single_loader(args.data_root, test_csv,
                                 args.batch, args.workers, img_size=IMG_SIZE)

    # Collect one image per class
    class_imgs, class_raws = {}, {}
    for imgs, lbls in loader:
        for i in range(imgs.size(0)):
            c = lbls[i].item()
            if c not in class_imgs:
                class_imgs[c] = imgs[i : i + 1]
                raw = imgs[i].numpy().transpose(1, 2, 0)
                class_raws[c] = np.clip((raw * _STD + _MEAN) * 255, 0, 255).astype(np.uint8)
        if len(class_imgs) == 10:
            break

    # Load model on a single GPU (hook logic is simpler without DataParallel)
    single_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = create_transformer("plain").to(single_dev)
    load_checkpoint(args.weights_t2_1, model, map_loc=str(single_dev))
    model.eval()

    tiles = []
    for c in range(10):
        if c not in class_imgs:
            continue
        img_t    = class_imgs[c].to(single_dev)
        attn_w   = get_last_block_attn(model, img_t)
        attn_map = cls_attn_map(attn_w, PATCH_HW)

        h, w = class_raws[c].shape[:2]
        hm   = cv2.resize(attn_map, (w, h))
        hm   = np.uint8(255 * hm)
        hm   = cv2.applyColorMap(hm, cv2.COLORMAP_VIRIDIS)
        hm   = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
        overlay     = np.uint8(0.5 * class_raws[c] + 0.5 * hm)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.putText(overlay_bgr, LABEL_MAP.get(c, str(c)), (3, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(overlay_bgr)

    row1 = np.hstack(tiles[:5])
    row2 = np.hstack(tiles[5:])
    grid = np.vstack([row1, row2])
    save_path = out_path / "attn_t2_1_all_classes.png"
    cv2.imwrite(str(save_path), grid)
    print(f"Saved attention-map grid: {save_path}")


if __name__ == "__main__":
    main()
