"""
bonus_gradcam.py  –  Bonus 3.1: Grad-CAM visualisations for Task 1.1 and 1.2 models.

Saves a 2×5 grid (one column per class) for each model to:
    <out_dir>/gradcam_t1_1_all_classes.png
    <out_dir>/gradcam_t1_2_all_classes.png

Example:
    python bonus_gradcam.py \
        --data_root /path/to/A3_Dataset \
        --weights_t1_1 runs/t1_1/t1_1_ce_best.pt \
        --weights_t1_2 runs/t1_2/t1_2_ce_best.pt \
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
    create_cnn,
    load_checkpoint,
    unwrap,
    wrap_multi_gpu,
)

_MEAN = np.array([0.485, 0.456, 0.406])
_STD  = np.array([0.229, 0.224, 0.225])


# ── Grad-CAM engine ───────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.grads = None
        self.acts  = None
        target_layer.register_forward_hook(self._save_acts)
        target_layer.register_full_backward_hook(self._save_grads)

    def _save_acts(self, _, __, out):
        self.acts = out.detach()

    def _save_grads(self, _, __, grad_out):
        self.grads = grad_out[0].detach()

    def __call__(self, img_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        out = self.model(img_tensor)
        out[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.acts).sum(dim=1).squeeze()
        cam = torch.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy()


def _overlay(img_np: np.ndarray, cam_np: np.ndarray) -> np.ndarray:
    h, w = img_np.shape[:2]
    hm = cv2.resize(cam_np, (w, h))
    hm = np.uint8(255 * hm)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return np.uint8(0.5 * img_np + 0.5 * hm)


# ── Main ──────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(description="Bonus 3.1 – Grad-CAM for Task 1.1 and 1.2")
    p.add_argument("--data_root",    required=True)
    p.add_argument("--test_csv",     default="")
    p.add_argument("--weights_t1_1", required=True, help="Checkpoint for Task 1.1")
    p.add_argument("--weights_t1_2", required=True, help="Checkpoint for Task 1.2")
    p.add_argument("--out_dir",      default="runs/bonus")
    p.add_argument("--batch",        type=int, default=32)
    p.add_argument("--workers",      type=int, default=4)
    return p.parse_args()


def main():
    args     = get_args()
    device   = choose_device()
    test_csv = args.test_csv or f"{args.data_root}/test.csv"
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    loader = build_single_loader(args.data_root, test_csv,
                                 args.batch, args.workers, img_size=224)

    # Collect one image per class from the test set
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

    configs = [
        ("t1_1", create_cnn("plain"), args.weights_t1_1),
        ("t1_2", create_cnn("se"),    args.weights_t1_2),
    ]

    for task_tag, base_model, weights in configs:
        model = wrap_multi_gpu(base_model.to(device))
        load_checkpoint(weights, model, map_loc=str(device))
        model.eval()

        # Grad-CAM must run on a single GPU (backward + hooks don't work cleanly with DataParallel)
        single_dev   = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        single_model = unwrap(model).to(single_dev)
        single_model.eval()
        cam_engine = GradCAM(single_model, single_model.layer4)

        tiles = []
        for c in range(10):
            if c not in class_imgs:
                continue
            img_t   = class_imgs[c].to(single_dev).clone().detach().requires_grad_(True)
            cam     = cam_engine(img_t, c)
            overlay = _overlay(class_raws[c], cam)
            tile    = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
            cv2.putText(tile, LABEL_MAP.get(c, str(c)), (3, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            tiles.append(tile)

        row1 = np.hstack(tiles[:5])
        row2 = np.hstack(tiles[5:])
        grid = np.vstack([row1, row2])
        save_path = out_path / f"gradcam_{task_tag}_all_classes.png"
        cv2.imwrite(str(save_path), grid)
        print(f"Saved Grad-CAM grid: {save_path}")


if __name__ == "__main__":
    main()
