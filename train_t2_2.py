"""
train_t2_2.py  –  Task 2.2: Fine-tune DeiT-3 Small with Dynamic Tanh (DyT)
                  replacing all LayerNorm layers.

Example (CrossEntropy):
    python train_t2_2.py --data_root /path/to/A3_Dataset \
        --out_dir runs/t2_2 --loss ce --epochs 10 --lr 1e-4 --batch 32

Example (Focal Loss ablation):
    python train_t2_2.py --data_root /path/to/A3_Dataset \
        --out_dir runs/t2_2 --loss focal --focal_alpha 0.6 --focal_gamma 1.4
"""

import argparse

from utils import (
    build_loaders,
    choose_device,
    create_transformer,
    save_checkpoint,
    save_json,
    save_prediction_grid,
    select_loss,
    sync_seed,
    train_model,
    wrap_multi_gpu,
    unwrap,
)


def get_args():
    p = argparse.ArgumentParser(
        description="Task 2.2 – DeiT-3 Small + Dynamic Tanh training"
    )
    # Paths
    p.add_argument("--data_root", required=True,
                   help="Root directory of A3_Dataset")
    p.add_argument("--train_csv", default="")
    p.add_argument("--val_csv",   default="")
    p.add_argument("--test_csv",  default="")
    p.add_argument("--out_dir",   default="runs/t2_2")
    # Training
    p.add_argument("--epochs",  type=int,   default=10)
    p.add_argument("--batch",   type=int,   default=32)
    p.add_argument("--lr",      type=float, default=1e-4)
    p.add_argument("--workers", type=int,   default=4)
    p.add_argument("--seed",    type=int,   default=0)
    # DyT-specific
    p.add_argument("--dyt_init_alpha", type=float, default=0.5,
                   help="Initial value for DynamicTanh learnable alpha parameter")
    # Loss
    p.add_argument("--loss",        default="ce", choices=["ce", "focal"])
    p.add_argument("--focal_alpha", type=float, default=0.6)
    p.add_argument("--focal_gamma", type=float, default=1.4)
    return p.parse_args()


def main():
    args = get_args()
    sync_seed(args.seed)
    device = choose_device()

    root      = args.data_root
    train_csv = args.train_csv or f"{root}/train.csv"
    val_csv   = args.val_csv   or f"{root}/validation.csv"
    test_csv  = args.test_csv  or f"{root}/test.csv"
    out_dir   = args.out_dir
    tag       = "focal" if args.loss == "focal" else "ce"

    train_loader, val_loader, test_loader = build_loaders(
        root, train_csv, val_csv, test_csv,
        batch=args.batch, workers=args.workers, img_size=384,
    )

    # 'dyt' kind replaces all LayerNorm with DynamicTanh
    model     = wrap_multi_gpu(create_transformer("dyt").to(device))
    loss_fn   = select_loss(args.loss, args.focal_alpha, args.focal_gamma).to(device)
    optimizer = __import__("torch").optim.Adam(unwrap(model).parameters(), lr=args.lr)

    save_prediction_grid(model, test_loader, device,
                         f"{out_dir}/t2_2_{tag}_before.png", "Before Training")

    results = train_model(
        train_loader, val_loader, model, loss_fn,
        optimizer, test_loader, args.epochs, device,
    )

    save_prediction_grid(model, test_loader, device,
                         f"{out_dir}/t2_2_{tag}_after.png", "After Training")

    save_checkpoint(f"{out_dir}/t2_2_{tag}_best.pt", model, optimizer,
                    {"loss": args.loss, "results": results})
    save_json(f"{out_dir}/t2_2_{tag}_results.json", results)
    print(f"\n[t2_2 | {tag}] Test metrics:", results["test_metrics"])


if __name__ == "__main__":
    main()
