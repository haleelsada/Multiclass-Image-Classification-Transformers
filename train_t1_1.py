"""
train_t1_1.py  –  Task 1.1: Fine-tune ResNet-18 for land-use classification.

Example (CrossEntropy):
    python train_t1_1.py --data_root /path/to/A3_Dataset \
        --out_dir runs/t1_1 --loss ce --epochs 10 --lr 1e-4 --batch 32

Example (Focal Loss ablation):
    python train_t1_1.py --data_root /path/to/A3_Dataset \
        --out_dir runs/t1_1 --loss focal --focal_alpha 0.5 --focal_gamma 1.4
"""

import argparse

from utils import (
    build_loaders,
    choose_device,
    create_cnn,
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
    p = argparse.ArgumentParser(description="Task 1.1 – ResNet-18 training")
    # Paths
    p.add_argument("--data_root", required=True,
                   help="Root directory of A3_Dataset (contains train.csv etc.)")
    p.add_argument("--train_csv", default="", help="Path to train CSV (default: <data_root>/train.csv)")
    p.add_argument("--val_csv",   default="", help="Path to val CSV")
    p.add_argument("--test_csv",  default="", help="Path to test CSV")
    p.add_argument("--out_dir",   default="runs/t1_1", help="Output directory for checkpoints and logs")
    # Training
    p.add_argument("--epochs",  type=int,   default=10,   help="Number of training epochs")
    p.add_argument("--batch",   type=int,   default=32,   help="Batch size per GPU")
    p.add_argument("--lr",      type=float, default=1e-4, help="Adam learning rate")
    p.add_argument("--workers", type=int,   default=4,    help="DataLoader worker processes")
    p.add_argument("--seed",    type=int,   default=0,    help="Random seed")
    # Loss
    p.add_argument("--loss",        default="ce", choices=["ce", "focal"],
                   help="Loss function: ce (CrossEntropy) or focal (Focal Loss)")
    p.add_argument("--focal_alpha", type=float, default=0.5,  help="Focal Loss alpha")
    p.add_argument("--focal_gamma", type=float, default=1.4,  help="Focal Loss gamma")
    return p.parse_args()


def main():
    args = get_args()
    sync_seed(args.seed)
    device = choose_device()

    # Resolve CSV paths
    root = args.data_root
    train_csv = args.train_csv or f"{root}/train.csv"
    val_csv   = args.val_csv   or f"{root}/validation.csv"
    test_csv  = args.test_csv  or f"{root}/test.csv"
    out_dir   = args.out_dir
    tag       = "focal" if args.loss == "focal" else "ce"

    # Data
    train_loader, val_loader, test_loader = build_loaders(
        root, train_csv, val_csv, test_csv,
        batch=args.batch, workers=args.workers, img_size=224,
    )

    # Model, loss, optimiser
    model     = wrap_multi_gpu(create_cnn("plain").to(device))
    loss_fn   = select_loss(args.loss, args.focal_alpha, args.focal_gamma).to(device)
    optimizer = __import__("torch").optim.Adam(unwrap(model).parameters(), lr=args.lr)

    # Pre-training snapshot
    save_prediction_grid(model, test_loader, device,
                         f"{out_dir}/t1_1_{tag}_before.png", "Before Training")

    # Train
    results = train_model(
        train_loader, val_loader, model, loss_fn,
        optimizer, test_loader, args.epochs, device,
    )

    # Post-training snapshot
    save_prediction_grid(model, test_loader, device,
                         f"{out_dir}/t1_1_{tag}_after.png", "After Training")

    # Save checkpoint and log
    save_checkpoint(f"{out_dir}/t1_1_{tag}_best.pt", model, optimizer,
                    {"loss": args.loss, "results": results})
    save_json(f"{out_dir}/t1_1_{tag}_results.json", results)
    print(f"\n[t1_1 | {tag}] Test metrics:", results["test_metrics"])


if __name__ == "__main__":
    main()
