"""
test_t1_1.py  –  Task 1.1: Evaluate a saved ResNet-18 checkpoint on the test set.

Example:
    python test_t1_1.py --data_root /path/to/A3_Dataset \
        --weights runs/t1_1/t1_1_ce_best.pt --out_dir runs/t1_1 --loss ce
"""

import argparse

from utils import (
    build_single_loader,
    choose_device,
    create_cnn,
    evaluate,
    load_checkpoint,
    save_prediction_grid,
    wrap_multi_gpu,
)


def get_args():
    p = argparse.ArgumentParser(description="Task 1.1 – ResNet-18 test evaluation")
    p.add_argument("--data_root", required=True,
                   help="Root directory of A3_Dataset")
    p.add_argument("--test_csv",  default="",
                   help="Path to test CSV (default: <data_root>/test.csv)")
    p.add_argument("--weights",   required=True,
                   help="Path to saved checkpoint (.pt)")
    p.add_argument("--out_dir",   default="runs/t1_1",
                   help="Directory for output visualisations")
    p.add_argument("--loss",      default="ce", choices=["ce", "focal"],
                   help="Label used in output filenames (ce or focal)")
    p.add_argument("--batch",     type=int, default=32)
    p.add_argument("--workers",   type=int, default=4)
    return p.parse_args()


def main():
    args   = get_args()
    device = choose_device()
    tag    = "focal" if args.loss == "focal" else "ce"

    test_csv = args.test_csv or f"{args.data_root}/test.csv"
    loader   = build_single_loader(args.data_root, test_csv,
                                   args.batch, args.workers, img_size=224)

    model = wrap_multi_gpu(create_cnn("plain").to(device))
    load_checkpoint(args.weights, model, map_loc=str(device))

    save_prediction_grid(model, loader, device,
                         f"{args.out_dir}/t1_1_{tag}_test_preds.png", "Test Predictions")

    metrics = evaluate(loader, model, device)
    print(f"[t1_1 test | {tag}] {metrics}")
    return metrics


if __name__ == "__main__":
    main()
