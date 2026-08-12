"""
test_t2_2.py  –  Task 2.2: Evaluate a saved DeiT-3 Small + DyT checkpoint on the test set.

Example:
    python test_t2_2.py --data_root /path/to/A3_Dataset \
        --weights runs/t2_2/t2_2_ce_best.pt --out_dir runs/t2_2 --loss ce
"""

import argparse

from utils import (
    build_single_loader,
    choose_device,
    create_transformer,
    evaluate,
    load_checkpoint,
    save_prediction_grid,
    wrap_multi_gpu,
)


def get_args():
    p = argparse.ArgumentParser(description="Task 2.2 – DeiT-3 Small + DyT test evaluation")
    p.add_argument("--data_root", required=True)
    p.add_argument("--test_csv",  default="")
    p.add_argument("--weights",   required=True)
    p.add_argument("--out_dir",   default="runs/t2_2")
    p.add_argument("--loss",      default="ce", choices=["ce", "focal"])
    p.add_argument("--batch",     type=int, default=32)
    p.add_argument("--workers",   type=int, default=4)
    return p.parse_args()


def main():
    args     = get_args()
    device   = choose_device()
    tag      = "focal" if args.loss == "focal" else "ce"
    test_csv = args.test_csv or f"{args.data_root}/test.csv"

    loader = build_single_loader(args.data_root, test_csv,
                                 args.batch, args.workers, img_size=384)

    # Must use 'dyt' kind so the model architecture matches the saved weights
    model = wrap_multi_gpu(create_transformer("dyt").to(device))
    load_checkpoint(args.weights, model, map_loc=str(device))

    save_prediction_grid(model, loader, device,
                         f"{args.out_dir}/t2_2_{tag}_test_preds.png", "Test Predictions")

    metrics = evaluate(loader, model, device)
    print(f"[t2_2 test | {tag}] {metrics}")
    return metrics


if __name__ == "__main__":
    main()
