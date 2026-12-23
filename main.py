"""CLI entrypoint for Uncertainty-Aware Semi-Supervised Colorectal Polyp Segmentation.

Examples:
    # Evaluate all 8 trained checkpoints on the held-out Kvasir-SEG test set + MC Dropout
    python main.py --mode eval

    # Train a single experiment (exp1..exp8), e.g., Flagship UniMatch + Swin-Tiny
    python main.py --mode train --exp exp8 --epochs 35

    # Train all 8 benchmark models from scratch and evaluate
    python main.py --mode train_all
"""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import torch
from torch.utils.data import DataLoader

from src.datasets import (
    IMG_SIZE,
    PolypSupervisedDataset,
    PolypUnlabeledDualViewDataset,
    PolypUnlabeledUniMatchDataset,
    load_and_split_kvasir,
)
from src.evaluation import bootstrap_ci, evaluate_model, measure_latency_ms, run_mc_dropout_inference
from src.losses import BCEOnlyLoss, CompoundSegLoss
from src.models import AttnResUNet, AttnSwinUNet, StandardUNet
from src.trainers import train_mean_teacher, train_supervised, train_unimatch


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


EXPERIMENTS = {
    "exp1": ("Scratch U-Net (20% L)", StandardUNet, {}, "compound", "sup", "exp1_unet_scratch_20.pt", 6e-4, 6e-4, 35),
    "exp2": ("Attn-ResUNet BCE (20% L)", AttnResUNet, {"pretrained": True}, "bce", "sup", "exp2_attnresunet_bce_20.pt", 4e-4, 1e-4, 35),
    "exp3": ("Attn-ResUNet Sup (20% L)", AttnResUNet, {"pretrained": True}, "compound", "sup", "exp3_attnresunet_sup_20.pt", 4e-4, 1e-4, 35),
    "exp4": ("Mean Teacher ResUNet (20%L+80%U)", AttnResUNet, {"pretrained": True}, "compound", "mt", "exp4_meanteacher_20L_80U.pt", 4e-4, 1e-4, 35),
    "exp5": ("Oracle Attn-ResUNet (100% L)", AttnResUNet, {"pretrained": True}, "compound", "oracle", "exp5_attnresunet_oracle_100.pt", 4e-4, 1e-4, 30),
    "exp6": ("UniMatch ResUNet (20%L+80%U)", AttnResUNet, {"pretrained": True}, "compound", "unimatch", "exp6_unimatch_resunet_20L_80U.pt", 4e-4, 1e-4, 35),
    "exp7": ("Attn-SwinUNet Sup (20% L)", AttnSwinUNet, {"pretrained": True}, "compound", "sup", "exp7_attnswinunet_sup_20.pt", 4e-4, 8e-5, 35),
    "exp8": ("UniMatch Swin-Tiny (20%L+80%U)", AttnSwinUNet, {"pretrained": True}, "compound", "unimatch", "exp8_unimatch_swinunet_20L_80U.pt", 4e-4, 8e-5, 35),
}


def run_training(exp_ids, images, masks, splits, args, device: torch.device):
    labeled_loader = DataLoader(PolypSupervisedDataset(images, masks, splits["labeled"], augment=True, repeat=2),
                                batch_size=args.batch_size, shuffle=True, drop_last=True)
    full_loader = DataLoader(PolypSupervisedDataset(images, masks, splits["train"], augment=True, repeat=1),
                             batch_size=args.batch_size, shuffle=True, drop_last=True)
    mt_unlab_loader = DataLoader(PolypUnlabeledDualViewDataset(images, splits["unlabeled"]),
                                 batch_size=args.batch_size, shuffle=True, drop_last=True)
    um_unlab_loader = DataLoader(PolypUnlabeledUniMatchDataset(images, splits["unlabeled"]),
                                 batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(PolypSupervisedDataset(images, masks, splits["val"], augment=False),
                            batch_size=args.batch_size, shuffle=False)

    for eid in exp_ids:
        label, cls, kwargs, loss_name, mode, ckpt_name, lr, enc_lr, def_ep = EXPERIMENTS[eid]
        epochs = args.epochs if args.epochs is not None else def_ep
        print(f"\n{'=' * 80}\nTraining [{eid}] {label} ({epochs} epochs)\n{'=' * 80}")
        set_seed(args.seed)
        model = cls(**kwargs)
        criterion = BCEOnlyLoss() if loss_name == "bce" else CompoundSegLoss()
        ckpt_path = args.ckpt_dir / ckpt_name

        if mode == "sup":
            _, best_d, best_ep, elapsed = train_supervised(
                model, labeled_loader, val_loader, criterion, epochs, ckpt_path, device, lr=lr, enc_lr=enc_lr
            )
        elif mode == "oracle":
            _, best_d, best_ep, elapsed = train_supervised(
                model, full_loader, val_loader, criterion, epochs, ckpt_path, device, lr=lr, enc_lr=enc_lr
            )
        elif mode == "mt":
            _, best_d, best_ep, elapsed = train_mean_teacher(
                model, labeled_loader, mt_unlab_loader, val_loader, criterion, epochs, ckpt_path, device, lr=lr, enc_lr=enc_lr
            )
        else:
            _, best_d, best_ep, elapsed = train_unimatch(
                model, labeled_loader, um_unlab_loader, val_loader, criterion, epochs, ckpt_path, device, lr=lr, enc_lr=enc_lr
            )
        print(f"-> Saved {ckpt_path} | Best Val Dice: {best_d:.4f} @ Epoch {best_ep} ({elapsed:.1f}s)")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_evaluation(images, masks, eda_df, splits, args, device: torch.device):
    test_loader = DataLoader(PolypSupervisedDataset(images, masks, splits["test"], augment=False),
                             batch_size=args.batch_size, shuffle=False)
    rows = []
    per_m = {}
    test_ids_ref = None

    for eid, (label, cls, kwargs, _loss, _mode, ckpt_name, *_rest) in EXPERIMENTS.items():
        ckpt_path = args.ckpt_dir / ckpt_name
        if not ckpt_path.exists():
            print(f"[SKIP] Missing checkpoint: {ckpt_path}")
            continue
        eval_kw = {k: (False if k == "pretrained" else v) for k, v in kwargs.items()}
        model = cls(**eval_kw).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        summary, per_img, _, _, ids = evaluate_model(model, test_loader, device=device, return_preds=True)
        per_m[eid] = per_img
        test_ids_ref = ids
        dm, dlo, dhi = bootstrap_ci(per_img["dice"])
        im, _, _ = bootstrap_ci(per_img["iou"])
        lat = measure_latency_ms(model, device=device, img_size=IMG_SIZE)
        rows.append(
            {
                "Exp": eid,
                "Model": label,
                "Dice": round(dm, 4),
                "Dice 95% CI": f"[{dlo:.4f}, {dhi:.4f}]",
                "IoU": round(im, 4),
                "Precision": round(summary["precision"], 4),
                "Recall": round(summary["recall"], 4),
                "FPS": round(1000.0 / lat, 1),
            }
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        print("No checkpoints found to evaluate. Run with --mode train_all first.")
        return

    print("\n=== Held-Out Kvasir-SEG Test Set Benchmark (N = 150) ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if "exp8" in per_m and "exp7" in per_m:
        diff = per_m["exp8"]["dice"] - per_m["exp7"]["dice"]
        _, pval = stats.wilcoxon(diff)
        print(f"\nWilcoxon (UniMatch Swin-Tiny vs. Sup Swin-Tiny): Delta = {diff.mean():+.4f}, p = {pval:.4e}")

    if "exp8" in per_m and args.mc_passes > 0:
        print(f"\nRunning MC Dropout Uncertainty (T = {args.mc_passes}) on Flagship Exp 8 (UniMatch Swin-Tiny)...")
        set_seed(args.seed)
        m8 = AttnSwinUNet(pretrained=False).to(device)
        m8.load_state_dict(torch.load(args.ckpt_dir / EXPERIMENTS["exp8"][5], map_location=device, weights_only=True))
        *_, ustats = run_mc_dropout_inference(m8, test_loader, device=device, n_passes=args.mc_passes, seed=args.seed)
        print("MC Dropout Uncertainty Summary:", ustats)


def parse_args():
    parser = argparse.ArgumentParser(description="Uncertainty-Aware Semi-Supervised Polyp Segmentation (Swin-Tiny + UniMatch)")
    parser.add_argument("--mode", choices=["eval", "train", "train_all"], default="eval")
    parser.add_argument("--exp", choices=list(EXPERIMENTS.keys()), default="exp8", help="Experiment ID when --mode train")
    parser.add_argument("--data-dir", type=Path, default=Path("data/Kvasir-SEG"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=None, help="Override default epoch count")
    parser.add_argument("--mc-passes", type=int, default=15, help="MC Dropout passes during eval")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | PyTorch: {torch.__version__} | Seed: {args.seed}")

    images, masks, eda_df, splits = load_and_split_kvasir(args.data_dir, img_size=IMG_SIZE, seed=args.seed)
    print(
        f"Loaded Kvasir-SEG (N={len(eda_df)}) -> Labeled: {len(splits['labeled'])}, "
        f"Unlabeled: {len(splits['unlabeled'])}, Val: {len(splits['val'])}, Test: {len(splits['test'])}"
    )

    if args.mode == "train":
        run_training([args.exp], images, masks, splits, args, device)
    elif args.mode == "train_all":
        run_training(list(EXPERIMENTS.keys()), images, masks, splits, args, device)
        run_evaluation(images, masks, eda_df, splits, args, device)
    else:
        run_evaluation(images, masks, eda_df, splits, args, device)


if __name__ == "__main__":
    main()
