"""Uncertainty-Aware Semi-Supervised Colorectal Polyp Segmentation package."""

from .datasets import (
    IMG_SIZE,
    PolypSupervisedDataset,
    PolypUnlabeledDualViewDataset,
    PolypUnlabeledUniMatchDataset,
    load_and_split_kvasir,
    normalize_img,
)
from .models import AttentionGate, AttnResUNet, AttnSwinUNet, StandardUNet
from .losses import BCEOnlyLoss, CompoundSegLoss, masked_bce_consistency
from .trainers import train_mean_teacher, train_supervised, train_unimatch
from .evaluation import (
    bootstrap_ci,
    compute_per_image_metrics,
    compute_swin_gradcam_and_attention,
    evaluate_model,
    measure_latency_ms,
    run_mc_dropout_inference,
)

__all__ = [
    "IMG_SIZE",
    "PolypSupervisedDataset",
    "PolypUnlabeledDualViewDataset",
    "PolypUnlabeledUniMatchDataset",
    "load_and_split_kvasir",
    "normalize_img",
    "AttentionGate",
    "AttnResUNet",
    "AttnSwinUNet",
    "StandardUNet",
    "BCEOnlyLoss",
    "CompoundSegLoss",
    "masked_bce_consistency",
    "train_supervised",
    "train_mean_teacher",
    "train_unimatch",
    "bootstrap_ci",
    "compute_per_image_metrics",
    "compute_swin_gradcam_and_attention",
    "evaluate_model",
    "measure_latency_ms",
    "run_mc_dropout_inference",
]
