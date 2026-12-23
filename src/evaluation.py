"""Evaluation metrics, 95% bootstrap CIs, Swin-Tiny Grad-CAM XAI, and MC Dropout uncertainty."""

import time
import numpy as np
from scipy import ndimage, stats
import torch
import torch.nn.functional as F

from .datasets import IMG_SIZE


def compute_per_image_metrics(probs: np.ndarray, targets: np.ndarray, thresh: float = 0.5, eps: float = 1e-7):
    preds = (probs >= thresh).astype(np.float32)
    targets = (targets >= 0.5).astype(np.float32)
    tp = (preds * targets).sum(axis=(1, 2))
    fp = (preds * (1.0 - targets)).sum(axis=(1, 2))
    fn = ((1.0 - preds) * targets).sum(axis=(1, 2))
    tn = ((1.0 - preds) * (1.0 - targets)).sum(axis=(1, 2))
    return {
        "dice": (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
        "accuracy": (tp + tn) / (tp + fp + fn + tn + eps),
    }


@torch.no_grad()
def evaluate_model(model, loader, device: torch.device, return_preds: bool = False):
    use_amp = device.type == "cuda"
    model.eval()
    all_probs, all_targets, all_ids = [], [], []
    for imgs, masks, ids in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            probs = torch.sigmoid(model(imgs)).squeeze(1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(masks.squeeze(1).numpy())
        all_ids.extend(ids.numpy().tolist())
    probs_arr = np.concatenate(all_probs, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    metrics = compute_per_image_metrics(probs_arr, targets_arr)
    summary = {k: float(np.mean(v)) for k, v in metrics.items()}
    if return_preds:
        return summary, metrics, probs_arr, targets_arr, np.array(all_ids)
    return summary


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)])
    return float(values.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


@torch.no_grad()
def measure_latency_ms(model, device: torch.device, img_size: int = IMG_SIZE, runs: int = 50) -> float:
    use_amp = device.type == "cuda"
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / runs


def compute_swin_gradcam_and_attention(model, img_tensor: torch.Tensor, device: torch.device, img_size: int = IMG_SIZE):
    """Computes Grad-CAM on Swin-Tiny Stage 4 (NHWC -> NCHW) and extracts Attention Gate maps."""
    activations, gradients = [], []

    def fwd_hook(_m, _inp, out):
        activations.append(out)

    def bwd_hook(_m, _gin, gout):
        gradients.append(gout[0])

    h_f = model.swin_s4.register_forward_hook(fwd_hook)
    h_b = model.swin_s4.register_full_backward_hook(bwd_hook)

    model.eval()
    model.zero_grad()
    x = img_tensor.unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.sigmoid(logits)
    score = (logits * (probs > 0.5).float().detach()).sum()
    if score.item() == 0.0:
        score = logits.mean()
    score.backward()
    h_f.remove()
    h_b.remove()

    act = activations[0][0].permute(2, 0, 1)
    grad = gradients[0][0].permute(2, 0, 1)
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))
    cam = F.interpolate(cam, size=(img_size, img_size), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    a1 = F.interpolate(model.att1.last_alpha, size=(img_size, img_size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    a2 = F.interpolate(model.att2.last_alpha, size=(img_size, img_size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    att_map = 0.5 * a1 + 0.5 * a2
    att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min() + 1e-8)
    return probs[0, 0].detach().cpu().numpy(), att_map, cam


@torch.no_grad()
def run_mc_dropout_inference(model, loader, device: torch.device, n_passes: int = 15, seed: int = 42):
    """Performs T stochastic forward passes with Dropout2d active and BatchNorm/LayerNorm frozen."""
    use_amp = device.type == "cuda"
    model.enable_mc_dropout()
    all_means, all_stds, all_ents, all_targets = [], [], [], []
    for imgs, masks, _ in loader:
        imgs = imgs.to(device, non_blocking=True)
        pass_probs = []
        for _ in range(n_passes):
            with torch.amp.autocast("cuda", enabled=use_amp):
                pass_probs.append(torch.sigmoid(model(imgs)).squeeze(1).float().cpu().numpy())
        pass_probs = np.stack(pass_probs, axis=0)
        p_mean = pass_probs.mean(axis=0)
        p_std = pass_probs.std(axis=0)
        p_clip = np.clip(p_mean, 1e-6, 1.0 - 1e-6)
        p_ent = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
        all_means.append(p_mean)
        all_stds.append(p_std)
        all_ents.append(p_ent)
        all_targets.append(masks.squeeze(1).numpy())
    model.eval()

    mc_mean = np.concatenate(all_means, axis=0)
    mc_std = np.concatenate(all_stds, axis=0)
    mc_ent = np.concatenate(all_ents, axis=0)
    mc_targets = np.concatenate(all_targets, axis=0)

    mc_dice = compute_per_image_metrics(mc_mean, mc_targets)["dice"]
    pred_bin = (mc_mean >= 0.5).astype(np.float32)
    norm_unc = mc_ent.sum(axis=(1, 2)) / (pred_bin.sum(axis=(1, 2)) + 150.0)
    spearman_r, spearman_p = stats.spearmanr(norm_unc, 1.0 - mc_dice)
    pearson_r, _ = stats.pearsonr(norm_unc, 1.0 - mc_dice)

    # Selective prediction at 100%, 80%, 60% coverage
    ord_c = np.argsort(norm_unc)
    sel_100 = float(mc_dice.mean())
    sel_80 = float(mc_dice[ord_c[: int(round(0.80 * len(mc_dice)))]].mean())
    sel_60 = float(mc_dice[ord_c[: int(round(0.60 * len(mc_dice)))]].mean())

    # Pixel-level Expected Calibration Error (ECE)
    flat_p = mc_mean.reshape(-1)
    flat_y = (mc_targets >= 0.5).astype(np.float32).reshape(-1)
    sub = np.random.default_rng(seed).choice(len(flat_p), size=min(250_000, len(flat_p)), replace=False)
    fp_s, fy_s = flat_p[sub], flat_y[sub]
    edges = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for b in range(10):
        in_b = (fp_s >= edges[b]) & (fp_s <= edges[b + 1] if b == 9 else fp_s < edges[b + 1])
        if in_b.sum() > 0:
            ece += float(in_b.mean()) * abs(float(fy_s[in_b].mean()) - float(fp_s[in_b].mean()))

    # Boundary vs. interior entropy ratio
    b_vals, c_vals = [], []
    for i in range(len(mc_targets)):
        gt_b = mc_targets[i] >= 0.5
        if gt_b.sum() > 25:
            ring = ndimage.binary_dilation(gt_b, iterations=3) ^ ndimage.binary_erosion(gt_b, iterations=3)
            core = ndimage.binary_erosion(gt_b, iterations=4)
            if ring.sum() > 0 and core.sum() > 0:
                b_vals.append(float(mc_ent[i][ring].mean()))
                c_vals.append(float(mc_ent[i][core].mean()))

    stats_dict = {
        "mc_dice": round(sel_100, 4),
        "spearman_r": round(float(spearman_r), 4),
        "spearman_p": float(spearman_p),
        "pearson_r": round(float(pearson_r), 4),
        "ece": round(float(ece), 4),
        "selective_cov_100": round(sel_100, 4),
        "selective_cov_80": round(sel_80, 4),
        "selective_cov_60": round(sel_60, 4),
        "boundary_core_ratio": round(float(np.mean(b_vals) / (np.mean(c_vals) + 1e-8)), 2),
    }
    return mc_mean, mc_std, mc_ent, mc_targets, norm_unc, stats_dict
