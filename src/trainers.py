"""Training engines: Supervised, Mean Teacher (NeurIPS 2017), and UniMatch (CVPR 2023)."""

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch

from .evaluation import evaluate_model
from .losses import masked_bce_consistency


def build_optimizer(model, lr: float = 4e-4, enc_lr: float = 1e-4, weight_decay: float = 1e-4):
    if hasattr(model, "get_encoder_decoder_params"):
        enc_p, dec_p = model.get_encoder_decoder_params()
        return torch.optim.AdamW(
            [{"params": enc_p, "lr": enc_lr}, {"params": dec_p, "lr": lr}],
            weight_decay=weight_decay,
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def sigmoid_rampup(current_epoch: int, rampup_epochs: int) -> float:
    if rampup_epochs == 0:
        return 1.0
    p = np.clip(current_epoch / rampup_epochs, 0.0, 1.0)
    return float(np.exp(-5.0 * (1.0 - p) ** 2))


def make_cutmix_boxes(batch_size: int, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Generates per-sample rectangular CutMix masks (15%-40% image area) for UniMatch."""
    masks = torch.zeros((batch_size, 1, h, w), device=device)
    for b in range(batch_size):
        area_ratio = random.uniform(0.15, 0.40)
        aspect = random.uniform(0.5, 2.0)
        bh = int(np.clip(round(np.sqrt(area_ratio * h * w * aspect)), 24, h - 16))
        bw = int(np.clip(round(np.sqrt(area_ratio * h * w / aspect)), 24, w - 16))
        y0 = random.randint(0, h - bh)
        x0 = random.randint(0, w - bw)
        masks[b, :, y0 : y0 + bh, x0 : x0 + bw] = 1.0
    return masks


def update_ema(student: torch.nn.Module, teacher: torch.nn.Module, step: int, base_decay: float = 0.99):
    alpha = min(1.0 - 1.0 / (step + 1), base_decay)
    with torch.no_grad():
        for tp, sp in zip(teacher.parameters(), student.parameters()):
            tp.data.mul_(alpha).add_(sp.data, alpha=1.0 - alpha)
        for tb, sb in zip(teacher.buffers(), student.buffers()):
            tb.data.copy_(sb.data)


def train_supervised(
    model,
    train_loader,
    val_loader,
    criterion,
    epochs: int,
    ckpt_path: Path,
    device: torch.device,
    lr: float = 4e-4,
    enc_lr: float = 1e-4,
    aux_w: float = 0.25,
):
    use_amp = device.type == "cuda"
    model = model.to(device)
    optimizer = build_optimizer(model, lr=lr, enc_lr=enc_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"train_loss": [], "val_dice": [], "val_iou": []}
    best_dice, best_epoch = -1.0, -1
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, masks, _ in train_loader:
            imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, aux = model(imgs, return_aux=True)
                loss = criterion(logits, masks)
                if aux is not None:
                    loss = loss + aux_w * criterion(aux, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()
        val_res = evaluate_model(model, val_loader, device=device)
        avg_loss = running_loss / len(train_loader)
        history["train_loss"].append(avg_loss)
        history["val_dice"].append(val_res["dice"])
        history["val_iou"].append(val_res["iou"])

        if val_res["dice"] > best_dice:
            best_dice, best_epoch = val_res["dice"], ep
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs} | Train Loss: {avg_loss:.4f} | "
                f"Val Dice: {val_res['dice']:.4f} | Val IoU: {val_res['iou']:.4f} | Best: {best_dice:.4f} (ep {best_epoch})"
            )

    return history, best_dice, best_epoch, time.time() - t_start


def train_mean_teacher(
    student,
    labeled_loader,
    unlabeled_loader,
    val_loader,
    sup_criterion,
    epochs: int,
    ckpt_path: Path,
    device: torch.device,
    max_cons_w: float = 0.6,
    rampup_epochs: int = 8,
    conf_thresh: float = 0.85,
    ema_decay: float = 0.99,
    lr: float = 4e-4,
    enc_lr: float = 1e-4,
    aux_w: float = 0.25,
):
    """Mean Teacher (Tarvainen & Valpola, NeurIPS 2017) with confidence-gated consistency."""
    use_amp = device.type == "cuda"
    student = student.to(device)
    teacher = copy.deepcopy(student).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)

    optimizer = build_optimizer(student, lr=lr, enc_lr=enc_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {"sup_loss": [], "cons_loss": [], "conf_coverage": [], "val_dice": [], "val_iou": []}
    best_dice, best_epoch, global_step = -1.0, -1, 0
    t_start = time.time()
    unlab_iter = iter(unlabeled_loader)

    for ep in range(1, epochs + 1):
        student.train()
        teacher.eval()
        cons_w = max_cons_w * sigmoid_rampup(ep - 1, rampup_epochs)
        sup_s, cons_s, cov_s = 0.0, 0.0, 0.0

        for l_imgs, l_masks, _ in labeled_loader:
            try:
                u_w, u_s, _ = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(unlabeled_loader)
                u_w, u_s, _ = next(unlab_iter)

            l_imgs, l_masks = l_imgs.to(device), l_masks.to(device)
            u_w, u_s = u_w.to(device), u_s.to(device)

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                t_probs = torch.sigmoid(teacher(u_w)).float()
                conf_mask = (torch.maximum(t_probs, 1.0 - t_probs) >= conf_thresh).float()
                pseudo_hard = (t_probs >= 0.5).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                sl, sa = student(l_imgs, return_aux=True)
                loss_sup = sup_criterion(sl, l_masks) + aux_w * sup_criterion(sa, l_masks)
                su_probs = torch.sigmoid(student(u_s))
                loss_mse = (((su_probs - t_probs) ** 2) * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)
                iu = (su_probs * pseudo_hard * conf_mask).sum((1, 2, 3))
                du = ((su_probs + pseudo_hard) * conf_mask).sum((1, 2, 3))
                loss_cons = loss_mse + 0.35 * (1.0 - (2.0 * iu + 1.0) / (du + 1.0)).mean()
                loss = loss_sup + cons_w * loss_cons

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            update_ema(student, teacher, global_step, base_decay=ema_decay)
            sup_s += loss_sup.item()
            cons_s += loss_cons.item()
            cov_s += float(conf_mask.mean().item()) * 100.0

        scheduler.step()
        val_res = evaluate_model(teacher, val_loader, device=device)
        n = len(labeled_loader)
        history["sup_loss"].append(sup_s / n)
        history["cons_loss"].append(cons_s / n)
        history["conf_coverage"].append(cov_s / n)
        history["val_dice"].append(val_res["dice"])
        history["val_iou"].append(val_res["iou"])

        if val_res["dice"] > best_dice:
            best_dice, best_epoch = val_res["dice"], ep
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(teacher.state_dict(), ckpt_path)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs} | Sup: {sup_s/n:.4f} | Cons: {cons_s/n:.4f} (w={cons_w:.2f}) | "
                f"ConfPx: {cov_s/n:.1f}% | Teacher Val Dice: {val_res['dice']:.4f} | Best: {best_dice:.4f}"
            )

    return history, best_dice, best_epoch, time.time() - t_start


def train_unimatch(
    model,
    labeled_loader,
    unlabeled_loader,
    val_loader,
    sup_criterion,
    epochs: int,
    ckpt_path: Path,
    device: torch.device,
    max_u_w: float = 1.0,
    rampup_epochs: int = 6,
    conf_thresh: float = 0.90,
    fp_drop_p: float = 0.50,
    lr: float = 4e-4,
    enc_lr: float = 1e-4,
    aux_w: float = 0.25,
):
    """UniMatch (Yang et al., CVPR 2023): Dual-Stream Strong CutMix + Feature-Level Channel Dropout
    with confidence-gated BCE consistency (tau >= 0.90) and VRAM-efficient sequential backward passes.
    """
    use_amp = device.type == "cuda"
    model = model.to(device)
    optimizer = build_optimizer(model, lr=lr, enc_lr=enc_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = {
        "sup_loss": [],
        "fp_loss": [],
        "strong_loss": [],
        "u_weight": [],
        "conf_coverage": [],
        "val_dice": [],
        "val_iou": [],
    }
    best_dice, best_epoch = -1.0, -1
    t_start = time.time()
    unlab_iter = iter(unlabeled_loader)

    for ep in range(1, epochs + 1):
        u_w = max_u_w * sigmoid_rampup(ep - 1, rampup_epochs)
        sup_s, fp_s, st_s, cov_s = 0.0, 0.0, 0.0, 0.0

        for l_imgs, l_masks, _ in labeled_loader:
            try:
                u_w_img, u_s1, u_s2, _ = next(unlab_iter)
            except StopIteration:
                unlab_iter = iter(unlabeled_loader)
                u_w_img, u_s1, u_s2, _ = next(unlab_iter)

            l_imgs, l_masks = l_imgs.to(device), l_masks.to(device)
            u_w_img, u_s1, u_s2 = u_w_img.to(device), u_s1.to(device), u_s2.to(device)

            # 1) Generate clean pseudo-labels on weak unlabeled view
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
                p_w = torch.sigmoid(model(u_w_img)).float()
                mask_w = (torch.maximum(p_w, 1.0 - p_w) >= conf_thresh).float()
                pseudo_w = (p_w >= 0.5).float()

            # 2) Build dual-stream CutMix images, pseudo-labels, and confidence masks
            bsz, _, h, w = u_s1.shape
            cm1 = make_cutmix_boxes(bsz, h, w, device)
            cm2 = make_cutmix_boxes(bsz, h, w, device)
            u_s1_mix = u_s1 * (1.0 - cm1) + torch.roll(u_s1, 1, 0) * cm1
            y_s1_mix = pseudo_w * (1.0 - cm1) + torch.roll(pseudo_w, 1, 0) * cm1
            m_s1_mix = mask_w * (1.0 - cm1) + torch.roll(mask_w, 1, 0) * cm1
            u_s2_mix = u_s2 * (1.0 - cm2) + torch.roll(u_s2, 2 % bsz, 0) * cm2
            y_s2_mix = pseudo_w * (1.0 - cm2) + torch.roll(pseudo_w, 2 % bsz, 0) * cm2
            m_s2_mix = mask_w * (1.0 - cm2) + torch.roll(mask_w, 2 % bsz, 0) * cm2

            # 3) Sequential backward across 4 streams (identical gradient sum, ~3.5x lower peak VRAM)
            model.train()
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                ll, la = model(l_imgs, return_aux=True)
                loss_sup = sup_criterion(ll, l_masks) + aux_w * sup_criterion(la, l_masks)
            scaler.scale(loss_sup).backward()

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_fp = masked_bce_consistency(model(u_w_img, fp_drop_p=fp_drop_p), pseudo_w, mask_w)
            scaler.scale(0.5 * u_w * loss_fp).backward()

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_s1 = masked_bce_consistency(model(u_s1_mix), y_s1_mix, m_s1_mix)
            scaler.scale(0.25 * u_w * loss_s1).backward()

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_s2 = masked_bce_consistency(model(u_s2_mix), y_s2_mix, m_s2_mix)
            scaler.scale(0.25 * u_w * loss_s2).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            sup_s += loss_sup.item()
            fp_s += loss_fp.item()
            st_s += 0.5 * (loss_s1.item() + loss_s2.item())
            cov_s += float(mask_w.mean().item()) * 100.0

        scheduler.step()
        val_res = evaluate_model(model, val_loader, device=device)
        n = len(labeled_loader)
        history["sup_loss"].append(sup_s / n)
        history["fp_loss"].append(fp_s / n)
        history["strong_loss"].append(st_s / n)
        history["u_weight"].append(u_w)
        history["conf_coverage"].append(cov_s / n)
        history["val_dice"].append(val_res["dice"])
        history["val_iou"].append(val_res["iou"])

        if val_res["dice"] > best_dice:
            best_dice, best_epoch = val_res["dice"], ep
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_path)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(
                f"  Epoch {ep:02d}/{epochs} | Sup: {sup_s/n:.4f} | FP: {fp_s/n:.4f} | "
                f"Strong2x: {st_s/n:.4f} (w={u_w:.2f}) | ConfPx(>=0.90): {cov_s/n:.1f}% | "
                f"Val Dice: {val_res['dice']:.4f} | Best: {best_dice:.4f} (ep {best_epoch})"
            )

    return history, best_dice, best_epoch, time.time() - t_start
