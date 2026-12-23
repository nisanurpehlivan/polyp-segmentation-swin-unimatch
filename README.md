# Uncertainty-Aware Semi-Supervised Colorectal Polyp Segmentation (Swin-Tiny + UniMatch CVPR 2023)

**Authors:** Nisanur Pehlivan (`152120221054`), Pelin Özer (`152120231100`)  
**Institution:** Eskişehir Osmangazi University — Deep Learning Course Final Project  
**Dataset:** [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) (1,000 real colonoscopy polyp image–mask pairs)

---

## Highlights
- **8-Model Controlled Benchmark** comparing **CNN (`Standard U-Net`, `Attn-ResUNet` ResNet-34)** vs. **Hierarchical Vision Transformer (`Attn-SwinUNet` Swin-Tiny)**, **BCE vs. Compound Focal-Tversky Loss**, and **Supervised vs. Mean Teacher (NeurIPS 2017) vs. UniMatch (CVPR 2023)**.
- **Beats a 100%-Labeled CNN Oracle Using 5× Fewer Labels:** With only **20% labeled training images (140 frames)** + **80% unlabeled (560 frames)**, our flagship **`UniMatch + Attn-SwinUNet`** achieves **`0.9069` Test Dice (`0.8501` IoU)** — outperforming Supervised Swin-Tiny (`+1.23%`, Wilcoxon $p = 6.41 \times 10^{-5}$) and the 100%-labeled CNN Oracle (`0.8825`, $+2.43\%$, $p = 1.64 \times 10^{-2}$) while running in real time at **`40.8 FPS`** on an RTX 3050 Ti (4 GB VRAM).
- **Explainable AI (XAI) & Clinical Uncertainty Quantification:** Stage-4 **Swin-Tiny Grad-CAM** focuses **`47.11×`** stronger inside polyps than mucosa; **15-pass MC Dropout** achieves **`ECE = 0.0119`**, **`Spearman r = 0.4309` ($p = 3.71 \times 10^{-8}$)** error correlation, and raises automated Dice from **`0.9065 → 0.9402` (`+3.37%`)** when deferring the top 20% most uncertain frames to clinicians.

---

## Held-Out Test Set Benchmark ($N = 150$, Kvasir-SEG)

| Model | Test Dice (95% CI) | Test IoU | Precision | Recall | Small (`<5%`) | Medium (`5–15%`) | Large (`>15%`) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Scratch U-Net (20% L) | `0.6483` `[0.6018, 0.6926]` | `0.5378` | `0.7098` | `0.7274` | `0.3716` | `0.7170` | `0.7317` | `174.0` |
| Attn-ResUNet BCE (20% L) | `0.8746` `[0.8449, 0.9003]` | `0.8071` | `0.8922` | `0.9059` | `0.7836` | `0.8998` | `0.8986` | `99.8` |
| Attn-ResUNet Sup (20% L) | `0.8782` `[0.8498, 0.9027]` | `0.8117` | `0.8876` | `0.9165` | `0.8081` | `0.9038` | `0.8885` | `123.1` |
| Mean Teacher ResUNet (20%L+80%U) | `0.8669` `[0.8406, 0.8913]` | `0.7935` | `0.8591` | `0.9272` | `0.8308` | `0.8697` | `0.8858` | `116.6` |
| Oracle Attn-ResUNet (100% L) | `0.8825` `[0.8526, 0.9082]` | `0.8204` | `0.9029` | `0.9093` | `0.8348` | `0.8854` | `0.9086` | `83.9` |
| UniMatch ResUNet (20%L+80%U) | `0.8846` `[0.8592, 0.9054]` | `0.8166` | `0.8946` | `0.9125` | `0.8483` | `0.9034` | `0.8827` | `80.8` |
| Attn-SwinUNet Sup (20% L) | `0.8945` `[0.8723, 0.9144]` | `0.8312` | `0.9020` | `0.9202` | **`0.8660`** | `0.9118` | `0.8898` | `15.4` |
| **UniMatch Swin-Tiny (20%L+80%U)** | **`0.9069`** `[0.8848, 0.9265]` | **`0.8501`** | **`0.9271`** | `0.9178` | `0.8587` | **`0.9258`** | **`0.9122`** | **`40.8`** |

![8-Model Test Benchmark](figures/fig04_test_benchmark.png)

![Flagship XAI: Attention Gates and Swin-Tiny Grad-CAM](figures/fig06_xai_attention_gradcam.png)

![MC Dropout Uncertainty, Selective Prediction, and Calibration](figures/fig07_uncertainty_calibration.png)

### Local Clinical Viewer UI (`python app.py`)
![Clinical Endoscopy Segmentation Viewer](figures/fig09_clinical_viewer_ui.png)

---

## Repository Structure
```text
.
├── app.py                                                  # Local GPU inference server for the clinical viewer UI (zero extra web deps)
├── web/                                                    # Minimalist clinical endoscopy viewer (HTML/CSS/Canvas JS)
├── main.py                                                 # CLI entrypoint (train / train_all / eval)
├── src/
│   ├── datasets.py                                         # Kvasir-SEG download, JPEG cleaning, stratified splits, CutMix/dual-view
│   ├── models.py                                           # StandardUNet, AttnResUNet (ResNet-34), AttnSwinUNet (Swin-Tiny ViT)
│   ├── losses.py                                           # BCEOnlyLoss, CompoundSegLoss (BCE+Dice+FocalTversky), UniMatch BCE
│   ├── trainers.py                                         # Supervised, Mean Teacher (NeurIPS'17), UniMatch (CVPR'23)
│   └── evaluation.py                                       # Bootstrap CIs, Swin Grad-CAM, MC Dropout Uncertainty & ECE
├── 152120221054_152120231100_Deep_Learning_Project.ipynb   # Complete executed Jupyter Notebook with all outputs & figures
├── figures/                                                # High-resolution publication figures (fig01–fig09) & architecture diagram
├── experiment_results.json                                 # Verified quantitative metrics across all 8 models
├── requirements.txt
└── .gitignore
```

## Quick Start
```bash
pip install -r requirements.txt

# 1. Launch Interactive Clinical Viewer UI (http://127.0.0.1:8000)
python app.py

# 2. Train Flagship Model (Exp 8: UniMatch CVPR 2023 + Swin-Tiny, auto-downloads Kvasir-SEG)
python main.py --mode train --exp exp8 --epochs 35

# 3. Train all 8 benchmark experiments from scratch & run full evaluation
python main.py --mode train_all

# 4. Evaluate existing checkpoints + 15-pass MC Dropout uncertainty
python main.py --mode eval --mc-passes 15
```
