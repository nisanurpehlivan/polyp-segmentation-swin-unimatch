"""Minimalist Clinical Endoscopy Segmentation Workstation — Local Inference Server.

Zero external web dependencies (uses Python stdlib ThreadingHTTPServer + PyTorch).
Run:
    python app.py
Then open http://127.0.0.1:8000 in any browser.
"""

import argparse
import base64
import io
import json
import mimetypes
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.datasets import IMG_SIZE, load_and_split_kvasir, normalize_img
from src.evaluation import compute_per_image_metrics
from src.models import AttnResUNet, AttnSwinUNet, StandardUNet

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
CKPT_DIR = BASE_DIR / "checkpoints"
DATA_DIR = BASE_DIR / "data" / "Kvasir-SEG"

MODEL_REGISTRY = [
    {"id": "exp8", "name": "UniMatch Swin-Tiny (20% L + 80% U)", "tag": "Recommended", "cls": AttnSwinUNet, "kwargs": {"pretrained": False}, "ckpt": "exp8_unimatch_swinunet_20L_80U.pt", "test_dice": 0.9069},
    {"id": "exp7", "name": "Attn-SwinUNet Supervised (20% L)", "tag": "ViT Baseline", "cls": AttnSwinUNet, "kwargs": {"pretrained": False}, "ckpt": "exp7_attnswinunet_sup_20.pt", "test_dice": 0.8945},
    {"id": "exp6", "name": "UniMatch Attn-ResUNet (20% L + 80% U)", "tag": "CNN SSL", "cls": AttnResUNet, "kwargs": {"pretrained": False}, "ckpt": "exp6_unimatch_resunet_20L_80U.pt", "test_dice": 0.8846},
    {"id": "exp5", "name": "Oracle Attn-ResUNet (100% L)", "tag": "Full Labels", "cls": AttnResUNet, "kwargs": {"pretrained": False}, "ckpt": "exp5_attnresunet_oracle_100.pt", "test_dice": 0.8825},
    {"id": "exp3", "name": "Attn-ResUNet Supervised (20% L)", "tag": "CNN Baseline", "cls": AttnResUNet, "kwargs": {"pretrained": False}, "ckpt": "exp3_attnresunet_sup_20.pt", "test_dice": 0.8782},
    {"id": "exp4", "name": "Mean Teacher ResUNet (20% L + 80% U)", "tag": "EMA SSL", "cls": AttnResUNet, "kwargs": {"pretrained": False}, "ckpt": "exp4_meanteacher_20L_80U.pt", "test_dice": 0.8669},
    {"id": "exp2", "name": "Attn-ResUNet BCE-Only (20% L)", "tag": "Loss Ablation", "cls": AttnResUNet, "kwargs": {"pretrained": False}, "ckpt": "exp2_attnresunet_bce_20.pt", "test_dice": 0.8746},
    {"id": "exp1", "name": "Standard U-Net Scratch (20% L)", "tag": "Lower Bound", "cls": StandardUNet, "kwargs": {}, "ckpt": "exp1_unet_scratch_20.pt", "test_dice": 0.6483},
]


def array_to_b64_png(arr: np.ndarray, mode: str = "RGB") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def colorize_map(arr_01: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(np.clip(arr_01, 0.0, 1.0))
    return (rgba[:, :, :3] * 255).astype(np.uint8)


class InferenceEngine:
    """Thread-safe GPU inference engine with single-model VRAM caching (4 GB GPU safe)."""

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda"
        self.lock = threading.Lock()
        self.active_model_id = None
        self.active_model = None
        self.available_models = [m for m in MODEL_REGISTRY if (CKPT_DIR / m["ckpt"]).exists()]

        # Load curated held-out test samples if Kvasir-SEG exists locally
        self.samples = {}
        self.sample_list = []
        if (DATA_DIR / "images").exists():
            images, masks, eda_df, splits = load_and_split_kvasir(DATA_DIR, img_size=IMG_SIZE, seed=42)
            test_indices = splits["test"]
            test_sub = eda_df.loc[test_indices].copy()
            test_sub["ds_idx"] = test_indices

            # Pick 8 representative unseen test cases spanning Small, Medium, Large, and tiny edge case
            picks = []
            small_s = test_sub[test_sub["size_group"] == "Small (<5%)"].sort_values("polyp_area_pct")
            med_s = test_sub[test_sub["size_group"] == "Medium (5-15%)"].sort_values("polyp_area_pct")
            large_s = test_sub[test_sub["size_group"] == "Large (>15%)"].sort_values("polyp_area_pct")

            candidates = [
                ("Small · 1", small_s.iloc[len(small_s) // 2]),
                ("Small · 2", small_s.iloc[int(len(small_s) * 0.8)]),
                ("Small · Microscopic", small_s.iloc[0]),
                ("Medium · 1", med_s.iloc[len(med_s) // 3]),
                ("Medium · 2", med_s.iloc[(2 * len(med_s)) // 3]),
                ("Large · 1", large_s.iloc[len(large_s) // 3]),
                ("Large · 2", large_s.iloc[(2 * len(large_s)) // 3]),
                ("Multi-Region", test_sub[test_sub["num_regions"] > 1].iloc[0] if (test_sub["num_regions"] > 1).any() else med_s.iloc[0]),
            ]
            seen = set()
            for label, row in candidates:
                ds_i = int(row["ds_idx"])
                if ds_i in seen:
                    continue
                seen.add(ds_i)
                sid = f"test_{ds_i}"
                self.samples[sid] = {
                    "id": sid,
                    "label": f"{label} ({row['polyp_area_pct']:.1f}% area)",
                    "filename": row["filename"],
                    "size_group": row["size_group"],
                    "area_pct": float(row["polyp_area_pct"]),
                    "image": images[ds_i],
                    "mask": masks[ds_i],
                }
                self.sample_list.append({
                    "id": sid,
                    "label": self.samples[sid]["label"],
                    "filename": row["filename"],
                    "size_group": row["size_group"],
                    "area_pct": float(row["polyp_area_pct"]),
                })

    def _get_model(self, model_id: str):
        if self.active_model_id == model_id and self.active_model is not None:
            return self.active_model
        spec = next((m for m in self.available_models if m["id"] == model_id), None)
        if spec is None:
            raise ValueError(f"Model '{model_id}' not found or checkpoint missing.")
        if self.active_model is not None:
            del self.active_model
            self.active_model = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        net = spec["cls"](**spec["kwargs"]).to(self.device)
        net.load_state_dict(torch.load(CKPT_DIR / spec["ckpt"], map_location=self.device, weights_only=True))
        net.eval()
        self.active_model = net
        self.active_model_id = model_id
        return net

    def _compute_gradcam(self, model, img_t: torch.Tensor) -> np.ndarray:
        activations, gradients = [], []

        def fwd_h(_m, _i, out):
            activations.append(out)

        def bwd_h(_m, _gi, gout):
            gradients.append(gout[0])

        if isinstance(model, AttnSwinUNet):
            target_layer = model.swin_s4
            is_nhwc = True
        elif isinstance(model, AttnResUNet):
            target_layer = model.enc4
            is_nhwc = False
        else:
            target_layer = model.bottleneck
            is_nhwc = False

        hf = target_layer.register_forward_hook(fwd_h)
        hb = target_layer.register_full_backward_hook(bwd_h)
        try:
            model.eval()
            model.zero_grad()
            x = img_t.unsqueeze(0).to(self.device)
            logits = model(x)
            probs = torch.sigmoid(logits)
            score = (logits * (probs > 0.5).float().detach()).sum()
            if score.item() == 0.0:
                score = logits.mean()
            score.backward()
        finally:
            hf.remove()
            hb.remove()

        act = activations[0][0]
        grad = gradients[0][0]
        if is_nhwc:
            act = act.permute(2, 0, 1)
            grad = grad.permute(2, 0, 1)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(dim=0, keepdim=True).unsqueeze(0))
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def predict(self, model_id: str, rgb_img: np.ndarray, gt_mask: np.ndarray = None,
                threshold: float = 0.5, mc_passes: int = 8) -> dict:
        with self.lock:
            model = self._get_model(model_id)
            if rgb_img.shape[:2] != (IMG_SIZE, IMG_SIZE):
                rgb_img = np.array(Image.fromarray(rgb_img).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.uint8)
            img_t = normalize_img(torch.from_numpy(rgb_img).permute(2, 0, 1).float() / 255.0)
            x = img_t.unsqueeze(0).to(self.device)

            t0 = time.perf_counter()
            supports_mc = hasattr(model, "enable_mc_dropout") and mc_passes > 1
            if supports_mc:
                model.enable_mc_dropout()
                pass_probs = []
                with torch.no_grad():
                    for _ in range(mc_passes):
                        with torch.amp.autocast("cuda", enabled=self.use_amp):
                            p = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()
                        pass_probs.append(p)
                model.eval()
                prob_map = np.stack(pass_probs, axis=0).mean(axis=0)
            else:
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.use_amp):
                    prob_map = torch.sigmoid(model(x))[0, 0].float().cpu().numpy()

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - t0) * 1000.0

            # Predictive entropy map + structure-normalized uncertainty score
            p_clip = np.clip(prob_map, 1e-6, 1.0 - 1e-6)
            ent_map = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
            pred_bin = (prob_map >= threshold).astype(np.float32)
            polyp_area_pct = float(pred_bin.mean()) * 100.0
            norm_unc = float(ent_map.sum() / (pred_bin.sum() + 150.0))

            if norm_unc < 0.75:
                triage_level, triage_label = "low", "Low uncertainty"
            elif norm_unc < 1.60:
                triage_level, triage_label = "moderate", "Moderate — inspect margins"
            else:
                triage_level, triage_label = "high", "High uncertainty — clinician review"

            # Grad-CAM visualization
            cam_map = self._compute_gradcam(model, img_t)
            cam_rgb = colorize_map(cam_map, "turbo")
            cam_blend = (0.52 * rgb_img.astype(np.float32) + 0.48 * cam_rgb.astype(np.float32)).astype(np.uint8)

            # Uncertainty heatmap (scaled to max theoretical binary entropy ln(2) ≈ 0.693)
            unc_rgb = colorize_map(ent_map / 0.6931, "inferno")

            gt_metrics = None
            gt_b64 = None
            if gt_mask is not None:
                m = compute_per_image_metrics(prob_map[None, ...], gt_mask[None, ...], thresh=threshold)
                gt_metrics = {
                    "dice": round(float(m["dice"][0]), 4),
                    "iou": round(float(m["iou"][0]), 4),
                    "precision": round(float(m["precision"][0]), 4),
                    "recall": round(float(m["recall"][0]), 4),
                }
                gt_b64 = array_to_b64_png((gt_mask * 255).astype(np.uint8), mode="L")

            return {
                "model_id": model_id,
                "latency_ms": round(latency_ms, 1),
                "mc_passes": mc_passes if supports_mc else 1,
                "polyp_area_pct": round(polyp_area_pct, 2),
                "uncertainty_score": round(norm_unc, 3),
                "triage_level": triage_level,
                "triage_label": triage_label,
                "gt_metrics": gt_metrics,
                "input_png": array_to_b64_png(rgb_img, mode="RGB"),
                "prob_png": array_to_b64_png(np.round(prob_map * 255.0).astype(np.uint8), mode="L"),
                "uncertainty_png": array_to_b64_png(unc_rgb, mode="RGB"),
                "gradcam_png": array_to_b64_png(cam_blend, mode="RGB"),
                "gt_mask_png": gt_b64,
            }


ENGINE: InferenceEngine = None


class ClinicalViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Quiet clean request logging
        print(f"[{self.log_date_time_string()}] {format % args}")

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, rel_path: str):
        safe_path = (WEB_DIR / rel_path.lstrip("/")).resolve()
        if not str(safe_path).startswith(str(WEB_DIR.resolve())) or not safe_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        mime, _ = mimetypes.guess_type(str(safe_path))
        data = safe_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8" if (mime or "").startswith("text") or mime == "application/javascript" else (mime or "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            return self._serve_file("index.html")
        if path.startswith("/static/"):
            return self._serve_file(path[len("/static/"):])
        if path == "/api/info":
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            return self._send_json({
                "device": str(ENGINE.device).upper(),
                "gpu_name": gpu_name,
                "models": [
                    {"id": m["id"], "name": m["name"], "tag": m["tag"], "test_dice": m["test_dice"]}
                    for m in ENGINE.available_models
                ],
                "samples": ENGINE.sample_list,
            })
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            model_id = req.get("model_id", "exp8")
            threshold = float(req.get("threshold", 0.5))
            mc_passes = int(req.get("mc_passes", 8))
            sample_id = req.get("sample_id")
            image_b64 = req.get("image_b64")

            gt_mask = None
            if sample_id and sample_id in ENGINE.samples:
                rgb = ENGINE.samples[sample_id]["image"]
                gt_mask = ENGINE.samples[sample_id]["mask"]
            elif image_b64:
                if "," in image_b64:
                    image_b64 = image_b64.split(",", 1)[1]
                img_bytes = base64.b64decode(image_b64)
                rgb = np.array(Image.open(io.BytesIO(img_bytes)).convert("RGB"), dtype=np.uint8)
            else:
                return self._send_json({"error": "Provide either sample_id or image_b64."}, status=400)

            res = ENGINE.predict(model_id=model_id, rgb_img=rgb, gt_mask=gt_mask, threshold=threshold, mc_passes=mc_passes)
            return self._send_json(res)
        except Exception as exc:
            return self._send_json({"error": str(exc)}, status=500)


def main():
    global ENGINE
    parser = argparse.ArgumentParser(description="Colonoscopy Polyp Segmentation Local Viewer")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    print("Initializing PyTorch inference engine...")
    ENGINE = InferenceEngine()
    print(f"Device: {ENGINE.device} | Available checkpoints: {len(ENGINE.available_models)} | Test samples: {len(ENGINE.sample_list)}")

    server = ThreadingHTTPServer((args.host, args.port), ClinicalViewerHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"Viewer ready at {url}  (Press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
