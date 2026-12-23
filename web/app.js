/* Clinical Endoscopy Segmentation Viewer — Client Logic */
const state = {
  view: "overlay",
  mcPasses: 8,
  threshold: 0.50,
  opacity: 0.35,
  showGt: true,
  sampleId: null,
  uploadedB64: null,
  uploadedName: null,
  busy: false,
  result: null,
  imgInput: null,
  imgUnc: null,
  imgCam: null,
  probBytes: null,  // Uint8Array (256*256)
  gtBytes: null,    // Uint8Array (256*256) or null
};

const els = {
  deviceLabel: document.getElementById("device-label"),
  sampleSelect: document.getElementById("sample-select"),
  modelSelect: document.getElementById("model-select"),
  fileInput: document.getElementById("file-input"),
  dropzone: document.getElementById("dropzone"),
  dropzoneTitle: document.getElementById("dropzone-title"),
  inlineError: document.getElementById("inline-error"),
  exportBtn: document.getElementById("export-btn"),
  loadingBar: document.getElementById("loading-bar"),
  singleView: document.getElementById("single-view"),
  quadView: document.getElementById("quad-view"),
  mainCanvas: document.getElementById("main-canvas"),
  qInput: document.getElementById("q-input"),
  qOverlay: document.getElementById("q-overlay"),
  qUncertainty: document.getElementById("q-uncertainty"),
  qGradcam: document.getElementById("q-gradcam"),
  qUncCaption: document.getElementById("q-unc-caption"),
  threshWrap: document.getElementById("thresh-wrap"),
  threshSlider: document.getElementById("thresh-slider"),
  threshVal: document.getElementById("thresh-val"),
  opacityWrap: document.getElementById("opacity-wrap"),
  opacitySlider: document.getElementById("opacity-slider"),
  opacityVal: document.getElementById("opacity-val"),
  gtToggleWrap: document.getElementById("gt-toggle-wrap"),
  gtToggle: document.getElementById("gt-toggle"),
  scaleLegend: document.getElementById("scale-legend"),
  scaleBar: document.getElementById("scale-bar"),
  scaleMaxLabel: document.getElementById("scale-max-label"),
  legendPred: document.getElementById("legend-pred"),
  legendGt: document.getElementById("legend-gt"),
  frameCaption: document.getElementById("frame-caption"),
  triageBadge: document.getElementById("triage-badge"),
  mArea: document.getElementById("m-area"),
  mUnc: document.getElementById("m-unc"),
  mLatency: document.getElementById("m-latency"),
  gtBlock: document.getElementById("gt-block"),
  mDice: document.getElementById("m-dice"),
  mIou: document.getElementById("m-iou"),
  mPr: document.getElementById("m-pr"),
};

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

function extractGrayBytes(img) {
  const off = document.createElement("canvas");
  off.width = 256;
  off.height = 256;
  const ctx = off.getContext("2d");
  ctx.drawImage(img, 0, 0, 256, 256);
  const data = ctx.getImageData(0, 0, 256, 256).data;
  const out = new Uint8Array(256 * 256);
  for (let i = 0; i < out.length; i++) {
    out[i] = data[i * 4];
  }
  return out;
}

function setControlsDisabled(disabled) {
  state.busy = disabled;
  els.sampleSelect.disabled = disabled;
  els.modelSelect.disabled = disabled;
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.disabled = disabled;
  });
  els.loadingBar.hidden = !disabled;
}

function showError(msg) {
  if (!msg) {
    els.inlineError.hidden = true;
    els.inlineError.textContent = "";
  } else {
    els.inlineError.textContent = msg;
    els.inlineError.hidden = false;
  }
}

function updateContextControls() {
  const v = state.view;
  const hasGt = Boolean(state.gtBytes);
  const isOverlayLike = v === "overlay" || v === "quad";
  const isMask = v === "mask";
  const isHeatmap = v === "uncertainty" || v === "gradcam";

  // Show only controls that visually affect the active view
  els.threshWrap.hidden = isHeatmap;
  els.opacityWrap.hidden = !isOverlayLike;
  els.gtToggleWrap.hidden = !(isOverlayLike && hasGt);

  // Show relevant colormap scale bar for heatmaps
  els.scaleLegend.hidden = !isHeatmap;
  if (v === "uncertainty") {
    els.scaleBar.className = "scale-bar inferno";
    els.scaleMaxLabel.textContent = "High entropy (ln 2)";
  } else if (v === "gradcam") {
    els.scaleBar.className = "scale-bar turbo";
    els.scaleMaxLabel.textContent = "High activation";
  }

  // Single-view legend swatches only when contours are actually rendered
  els.legendPred.hidden = v !== "overlay";
  els.legendGt.hidden = !(v === "overlay" && hasGt && state.showGt);

  // Caption clarity per view
  if (state.result) {
    const modelShort = (els.modelSelect.options[els.modelSelect.selectedIndex]?.textContent || "").split(" · ")[0];
    if (v === "overlay") {
      els.frameCaption.textContent = modelShort;
    } else if (v === "mask") {
      els.frameCaption.textContent = `Binary mask (p ≥ ${state.threshold.toFixed(2)}) · ${modelShort}`;
    } else if (v === "uncertainty") {
      const modeTxt = state.result.mc_passes > 1 ? `${state.result.mc_passes}× MC Dropout` : "Single-pass";
      els.frameCaption.textContent = `Predictive entropy (${modeTxt}) · ${modelShort}`;
    } else if (v === "gradcam") {
      els.frameCaption.textContent = `Encoder Grad-CAM focus · ${modelShort}`;
    }
  }
}

function renderOverlayToCanvas(canvas, drawSize) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, drawSize, drawSize);
  if (!state.imgInput) return;

  const off = document.createElement("canvas");
  off.width = 256;
  off.height = 256;
  const octx = off.getContext("2d");
  octx.drawImage(state.imgInput, 0, 0, 256, 256);

  if (state.probBytes) {
    const imgData = octx.getImageData(0, 0, 256, 256);
    const px = imgData.data;
    const thr = Math.round(state.threshold * 255);
    const alpha = state.opacity;
    const bin = new Uint8Array(256 * 256);

    for (let i = 0; i < bin.length; i++) {
      if (state.probBytes[i] >= thr) {
        bin[i] = 1;
        const j = i * 4;
        px[j] = Math.round(px[j] * (1 - alpha) + 16 * alpha);
        px[j + 1] = Math.round(px[j + 1] * (1 - alpha) + 185 * alpha);
        px[j + 2] = Math.round(px[j + 2] * (1 - alpha) + 129 * alpha);
      }
    }

    // Crisp predicted boundary contour
    for (let y = 1; y < 255; y++) {
      for (let x = 1; x < 255; x++) {
        const idx = y * 256 + x;
        if (bin[idx] === 1 && (!bin[idx - 1] || !bin[idx + 1] || !bin[idx - 256] || !bin[idx + 256])) {
          const j = idx * 4;
          px[j] = 16;
          px[j + 1] = 215;
          px[j + 2] = 148;
        }
      }
    }

    // Optional dashed expert GT contour
    if (state.gtBytes && state.showGt) {
      for (let y = 1; y < 255; y++) {
        for (let x = 1; x < 255; x++) {
          const idx = y * 256 + x;
          if (state.gtBytes[idx] > 127) {
            const isEdge =
              state.gtBytes[idx - 1] <= 127 ||
              state.gtBytes[idx + 1] <= 127 ||
              state.gtBytes[idx - 256] <= 127 ||
              state.gtBytes[idx + 256] <= 127;
            if (isEdge && (x + y) % 6 < 4) {
              const j = idx * 4;
              px[j] = 245;
              px[j + 1] = 178;
              px[j + 2] = 22;
            }
          }
        }
      }
    }
    octx.putImageData(imgData, 0, 0);
  }

  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, 0, 0, drawSize, drawSize);
}

function renderMaskToCanvas(canvas, drawSize) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, drawSize, drawSize);
  if (!state.probBytes) return;

  const off = document.createElement("canvas");
  off.width = 256;
  off.height = 256;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(256, 256);
  const px = imgData.data;
  const thr = Math.round(state.threshold * 255);

  for (let i = 0; i < state.probBytes.length; i++) {
    const v = state.probBytes[i] >= thr ? 245 : Math.round(state.probBytes[i] * 0.22);
    const j = i * 4;
    px[j] = v;
    px[j + 1] = v;
    px[j + 2] = v;
    px[j + 3] = 255;
  }
  octx.putImageData(imgData, 0, 0);
  ctx.drawImage(off, 0, 0, drawSize, drawSize);
}

function recomputeLiveThresholdMetrics() {
  if (!state.probBytes) return;
  const thr = Math.round(state.threshold * 255);
  let predSum = 0;
  let tp = 0, fp = 0, fn = 0;
  const hasGt = Boolean(state.gtBytes);

  for (let i = 0; i < state.probBytes.length; i++) {
    const p = state.probBytes[i] >= thr ? 1 : 0;
    predSum += p;
    if (hasGt) {
      const g = state.gtBytes[i] > 127 ? 1 : 0;
      if (p && g) tp++;
      else if (p && !g) fp++;
      else if (!p && g) fn++;
    }
  }

  const areaPct = (predSum / (256 * 256)) * 100;
  els.mArea.textContent = `${areaPct.toFixed(2)}%`;

  if (hasGt) {
    const eps = 1e-7;
    const dice = (2 * tp + eps) / (2 * tp + fp + fn + eps);
    const iou = (tp + eps) / (tp + fp + fn + eps);
    const prec = (tp + eps) / (tp + fp + eps);
    const rec = (tp + eps) / (tp + fn + eps);
    els.mDice.textContent = dice.toFixed(4);
    els.mIou.textContent = iou.toFixed(4);
    els.mPr.textContent = `${prec.toFixed(3)} / ${rec.toFixed(3)}`;
  }
}

function renderViewport() {
  const isQuad = state.view === "quad";
  els.singleView.hidden = isQuad;
  els.quadView.hidden = !isQuad;
  updateContextControls();

  if (!state.imgInput) return;

  if (isQuad) {
    els.qInput.getContext("2d").drawImage(state.imgInput, 0, 0, 256, 256);
    renderOverlayToCanvas(els.qOverlay, 256);
    if (state.imgUnc) els.qUncertainty.getContext("2d").drawImage(state.imgUnc, 0, 0, 256, 256);
    if (state.imgCam) els.qGradcam.getContext("2d").drawImage(state.imgCam, 0, 0, 256, 256);
    return;
  }

  const ctx = els.mainCanvas.getContext("2d");
  if (state.view === "overlay") {
    renderOverlayToCanvas(els.mainCanvas, 512);
  } else if (state.view === "mask") {
    renderMaskToCanvas(els.mainCanvas, 512);
  } else if (state.view === "uncertainty" && state.imgUnc) {
    ctx.drawImage(state.imgUnc, 0, 0, 512, 512);
  } else if (state.view === "gradcam" && state.imgCam) {
    ctx.drawImage(state.imgCam, 0, 0, 512, 512);
  }
}

async function runInference() {
  if (state.busy || (!state.sampleId && !state.uploadedB64)) return;
  showError(null);
  setControlsDisabled(true);

  try {
    const payload = {
      model_id: els.modelSelect.value,
      threshold: state.threshold,
      mc_passes: state.mcPasses,
    };
    if (state.uploadedB64) {
      payload.image_b64 = state.uploadedB64;
    } else {
      payload.sample_id = state.sampleId;
    }

    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Inference failed");

    state.result = data;
    const [imgIn, imgProb, imgUnc, imgCam] = await Promise.all([
      loadImage(data.input_png),
      loadImage(data.prob_png),
      loadImage(data.uncertainty_png),
      loadImage(data.gradcam_png),
    ]);
    state.imgInput = imgIn;
    state.probBytes = extractGrayBytes(imgProb);
    state.imgUnc = imgUnc;
    state.imgCam = imgCam;
    state.gtBytes = data.gt_mask_png ? extractGrayBytes(await loadImage(data.gt_mask_png)) : null;

    els.mUnc.textContent = data.uncertainty_score.toFixed(3);
    els.mLatency.textContent = `${data.latency_ms.toFixed(1)} ms (${data.mc_passes}×)`;
    els.triageBadge.textContent = data.triage_label;
    els.triageBadge.className = `triage-badge ${data.triage_level}`;
    els.triageBadge.hidden = false;

    els.qUncCaption.textContent =
      data.mc_passes > 1 ? `Predictive Entropy (${data.mc_passes}× MC)` : "Predictive Entropy (1×)";

    els.gtBlock.hidden = !state.gtBytes;
    els.exportBtn.disabled = false;

    recomputeLiveThresholdMetrics();
    renderViewport();
  } catch (err) {
    showError(`Inference error: ${err.message}`);
  } finally {
    setControlsDisabled(false);
  }
}

function handleFileSelection(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showError("Please select a valid JPEG, PNG, or WebP image.");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    state.uploadedB64 = reader.result;
    state.uploadedName = file.name;
    state.sampleId = null;

    // Show & select custom option cleanly while uploaded image is active
    const customOpt = els.sampleSelect.querySelector('option[value="__custom__"]');
    if (customOpt) {
      customOpt.hidden = false;
      customOpt.textContent = `Uploaded · ${file.name}`;
      els.sampleSelect.value = "__custom__";
    }
    els.dropzoneTitle.textContent = file.name;
    runInference();
  };
  reader.readAsDataURL(file);
}

function exportBinaryMask() {
  if (!state.probBytes) return;
  const off = document.createElement("canvas");
  off.width = 256;
  off.height = 256;
  const ctx = off.getContext("2d");
  const imgData = ctx.createImageData(256, 256);
  const thr = Math.round(state.threshold * 255);
  for (let i = 0; i < state.probBytes.length; i++) {
    const v = state.probBytes[i] >= thr ? 255 : 0;
    const j = i * 4;
    imgData.data[j] = v;
    imgData.data[j + 1] = v;
    imgData.data[j + 2] = v;
    imgData.data[j + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  const a = document.createElement("a");
  a.href = off.toDataURL("image/png");
  a.download = `polyp_mask_${state.result?.model_id || "pred"}_t${Math.round(state.threshold * 100)}.png`;
  a.click();
}

async function init() {
  try {
    const resp = await fetch("/api/info");
    const info = await resp.json();

    const shortGpu = info.gpu_name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "");
    els.deviceLabel.textContent = `${info.device} · ${shortGpu}`;

    info.models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      const shortName = m.name.replace(" (20% L + 80% U)", " (20%L+80%U)").replace(" Supervised", " Sup");
      opt.textContent = `${shortName} · ${m.test_dice.toFixed(3)}`;
      els.modelSelect.appendChild(opt);
    });

    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Uploaded frame";
    customOpt.disabled = true;
    customOpt.hidden = true;
    els.sampleSelect.appendChild(customOpt);

    info.samples.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.label;
      els.sampleSelect.appendChild(opt);
    });

    // View tabs
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((b) => {
          b.classList.remove("is-active");
          b.setAttribute("aria-selected", "false");
        });
        btn.classList.add("is-active");
        btn.setAttribute("aria-selected", "true");
        state.view = btn.dataset.view;
        renderViewport();
      });
    });

    // MC Dropout pass selector — triggers inference immediately on click
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextMc = parseInt(btn.dataset.mc, 10);
        if (nextMc === state.mcPasses || state.busy) return;
        document.querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.remove("is-active");
          b.setAttribute("aria-checked", "false");
        });
        btn.classList.add("is-active");
        btn.setAttribute("aria-checked", "true");
        state.mcPasses = nextMc;
        runInference();
      });
    });

    els.sampleSelect.addEventListener("change", () => {
      if (!els.sampleSelect.value || els.sampleSelect.value === "__custom__") return;
      state.sampleId = els.sampleSelect.value;
      state.uploadedB64 = null;
      state.uploadedName = null;
      customOpt.hidden = true;
      els.dropzoneTitle.textContent = "Choose frame or drop image";
      runInference();
    });

    els.modelSelect.addEventListener("change", () => runInference());
    els.exportBtn.addEventListener("click", exportBinaryMask);

    els.threshSlider.addEventListener("input", () => {
      state.threshold = parseFloat(els.threshSlider.value);
      els.threshVal.textContent = state.threshold.toFixed(2);
      recomputeLiveThresholdMetrics();
      renderViewport();
    });

    els.opacitySlider.addEventListener("input", () => {
      state.opacity = parseInt(els.opacitySlider.value, 10) / 100;
      els.opacityVal.textContent = `${els.opacitySlider.value}%`;
      renderViewport();
    });

    els.gtToggle.addEventListener("change", () => {
      state.showGt = els.gtToggle.checked;
      renderViewport();
    });

    els.fileInput.addEventListener("change", (e) => {
      handleFileSelection(e.target.files[0]);
      e.target.value = "";
    });
    els.dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
    els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("is-dragover"));
    els.dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("is-dragover");
      if (e.dataTransfer.files.length > 0) handleFileSelection(e.dataTransfer.files[0]);
    });

    if (info.samples.length > 0) {
      state.sampleId = info.samples[0].id;
      els.sampleSelect.value = state.sampleId;
      await runInference();
    }
  } catch (err) {
    showError(`Failed to initialize server connection: ${err.message}`);
  }
}

init();
