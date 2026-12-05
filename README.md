# RadiaSense — Explainable Diagnostic Imaging Assistant

> **Non-Diagnostic Educational Disclaimer:** RadiaSense is an open-source educational and explainable-AI (XAI) demonstration tool. Its fallback and backbone weights are **not** clinically trained or cleared for medical use and **must never** be used for diagnosis, triage, or treatment decisions.

RadiaSense is a local, out-of-the-box Streamlit web application for exploring **CNN Grad-CAM** and **Vision Transformer (ViT) Patch-Attention** heatmaps on medical-style X-Ray and Brain MRI scans—without paid APIs or manual dataset downloads.

---

## Features

- **Zero-Setup Synthetic Imaging Generator:** Ships with 4 anatomically inspired synthetic grayscale scans (Chest X-Ray normal/opacity and Brain MRI normal/lesion) so you can test immediately on first launch.
- **Custom Image Upload:** Supports `PNG`, `JPG`, and `JPEG` uploads (including 16-bit grayscale and transparent RGBA PNGs) processed 100% locally.
- **Dual Explainable AI Modes:**
  - **CNN Mode (`LightweightResNetCNN` / `timm` ResNet-18):** Real-time PyTorch hook-based **Grad-CAM** highlighting spatial regions supporting a selected class.
  - **ViT Mode (`LightweightViT` / `timm` ViT-Tiny):** Multi-head self-attention **Attention Rollout** (or patch-gradient saliency fallback) across `16 × 16` image patches.
- **Offline-Resilient Weight Loading:** Attempts `timm` backbones if installed and online, and cleanly falls back to offline PyTorch architectures with zero crashes if offline or if `timm` is missing.
- **Interactive Visualization & Telemetry:** Adjustable overlay opacity, Gaussian smoothing, 4 perceptual colormaps, 3-panel downloadable Matplotlib PNG report, class probability breakdown, and quadrant activation statistics.

---

## Project Structure

```text
Radia Sense/
├── app.py                  # Streamlit web UI, caching (@st.cache_resource / @st.cache_data), and layout
├── requirements.txt        # Python dependencies
├── README.md               # Setup, usage, and architecture notes
└── src/
    ├── __init__.py
    ├── sample_images.py    # Synthetic X-Ray / Brain MRI generator & safe image uploader
    ├── model_engine.py     # Modular PyTorch / timm CNN & ViT loader + inference pipeline
    └── gradcam.py          # CNN Grad-CAM hooks, ViT Attention Rollout, OpenCV & Matplotlib overlays
```

---

## Quickstart on Windows

1. **Create and activate a virtual environment (recommended):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. **Install dependencies:**

```powershell
python -m pip install -r requirements.txt
```

*(Note: using `python -m pip` is recommended on Windows environments where `pip.exe` is restricted by policy.)*

3. **Launch the Streamlit app:**

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`).
