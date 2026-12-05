"""
app.py
------
RadiaSense — Explainable Diagnostic Imaging Assistant (Streamlit Web App).

Run locally on Windows with:
    streamlit run app.py

This application runs 100% locally with built-in synthetic medical-style scans,
supports user-uploaded PNG/JPG/JPEG images, and provides real-time CNN Grad-CAM
and Vision Transformer (ViT) patch-attention overlays for educational exploration.
"""

from __future__ import annotations

import io
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from PIL import Image

from src.gradcam import (
    COLORMAP_OPTIONS,
    compute_region_stats,
    create_explainability_figure,
    create_overlay_image,
    generate_explainability_map,
)
from src.model_engine import (
    CLASS_LABELS,
    TIMM_AVAILABLE,
    LoadedModelBundle,
    load_model_bundle,
    run_inference,
)
from src.sample_images import (
    SAMPLE_CASES,
    SampleCase,
    generate_sample_image,
    load_uploaded_image,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RadiaSense — Explainable Diagnostic Imaging Assistant",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .disclaimer-box {
        background-color: #2B1D14;
        border-left: 5px solid #F59E0B;
        padding: 0.9rem 1.1rem;
        border-radius: 0.45rem;
        color: #FDE68A;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }
    .provenance-badge {
        background-color: #111827;
        border: 1px solid #334155;
        border-radius: 0.45rem;
        padding: 0.7rem 0.95rem;
        color: #E2E8F0;
        font-size: 0.88rem;
        margin-bottom: 0.8rem;
    }
    .section-caption {
        color: #94A3B8;
        font-size: 0.85rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loaders (@st.cache_resource & @st.cache_data)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Initializing neural imaging model...")
def get_cached_model(
    mode: str,
    prefer_timm: bool,
    try_pretrained: bool,
) -> LoadedModelBundle:
    """
    Cache the PyTorch/timm model in memory across Streamlit UI reruns so changing
    opacity sliders or uploading new images stays instantaneous.
    """
    return load_model_bundle(
        mode=mode,
        prefer_timm=prefer_timm,
        try_pretrained=try_pretrained,
    )


@st.cache_data(show_spinner=False)
def get_cached_sample_image(case_key: str, size: int = 384) -> Tuple[bytes, SampleCase]:
    """
    Cache synthetic sample generation by key. Returning PNG bytes keeps the cached
    object immutable and cleanly serializable for Streamlit's data cache.
    """
    pil_img, metadata = generate_sample_image(case_key=case_key, size=size)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue(), metadata


def _plot_probability_bars(probabilities: Dict[str, float]) -> plt.Figure:
    """Render a clean horizontal bar chart of class probabilities using Matplotlib."""
    df = pd.DataFrame(
        {
            "Pattern": list(probabilities.keys()),
            "Probability (%)": [v * 100.0 for v in probabilities.values()],
        }
    ).sort_values("Probability (%)", ascending=True)

    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=130)
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")

    colors = ["#38BDF8" if p < df["Probability (%)"].max() else "#22C55E" for p in df["Probability (%)"]]
    bars = ax.barh(df["Pattern"], df["Probability (%)"], color=colors, height=0.55)

    ax.set_xlim(0, 105)
    ax.set_xlabel("Model Softmax Probability (%)", color="#CBD5E1", fontsize=9)
    ax.tick_params(colors="#E2E8F0", labelsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#334155")

    for bar, val in zip(bars, df["Probability (%)"]):
        ax.text(
            min(val + 1.5, 98.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            color="#F8FAFC",
            fontsize=8.5,
            fontweight="bold",
        )

    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------


def render_sidebar() -> dict:
    """Build the sidebar configuration panel and return user selections."""
    st.sidebar.title("🩻 RadiaSense Controls")
    st.sidebar.caption("Explainable Diagnostic Imaging Assistant")

    st.sidebar.subheader("1. Input Scan Source")
    source_mode = st.sidebar.radio(
        "Choose image source",
        options=["Built-in Synthetic Sample", "Upload Image (PNG/JPG/JPEG)"],
        index=0,
    )

    sample_labels = {case.label: case.key for case in SAMPLE_CASES}
    selected_sample_key = SAMPLE_CASES[0].key
    uploaded_file = None

    if source_mode == "Built-in Synthetic Sample":
        chosen_label = st.sidebar.selectbox(
            "Select built-in sample scan",
            options=list(sample_labels.keys()),
            index=0,
        )
        selected_sample_key = sample_labels[chosen_label]
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload X-Ray or MRI image",
            type=["png", "jpg", "jpeg"],
            help="Images are processed locally in memory and never leave your machine.",
        )

    st.sidebar.divider()
    st.sidebar.subheader("2. Model & Explainability")
    arch_choice = st.sidebar.radio(
        "Architecture Mode",
        options=["CNN (ResNet-Style + Grad-CAM)", "ViT (Patch-Attention Rollout)"],
        index=0,
    )
    model_mode = "ViT" if arch_choice.startswith("ViT") else "CNN"

    prefer_timm = st.sidebar.checkbox(
        "Use timm backbone when available",
        value=TIMM_AVAILABLE,
        disabled=not TIMM_AVAILABLE,
        help=(
            "Uses `timm` (`resnet18` / `vit_tiny_patch16_224`) if installed; "
            "otherwise uses RadiaSense's built-in PyTorch ResNet/ViT models."
        ),
    )
    try_pretrained = st.sidebar.checkbox(
        "Attempt pretrained ImageNet weights (requires internet)",
        value=False,
        disabled=not (TIMM_AVAILABLE and prefer_timm),
        help="Automatically falls back to offline weights if download fails.",
    )

    target_options = ["Auto (Top Predicted Class)"] + CLASS_LABELS
    target_choice = st.sidebar.selectbox(
        "Explainability Target Class",
        options=target_options,
        index=0,
        help="Highlight image regions supporting either the top predicted class or a specific class.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("3. Heatmap Visualization")
    alpha = st.sidebar.slider(
        "Overlay Opacity",
        min_value=0.10,
        max_value=0.85,
        value=0.45,
        step=0.05,
    )
    smooth_sigma = st.sidebar.slider(
        "Heatmap Smoothing (Gaussian σ)",
        min_value=0.0,
        max_value=14.0,
        value=6.0,
        step=1.0,
    )
    colormap_name = st.sidebar.selectbox(
        "Heatmap Colormap",
        options=list(COLORMAP_OPTIONS.keys()),
        index=0,
    )

    return {
        "source_mode": source_mode,
        "sample_key": selected_sample_key,
        "uploaded_file": uploaded_file,
        "model_mode": model_mode,
        "prefer_timm": prefer_timm,
        "try_pretrained": try_pretrained,
        "target_choice": target_choice,
        "alpha": alpha,
        "smooth_sigma": smooth_sigma,
        "colormap_name": colormap_name,
    }


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("🩻 RadiaSense — Explainable Diagnostic Imaging Assistant")
    st.markdown(
        '<p class="section-caption">Local PyTorch/timm inference with real-time Grad-CAM '
        "and Vision Transformer patch-attention overlays.</p>",
        unsafe_allow_html=True,
    )

    # Mandatory non-diagnostic educational disclaimer
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>⚠️ Non-Diagnostic Educational Disclaimer:</strong>
            RadiaSense is an open-source <strong>educational and explainable-AI prototype</strong>.
            Predictions, confidence scores, and heatmaps are generated by demonstration weights
            (not clinically validated medical models) and <strong>must never be used for clinical
            diagnosis, triage, or treatment decisions</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg = render_sidebar()

    # 1. Load Input Image (Synthetic Sample or User Upload)
    input_image: Image.Image | None = None
    scan_title = ""
    scan_notes = ""
    expected_hint = ""

    if cfg["source_mode"] == "Built-in Synthetic Sample":
        try:
            img_bytes, meta = get_cached_sample_image(cfg["sample_key"], size=384)
            input_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            scan_title = meta.label
            scan_notes = meta.description
            expected_hint = meta.expected_region_hint
        except Exception as exc:
            st.error(f"Could not generate synthetic sample scan: {exc}")
            st.stop()
    else:
        uploaded = cfg["uploaded_file"]
        if uploaded is None:
            st.info(
                "👈 Upload a PNG, JPG, or JPEG scan in the sidebar, or switch back to "
                "**Built-in Synthetic Sample** to explore RadiaSense immediately."
            )
            st.stop()
        try:
            input_image = load_uploaded_image(uploaded)
            scan_title = f"Uploaded Scan: {uploaded.name}"
            scan_notes = f"Original resolution: {input_image.width} × {input_image.height} px (normalized to RGB)"
        except ValueError as exc:
            st.error(str(exc))
            st.stop()

    # 2. Load Model Bundle (Cached via @st.cache_resource)
    try:
        bundle = get_cached_model(
            mode=cfg["model_mode"],
            prefer_timm=cfg["prefer_timm"],
            try_pretrained=cfg["try_pretrained"],
        )
    except Exception as exc:
        st.error(f"Failed to initialize model backend: {exc}")
        st.stop()

    # 3. Run Inference & Compute Explainability Map
    try:
        prediction, input_tensor = run_inference(bundle, input_image)

        if cfg["target_choice"] == "Auto (Top Predicted Class)":
            target_idx = prediction.predicted_index
            explained_label = prediction.predicted_label
        else:
            target_idx = CLASS_LABELS.index(cfg["target_choice"])
            explained_label = cfg["target_choice"]

        heatmap_01 = generate_explainability_map(
            bundle=bundle,
            input_tensor=input_tensor,
            target_class_idx=target_idx,
            attention_maps=prediction.attention_maps,
        )

        original_rgb, _heatmap_rgb, blended_rgb = create_overlay_image(
            original_image=input_image,
            heatmap_01=heatmap_01,
            alpha=cfg["alpha"],
            colormap_name=cfg["colormap_name"],
            smooth_sigma=cfg["smooth_sigma"],
        )
        region_stats = compute_region_stats(
            heatmap_01,
            target_size=(input_image.width, input_image.height),
        )
    except Exception as exc:
        st.error(f"Inference or explainability generation failed: {exc}")
        st.stop()

    # 4. Model Provenance & Top Prediction Metrics
    st.markdown(
        f"""
        <div class="provenance-badge">
            <strong>Active Model:</strong> {bundle.backend_name} &nbsp;|&nbsp;
            <strong>Weights:</strong> {bundle.weight_status} &nbsp;|&nbsp;
            <strong>Device:</strong> <code>{bundle.device.type.upper()}</code> &nbsp;|&nbsp;
            <strong>timm Installed:</strong> {"Yes" if TIMM_AVAILABLE else "No (using built-in PyTorch fallback)"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top Predicted Pattern", prediction.predicted_label.split("/")[0].strip())
    m2.metric("Confidence Score", f"{prediction.confidence * 100:.1f}%")
    m3.metric("Peak Focus Quadrant", str(region_stats["dominant_quadrant"]))
    m4.metric("High-Salience Area (≥0.6)", f"{region_stats['hotspot_area_pct']}%")

    # 5. Side-by-Side Interactive Image Comparison
    st.subheader(scan_title)
    if scan_notes:
        st.caption(scan_notes)
    if expected_hint:
        st.caption(f"Synthetic reference region: {expected_hint}")

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown("**Original Input Scan**")
        st.image(original_rgb, use_container_width=True)
    with col_right:
        method_name = "Grad-CAM Overlay" if bundle.mode == "CNN" else "ViT Attention Overlay"
        st.markdown(f"**{method_name}** *(Target: {explained_label})*")
        st.image(blended_rgb, use_container_width=True)

    # 6. Detailed Explainability & Telemetry Tabs
    tab_figure, tab_probs, tab_telemetry, tab_guide = st.tabs(
        [
            "📊 3-Panel Visual Report",
            "📈 Class Probabilities",
            "🧭 Spatial Region Telemetry",
            "📘 How Explainability Works",
        ]
    )

    with tab_figure:
        fig = create_explainability_figure(
            original_rgb=original_rgb,
            heatmap_01=heatmap_01,
            blended_rgb=blended_rgb,
            title_prefix="Grad-CAM" if bundle.mode == "CNN" else "ViT Attention",
            colormap_name=cfg["colormap_name"],
        )
        st.pyplot(fig, use_container_width=True)

        # Allow downloading the high-DPI figure as a PNG report
        png_buf = io.BytesIO()
        fig.savefig(png_buf, format="PNG", dpi=160, facecolor=fig.get_facecolor())
        plt.close(fig)

        st.download_button(
            label="⬇️ Download 3-Panel Explainability Report (PNG)",
            data=png_buf.getvalue(),
            file_name=f"radiasense_{bundle.mode.lower()}_report.png",
            mime="image/png",
        )

    with tab_probs:
        prob_df = pd.DataFrame(
            [
                {"Class Pattern": label, "Probability": prob, "Confidence (%)": round(prob * 100.0, 2)}
                for label, prob in prediction.probabilities.items()
            ]
        ).sort_values("Probability", ascending=False)

        c_chart, c_table = st.columns([1.3, 1.0])
        with c_chart:
            bar_fig = _plot_probability_bars(prediction.probabilities)
            st.pyplot(bar_fig, use_container_width=True)
            plt.close(bar_fig)
        with c_table:
            st.dataframe(
                prob_df[["Class Pattern", "Confidence (%)"]],
                use_container_width=True,
                hide_index=True,
            )

    with tab_telemetry:
        st.write(
            f"**Peak Activation Coordinates:** `x = {region_stats['peak_x']} px`, "
            f"`y = {region_stats['peak_y']} px` "
            f"(normalized `{region_stats['peak_norm_x']}, {region_stats['peak_norm_y']}`)"
        )
        quad_scores: Dict[str, float] = region_stats["quadrant_scores"]  # type: ignore[assignment]
        quad_df = pd.DataFrame(
            [
                {"Image Quadrant": q, "Mean Normalized Importance": score}
                for q, score in quad_scores.items()
            ]
        ).sort_values("Mean Normalized Importance", ascending=False)
        st.dataframe(quad_df, use_container_width=True, hide_index=True)

    with tab_guide:
        st.markdown(
            """
            ### Understanding RadiaSense Explainability Modes
            - **CNN Mode (ResNet-style + Grad-CAM):** Hooks into the final convolutional stage
              (`14 × 14` feature map) and backpropagates gradients from the selected class logit.
              Channels with positive gradient influence are weighted and summed to highlight
              localized spatial structures (edges, opacities, nodules).
            - **ViT Mode (Vision Transformer + Attention Rollout):** Splits the scan into `16 × 16`
              pixel patches, tracks multi-head self-attention across transformer encoder blocks,
              and rolls attention matrices forward from the `[CLS]` classification token to reveal
              which image patches received the most global attention.
            - **Offline Fallback Guarantee:** If `timm` is not installed or pretrained weights cannot
              be downloaded (e.g., offline environments), RadiaSense seamlessly runs its built-in
              PyTorch `LightweightResNetCNN` and `LightweightViT` modules with zero crashes.
            """
        )


if __name__ == "__main__":
    main()
