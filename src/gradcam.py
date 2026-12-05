"""
gradcam.py
----------
Explainability engine for RadiaSense:
1. CNN Grad-CAM (Gradient-weighted Class Activation Mapping) using PyTorch hooks.
2. ViT Attention Rollout (for LightweightViT) & Input-Gradient Patch Saliency
   fallback (for external `timm` ViT backbones).
3. OpenCV heatmap colormapping + alpha blending overlays.
4. Matplotlib diagnostic-style 3-panel summary figures & spatial quadrant metrics.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.model_engine import LoadedModelBundle


# Supported OpenCV colormaps exposed in the Streamlit UI
COLORMAP_OPTIONS: Dict[str, int] = {
    "Turbo (Perceptual)": cv2.COLORMAP_TURBO,
    "Jet (Classic Medical)": cv2.COLORMAP_JET,
    "Inferno (High Contrast)": cv2.COLORMAP_INFERNO,
    "Viridis (Colorblind-Safe)": cv2.COLORMAP_VIRIDIS,
}


def _normalize_heatmap(raw_map: np.ndarray) -> np.ndarray:
    """Safely normalize a 2D floating-point array to [0.0, 1.0] without NaN/div-by-zero."""
    arr = np.nan_to_num(raw_map.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val - min_val < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - min_val) / (max_val - min_val)


def compute_gradcam_heatmap(
    bundle: LoadedModelBundle,
    input_tensor: torch.Tensor,
    target_class_idx: int,
) -> np.ndarray:
    """
    Compute a 2D normalized Grad-CAM heatmap `[0, 1]` for a CNN model.

    How Grad-CAM works:
    - A forward hook records the spatial feature maps `A` at the last conv stage.
    - A backward hook records the gradients `d(score_c) / d(A)` flowing back from
      the target class logit.
    - Averaging gradients spatially gives channel importance weights `alpha_k`.
    - `ReLU(sum_k alpha_k * A_k)` isolates features that positively support class `c`.
    """
    if bundle.target_layer is None:
        return compute_input_gradient_saliency(bundle, input_tensor, target_class_idx)

    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def forward_hook(_module: torch.nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out.detach())

    def backward_hook(
        _module: torch.nn.Module,
        _grad_in: Tuple[Optional[torch.Tensor], ...],
        grad_out: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_out[0] is not None:
            gradients.append(grad_out[0].detach())

    fwd_handle = bundle.target_layer.register_forward_hook(forward_hook)
    bwd_handle = bundle.target_layer.register_full_backward_hook(backward_hook)

    try:
        bundle.model.zero_grad(set_to_none=True)
        # Clone input and enable gradients cleanly within this scope
        x = input_tensor.detach().clone().requires_grad_(True)
        with torch.set_grad_enabled(True):
            logits = bundle.model(x)
            target_score = logits[0, target_class_idx]
            target_score.backward()

        if not activations or not gradients:
            return compute_input_gradient_saliency(bundle, input_tensor, target_class_idx)

        act = activations[0]  # (1, C, H, W)
        grad = gradients[0]  # (1, C, H, W)

        # Global-average pool the gradients across spatial dimensions -> (1, C, 1, 1)
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam).squeeze().cpu().numpy()

        normalized = _normalize_heatmap(cam)
        # If ReLU wiped out all positive activations (rare on untrained heads),
        # fall back to absolute channel-weighted activation magnitude.
        if float(normalized.max()) < 1e-6:
            abs_cam = torch.abs((weights * act).sum(dim=1)).squeeze().cpu().numpy()
            normalized = _normalize_heatmap(abs_cam)
        return normalized
    finally:
        # Always remove hooks so repeated Streamlit clicks never leak memory
        fwd_handle.remove()
        bwd_handle.remove()


def compute_vit_attention_heatmap(
    bundle: LoadedModelBundle,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    attention_maps: Optional[List[torch.Tensor]],
) -> np.ndarray:
    """
    Compute a 2D patch-attention heatmap `[0, 1]` for Vision Transformer (ViT) mode.

    When `attention_maps` are returned by `LightweightViT`, performs Attention Rollout:
    - Averages attention heads per block.
    - Adds an identity matrix (0.5 * A + 0.5 * I) to account for residual skip paths.
    - Multiplies attention matrices from first block to last block.
    - Reads `[CLS]` token attention over the 14x14 image patch grid.

    If `attention_maps` is None (e.g., external `timm` ViT), falls back cleanly to
    patch-smoothed input-gradient saliency.
    """
    if not attention_maps:
        return compute_input_gradient_saliency(bundle, input_tensor, target_class_idx, patch_size=16)

    # Each tensor has shape (B=1, NumHeads, N_tokens, N_tokens)
    num_tokens = attention_maps[0].shape[-1]
    rollout = torch.eye(num_tokens, device=attention_maps[0].device, dtype=torch.float32)

    for attn in attention_maps:
        # Average across heads -> (N_tokens, N_tokens)
        attn_heads_mean = attn[0].mean(dim=0)
        # Account for residual connections and renormalize rows
        aug_attn = 0.5 * attn_heads_mean + 0.5 * torch.eye(
            num_tokens, device=attn_heads_mean.device, dtype=attn_heads_mean.dtype
        )
        aug_attn = aug_attn / aug_attn.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        rollout = aug_attn @ rollout

    # Row 0 corresponds to `[CLS]` token; columns 1..N correspond to image patches
    cls_to_patches = rollout[0, 1:].detach().cpu().numpy()
    grid_side = int(np.sqrt(cls_to_patches.shape[0]))
    if grid_side * grid_side != cls_to_patches.shape[0]:
        return compute_input_gradient_saliency(bundle, input_tensor, target_class_idx, patch_size=16)

    patch_map = cls_to_patches.reshape(grid_side, grid_side)
    return _normalize_heatmap(patch_map)


def compute_input_gradient_saliency(
    bundle: LoadedModelBundle,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    patch_size: Optional[int] = None,
) -> np.ndarray:
    """
    Universal fallback saliency map using `|d(score_c) / d(input_image)|`.
    Optionally pools into `patch_size x patch_size` blocks for ViT readability.
    """
    bundle.model.zero_grad(set_to_none=True)
    x = input_tensor.detach().clone().requires_grad_(True)
    with torch.set_grad_enabled(True):
        logits = bundle.model(x)
        logits[0, target_class_idx].backward()

    if x.grad is None:
        return np.zeros((14, 14), dtype=np.float32)

    saliency = x.grad.detach().abs().max(dim=1, keepdim=True)[0]  # (1, 1, H, W)
    if patch_size is not None and patch_size > 1:
        saliency = F.avg_pool2d(saliency, kernel_size=patch_size, stride=patch_size)

    return _normalize_heatmap(saliency.squeeze().cpu().numpy())


def generate_explainability_map(
    bundle: LoadedModelBundle,
    input_tensor: torch.Tensor,
    target_class_idx: int,
    attention_maps: Optional[List[torch.Tensor]] = None,
) -> np.ndarray:
    """Dispatch helper that picks CNN Grad-CAM or ViT Attention Rollout automatically."""
    if bundle.mode == "ViT":
        return compute_vit_attention_heatmap(
            bundle=bundle,
            input_tensor=input_tensor,
            target_class_idx=target_class_idx,
            attention_maps=attention_maps,
        )
    return compute_gradcam_heatmap(
        bundle=bundle,
        input_tensor=input_tensor,
        target_class_idx=target_class_idx,
    )


def create_overlay_image(
    original_image: Image.Image,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "Turbo (Perceptual)",
    smooth_sigma: float = 7.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resize a `[0, 1]` heatmap to match `original_image` and blend via OpenCV.

    Returns
    -------
    (original_rgb_uint8, heatmap_rgb_uint8, blended_overlay_rgb_uint8)
    """
    original_rgb = np.array(original_image.convert("RGB"), dtype=np.uint8)
    height, width = original_rgb.shape[:2]

    # Upsample coarse 14x14 Grad-CAM / ViT grid to full image resolution
    resized = cv2.resize(
        heatmap_01.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC
    )
    resized = _normalize_heatmap(resized)

    if smooth_sigma > 0:
        # Smooth block boundaries slightly while preserving localization peaks
        ksize = int(max(3, round(smooth_sigma * 2) | 1))
        resized = cv2.GaussianBlur(resized, (ksize, ksize), sigmaX=smooth_sigma)
        resized = _normalize_heatmap(resized)

    heatmap_uint8 = np.clip(resized * 255.0, 0, 255).astype(np.uint8)
    cv_cmap = COLORMAP_OPTIONS.get(colormap_name, cv2.COLORMAP_TURBO)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv_cmap)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    blended = cv2.addWeighted(original_rgb, 1.0 - alpha_clamped, heatmap_rgb, alpha_clamped, 0.0)
    return original_rgb, heatmap_rgb, blended


def compute_region_stats(
    heatmap_01: np.ndarray, target_size: Tuple[int, int] = (224, 224), threshold: float = 0.60
) -> Dict[str, object]:
    """
    Extract interpretable spatial statistics from the normalized heatmap for UI reporting.
    """
    width, height = target_size
    resized = cv2.resize(heatmap_01.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    resized = _normalize_heatmap(resized)

    peak_y, peak_x = np.unravel_index(int(np.argmax(resized)), resized.shape)
    hotspot_pct = float((resized >= threshold).mean() * 100.0)

    mid_y, mid_x = height // 2, width // 2
    quadrant_scores = {
        "Upper-Left": float(resized[:mid_y, :mid_x].mean()),
        "Upper-Right": float(resized[:mid_y, mid_x:].mean()),
        "Lower-Left": float(resized[mid_y:, :mid_x].mean()),
        "Lower-Right": float(resized[mid_y:, mid_x:].mean()),
    }
    dominant_quadrant = max(quadrant_scores, key=quadrant_scores.get)  # type: ignore[arg-type]

    return {
        "peak_x": int(peak_x),
        "peak_y": int(peak_y),
        "peak_norm_x": round(peak_x / max(width - 1, 1), 2),
        "peak_norm_y": round(peak_y / max(height - 1, 1), 2),
        "hotspot_area_pct": round(hotspot_pct, 1),
        "dominant_quadrant": dominant_quadrant,
        "quadrant_scores": {k: round(v, 3) for k, v in quadrant_scores.items()},
    }


def create_explainability_figure(
    original_rgb: np.ndarray,
    heatmap_01: np.ndarray,
    blended_rgb: np.ndarray,
    title_prefix: str = "RadiaSense",
    colormap_name: str = "Turbo (Perceptual)",
) -> plt.Figure:
    """
    Build a 3-panel Matplotlib figure (Original Scan | Saliency Heatmap | Overlay)
    suitable for high-DPI display or PNG export.
    """
    mpl_cmap_lookup = {
        "Turbo (Perceptual)": "turbo",
        "Jet (Classic Medical)": "jet",
        "Inferno (High Contrast)": "inferno",
        "Viridis (Colorblind-Safe)": "viridis",
    }
    mpl_cmap = mpl_cmap_lookup.get(colormap_name, "turbo")

    height, width = original_rgb.shape[:2]
    upsampled = cv2.resize(
        heatmap_01.astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC
    )
    upsampled = _normalize_heatmap(upsampled)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=140)
    fig.patch.set_facecolor("#0E1117")

    panels = [
        (original_rgb, "Input Scan", None),
        (upsampled, "Normalized Importance Map", mpl_cmap),
        (blended_rgb, f"{title_prefix} Overlay", None),
    ]

    for ax, (img_data, panel_title, cmap) in zip(axes, panels):
        ax.set_facecolor("#0E1117")
        if cmap is not None:
            im = ax.imshow(img_data, cmap=cmap, vmin=0.0, vmax=1.0)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(colors="#CBD5E1", labelsize=8)
        else:
            ax.imshow(img_data)
        ax.set_title(panel_title, color="#F8FAFC", fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")

    plt.tight_layout(pad=1.2)
    return fig
