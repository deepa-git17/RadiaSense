"""
model_engine.py
---------------
Modular PyTorch / timm model engine for RadiaSense.

Supports two explainable imaging architectures:
1. CNN Mode (ResNet-style):
   - Attempts to load `timm` ResNet-18 (with optional pretrained weights).
   - Automatically falls back to offline `pretrained=False` or the built-in
     `LightweightResNetCNN` if `timm` is unavailable or weight download fails
     (e.g., no internet access / corporate proxy).
2. ViT Mode (Vision Transformer / Patch-Attention):
   - Attempts to load `timm` `vit_tiny_patch16_224` when requested, or uses the
     built-in `LightweightViT` which explicitly exposes multi-head self-attention
     maps for clean patch-attention rollout visualization.

All inference runs locally on CPU or CUDA without paid APIs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

# Optional timm import: if timm is not installed, built-in PyTorch architectures take over.
try:
    import timm  # type: ignore

    TIMM_AVAILABLE = True
except ImportError:
    timm = None
    TIMM_AVAILABLE = False


# Educational prototype class labels (for demonstration only — not clinical diagnoses)
CLASS_LABELS: List[str] = [
    "Normal / Unremarkable Pattern",
    "Focal Opacity / Consolidation Pattern",
    "Hyperintense Lesion / Mass-Like Pattern",
    "Diffuse Asymmetric / Textural Pattern",
]

# Standard ImageNet channel statistics used across CNN and ViT backbones
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class LoadedModelBundle:
    """Container holding the loaded PyTorch model and metadata about its provenance."""

    model: nn.Module
    mode: str  # "CNN" or "ViT"
    backend_name: str
    weight_status: str
    input_size: int
    target_layer: Optional[nn.Module]  # Used by Grad-CAM in CNN mode
    device: torch.device


@dataclass
class PredictionResult:
    """Structured inference result returned by `run_inference`."""

    predicted_index: int
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]
    logits: torch.Tensor
    attention_maps: Optional[List[torch.Tensor]] = None


# ---------------------------------------------------------------------------
# 1. Built-in Lightweight PyTorch Architectures (Zero-Download Offline Fallback)
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Standard 2-layer ResNet residual block with optional projection shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = F.relu(out + identity, inplace=True)
        return out


class LightweightResNetCNN(nn.Module):
    """
    Lightweight ResNet-style CNN designed for fast CPU inference on Windows.

    The final convolutional stage (`stage3`) outputs a 14x14 spatial feature map
    for 224x224 inputs, giving crisp, anatomically localized Grad-CAM overlays.
    """

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = ResidualBlock(32, 64, stride=1)
        self.stage2 = ResidualBlock(64, 128, stride=2)
        self.stage3 = ResidualBlock(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self._init_reproducible_weights()

    def _init_reproducible_weights(self) -> None:
        """Deterministic Kaiming initialization so fallback outputs are consistent across runs."""
        gen = torch.Generator().manual_seed(2026)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu", generator=gen
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02, generator=gen)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        pooled = self.pool(x).flatten(1)
        return self.classifier(pooled)


class TransformerBlockWithAttention(nn.Module):
    """
    Single Vision Transformer encoder block that returns both hidden states
    and raw multi-head self-attention weights `(B, Heads, Tokens, Tokens)`.
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=0.0, batch_first=True
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = self.norm1(x)
        # average_attn_weights=False preserves individual attention heads
        attn_out, attn_weights = self.attn(
            normed, normed, normed, need_weights=True, average_attn_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class LightweightViT(nn.Module):
    """
    Lightweight Vision Transformer (ViT) with 16x16 patch tokenization.

    For a 224x224 input image, this yields a 14x14 grid of 196 image patches plus
    1 `[CLS]` token (197 tokens total). Calling `forward_with_attention` returns
    both logits and per-layer attention maps for patch-attention visualization.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size.")

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        num_patches = self.grid_size * self.grid_size

        # Conv2d with kernel=stride=patch_size acts as linear patch projection
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        self.blocks = nn.ModuleList(
            [TransformerBlockWithAttention(embed_dim, num_heads) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_reproducible_weights()

    def _init_reproducible_weights(self) -> None:
        gen = torch.Generator().manual_seed(4048)
        nn.init.normal_(self.cls_token, std=0.02, generator=gen)
        nn.init.normal_(self.pos_embed, std=0.02, generator=gen)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(module.weight, generator=gen)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        batch_size = x.shape[0]
        # (B, E, H/P, W/P) -> (B, N_patches, E)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat([cls_tokens, patches], dim=1) + self.pos_embed

        attention_maps: List[torch.Tensor] = []
        for block in self.blocks:
            tokens, attn_weights = block(tokens)
            attention_maps.append(attn_weights.detach())

        cls_repr = self.norm(tokens[:, 0])
        logits = self.head(cls_repr)
        return logits, attention_maps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x)
        return logits


# ---------------------------------------------------------------------------
# 2. Preprocessing & Model Loader (with Clean Offline Fallback)
# ---------------------------------------------------------------------------


def preprocess_image(image: Image.Image, input_size: int = 224) -> torch.Tensor:
    """
    Convert a PIL RGB image into a normalized PyTorch batch tensor `(1, 3, H, W)`.
    """
    rgb = image.convert("RGB").resize((input_size, input_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    normalized = (arr - IMAGENET_MEAN) / IMAGENET_STD
    # Transpose HWC -> CHW and add batch dimension
    tensor = torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


def _find_last_conv_module(model: nn.Module) -> Optional[nn.Module]:
    """Locate the final Conv2d layer inside a CNN model for Grad-CAM hooking."""
    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def load_model_bundle(
    mode: str = "CNN",
    prefer_timm: bool = True,
    try_pretrained: bool = False,
    num_classes: int = len(CLASS_LABELS),
) -> LoadedModelBundle:
    """
    Load the requested model architecture (`CNN` or `ViT`) with clean fallbacks.

    Fallback order for CNN:
      1. `timm` ResNet-18 (pretrained if `try_pretrained=True` and online)
      2. `timm` ResNet-18 (unpretrained offline weights if download fails)
      3. Built-in `LightweightResNetCNN` (if `timm` is not installed)

    Fallback order for ViT:
      1. Built-in `LightweightViT` (always exposes exact attention weights cleanly), OR
         `timm` `vit_tiny_patch16_224` when `prefer_timm=True` and `timm` is installed
         (wrapped to capture attention or using gradient-weighted token rollout).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = 224
    normalized_mode = "ViT" if mode.strip().lower().startswith("vit") else "CNN"

    if normalized_mode == "CNN":
        if prefer_timm and TIMM_AVAILABLE and timm is not None:
            if try_pretrained:
                try:
                    model = timm.create_model(
                        "resnet18", pretrained=True, num_classes=num_classes
                    )
                    model.to(device).eval()
                    # ResNet-18's final stage is `layer4`
                    target_layer = getattr(model, "layer4", _find_last_conv_module(model))
                    return LoadedModelBundle(
                        model=model,
                        mode="CNN",
                        backend_name="timm / ResNet-18",
                        weight_status="Pretrained ImageNet Backbone + Demo Classification Head",
                        input_size=input_size,
                        target_layer=target_layer,
                        device=device,
                    )
                except Exception as exc:
                    logger.warning(
                        "Pretrained timm ResNet-18 download failed (%s). Falling back offline.",
                        exc,
                    )

            # Offline timm ResNet-18 fallback (no internet required)
            try:
                torch.manual_seed(2026)
                model = timm.create_model("resnet18", pretrained=False, num_classes=num_classes)
                model.to(device).eval()
                target_layer = getattr(model, "layer4", _find_last_conv_module(model))
                return LoadedModelBundle(
                    model=model,
                    mode="CNN",
                    backend_name="timm / ResNet-18 (Offline)",
                    weight_status="Offline Fallback Weights (Demo / Educational Only)",
                    input_size=input_size,
                    target_layer=target_layer,
                    device=device,
                )
            except Exception as exc:
                logger.warning("timm ResNet-18 creation failed (%s). Using built-in CNN.", exc)

        # Built-in pure PyTorch ResNet-style CNN fallback
        model = LightweightResNetCNN(num_classes=num_classes).to(device).eval()
        return LoadedModelBundle(
            model=model,
            mode="CNN",
            backend_name="LightweightResNetCNN (Built-in PyTorch)",
            weight_status="Offline Fallback Weights (Demo / Educational Only)",
            input_size=input_size,
            target_layer=model.stage3,
            device=device,
        )

    # --- ViT Mode ---
    # Built-in LightweightViT provides direct access to per-head self-attention matrices
    # without brittle monkey-patching across timm versions. If the user explicitly wants
    # timm ViT pretrained backbone and it succeeds, we still support it cleanly.
    if prefer_timm and try_pretrained and TIMM_AVAILABLE and timm is not None:
        try:
            model = timm.create_model(
                "vit_tiny_patch16_224", pretrained=True, num_classes=num_classes
            )
            model.to(device).eval()
            return LoadedModelBundle(
                model=model,
                mode="ViT",
                backend_name="timm / ViT-Tiny-Patch16",
                weight_status="Pretrained ImageNet Backbone + Demo Classification Head",
                input_size=input_size,
                target_layer=None,
                device=device,
            )
        except Exception as exc:
            logger.warning(
                "Pretrained timm ViT download failed (%s). Falling back to LightweightViT.",
                exc,
            )

    model = LightweightViT(image_size=input_size, num_classes=num_classes).to(device).eval()
    return LoadedModelBundle(
        model=model,
        mode="ViT",
        backend_name="LightweightViT (Built-in PyTorch Patch-Attention)",
        weight_status="Offline Fallback Weights (Demo / Educational Only)",
        input_size=input_size,
        target_layer=None,
        device=device,
    )


def run_inference(
    bundle: LoadedModelBundle,
    image: Image.Image,
    class_labels: List[str] = CLASS_LABELS,
) -> Tuple[PredictionResult, torch.Tensor]:
    """
    Run forward inference on an input PIL image.

    Returns
    -------
    (PredictionResult, preprocessed_tensor)
        The preprocessed tensor is returned alongside the prediction so the
        explainability module can compute Grad-CAM or patch saliency without
        re-preprocessing the image.
    """
    input_tensor = preprocess_image(image, input_size=bundle.input_size).to(bundle.device)
    attention_maps: Optional[List[torch.Tensor]] = None

    with torch.no_grad():
        if isinstance(bundle.model, LightweightViT):
            logits, attention_maps = bundle.model.forward_with_attention(input_tensor)
        else:
            logits = bundle.model(input_tensor)

        probs_tensor = F.softmax(logits, dim=-1).squeeze(0).cpu()

    probs_list = probs_tensor.tolist()
    predicted_index = int(torch.argmax(probs_tensor).item())
    confidence = float(probs_list[predicted_index])

    probabilities = {
        label: float(prob) for label, prob in zip(class_labels, probs_list)
    }

    result = PredictionResult(
        predicted_index=predicted_index,
        predicted_label=class_labels[predicted_index],
        confidence=confidence,
        probabilities=probabilities,
        logits=logits.detach(),
        attention_maps=attention_maps,
    )
    return result, input_tensor
