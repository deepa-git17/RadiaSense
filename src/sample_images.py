"""
sample_images.py
----------------
Built-in synthetic medical-style imaging generator and safe image loader for RadiaSense.

Why this module exists:
- Allows the application to run immediately out-of-the-box on Windows without
  requiring external datasets, manual downloads, or paid APIs.
- Generates realistic, anatomically inspired grayscale Chest X-Ray and Brain MRI
  images using NumPy and OpenCV so users can explore CNN Grad-CAM and ViT
  patch-attention visualizations on first launch.
- Provides a safe image loader for user-uploaded PNG/JPG/JPEG files that handles
  RGBA, grayscale, and invalid files gracefully.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import BinaryIO, Dict, List, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class SampleCase:
    """Metadata and generator key for a built-in synthetic sample scan."""

    key: str
    label: str
    modality: str
    description: str
    expected_region_hint: str


# Catalog of built-in sample cases shown in the Streamlit sidebar/selector.
SAMPLE_CASES: List[SampleCase] = [
    SampleCase(
        key="chest_xray_opacity",
        label="Chest X-Ray — Focal Right Lower Opacity (Synthetic)",
        modality="Chest X-Ray",
        description=(
            "Synthetic PA thoracic radiograph with bilateral rib contours, cardiac "
            "silhouette, and an asymmetric focal opacity in the lower-left viewer field "
            "(anatomical right lower zone)."
        ),
        expected_region_hint="Lower-left quadrant of image (anatomical right lower lung zone)",
    ),
    SampleCase(
        key="chest_xray_normal",
        label="Chest X-Ray — Clear Lung Fields (Synthetic)",
        modality="Chest X-Ray",
        description=(
            "Synthetic PA thoracic radiograph with symmetric radiolucent lung fields, "
            "clear costophrenic angles, and normal mediastinal contour."
        ),
        expected_region_hint="Symmetric mediastinum and clear bilateral lung fields",
    ),
    SampleCase(
        key="brain_mri_lesion",
        label="Brain MRI (Axial FLAIR-Style) — Focal Hyperintensity (Synthetic)",
        modality="Brain MRI",
        description=(
            "Synthetic axial brain MRI featuring cranial vault, cortical folding texture, "
            "lateral ventricles, and a focal hyperintense region in the right hemisphere."
        ),
        expected_region_hint="Upper-right cerebral hemisphere lesion",
    ),
    SampleCase(
        key="brain_mri_normal",
        label="Brain MRI (Axial T1-Style) — Symmetric Baseline (Synthetic)",
        modality="Brain MRI",
        description=(
            "Synthetic axial brain MRI with symmetric gray/white matter contrast, "
            "midline falx, and normal ventricular geometry."
        ),
        expected_region_hint="Midline ventricles and symmetric cerebral parenchyma",
    ),
]


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """Clip and scale a floating-point image array safely into [0, 255] uint8."""
    clipped = np.clip(img, 0.0, 255.0)
    return clipped.astype(np.uint8)


def _create_coordinate_grid(size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return normalized [-1, 1] (x, y) meshgrids for procedural anatomy drawing."""
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    return xx, yy


def _generate_chest_xray(size: int = 384, with_opacity: bool = True, seed: int = 42) -> np.ndarray:
    """
    Synthesize a thoracic PA X-ray-style grayscale image.

    Note: In standard radiology PA view, the patient's right lung appears on the
    viewer's left side (x < 0 in normalized coordinates).
    """
    rng = np.random.default_rng(seed)
    xx, yy = _create_coordinate_grid(size)

    # 1. Start with dark air background and subtle thoracic soft-tissue envelope
    canvas = np.full((size, size), 18.0, dtype=np.float32)

    # Outer torso/shoulder soft-tissue attenuation
    torso_mask = ((xx / 0.88) ** 2 + ((yy - 0.15) / 1.05) ** 2) < 1.0
    canvas[torso_mask] += 48.0

    # 2. Radiolucent (darker) left and right lung fields
    # Right lung (viewer left: centered around x = -0.34)
    right_lung = (((xx + 0.34) / 0.30) ** 2 + ((yy + 0.03) / 0.56) ** 2) < 1.0
    # Left lung (viewer right: centered around x = +0.34)
    left_lung = (((xx - 0.34) / 0.29) ** 2 + ((yy + 0.03) / 0.55) ** 2) < 1.0

    # Carve lungs into darker air-filled intensity, leaving soft-tissue gradient
    lung_field = right_lung | left_lung
    lung_field_smooth = cv2.GaussianBlur(lung_field.astype(np.float32), (25, 25), 9)
    canvas = canvas - lung_field_smooth * 38.0

    # 3. Central spine & mediastinum / cardiac silhouette (brighter dense tissue)
    spine = np.exp(-((xx / 0.10) ** 2)) * (yy > -0.78) * (yy < 0.85)
    canvas += spine * 92.0

    # Heart shifts slightly toward viewer's right (patient's left)
    heart = np.exp(-(((xx - 0.10) / 0.22) ** 2 + ((yy - 0.22) / 0.28) ** 2))
    canvas += heart * 86.0

    # 4. Diaphragmatic domes at the bottom of the lungs
    diaphragm_r = np.exp(-(((xx + 0.32) / 0.42) ** 2 + ((yy - 0.62) / 0.18) ** 2))
    diaphragm_l = np.exp(-(((xx - 0.32) / 0.42) ** 2 + ((yy - 0.65) / 0.18) ** 2))
    canvas += (diaphragm_r + diaphragm_l) * 68.0

    # 5. Curved ribcage arcs + clavicles for realistic radiographic texture
    rib_layer = np.zeros_like(canvas)
    for rib_idx in range(7):
        y_center = -0.42 + rib_idx * 0.14
        # Parabolic rib arch sloping downward away from the spine
        arch_y = y_center + 0.22 * (xx ** 2)
        rib_band = np.exp(-(((yy - arch_y) / 0.022) ** 2))
        rib_mask = (np.abs(xx) > 0.09) & (np.abs(xx) < 0.72)
        rib_layer += rib_band * rib_mask * 30.0

    # Clavicles near top of thorax
    clavicle_r = np.exp(-(((yy + 0.47 + 0.18 * xx) / 0.024) ** 2)) * (xx < -0.05) * (xx > -0.68)
    clavicle_l = np.exp(-(((yy + 0.47 - 0.18 * xx) / 0.024) ** 2)) * (xx > 0.05) * (xx < 0.68)
    rib_layer += (clavicle_r + clavicle_l) * 44.0

    canvas += cv2.GaussianBlur(rib_layer, (7, 7), 2)

    # 6. Fine bronchovascular markings radiating from hila
    hilum_dist_r = np.sqrt((xx + 0.18) ** 2 + (yy + 0.02) ** 2)
    hilum_dist_l = np.sqrt((xx - 0.18) ** 2 + (yy + 0.02) ** 2)
    vascular = (np.exp(-hilum_dist_r * 6.5) + np.exp(-hilum_dist_l * 6.5)) * 26.0
    canvas += vascular * lung_field_smooth

    # 7. Optional synthetic focal opacity in patient's right lower zone (viewer left-lower)
    if with_opacity:
        # Irregular lobulated consolidative patch + surrounding haze
        opacity_core = np.exp(-(((xx + 0.36) / 0.13) ** 2 + ((yy - 0.28) / 0.12) ** 2))
        opacity_halo = np.exp(-(((xx + 0.33) / 0.21) ** 2 + ((yy - 0.25) / 0.19) ** 2))
        textured_noise = cv2.GaussianBlur(
            rng.normal(0.0, 1.0, (size, size)).astype(np.float32), (15, 15), 5
        )
        opacity_signal = (opacity_core * 82.0 + opacity_halo * 38.0) * (1.0 + 0.22 * textured_noise)
        canvas += np.maximum(opacity_signal, 0.0)

    # 8. Subtle radiographic quantum mottle (grain) and edge vignette
    grain = rng.normal(0.0, 3.2, (size, size)).astype(np.float32)
    vignette = 1.0 - 0.22 * (xx ** 2 + yy ** 2)
    canvas = (canvas + grain) * vignette

    return _normalize_to_uint8(canvas)


def _generate_brain_mri(size: int = 384, with_lesion: bool = True, seed: int = 108) -> np.ndarray:
    """
    Synthesize an axial Brain MRI-style grayscale slice.
    - When with_lesion=True, mimics a T2/FLAIR-like contrast with bright CSF rim
      and a focal hyperintense lesion in the upper-right hemisphere.
    - When with_lesion=False, mimics a clean T1-like symmetric baseline slice.
    """
    rng = np.random.default_rng(seed)
    xx, yy = _create_coordinate_grid(size)

    canvas = np.full((size, size), 10.0, dtype=np.float32)

    # 1. Outer skull / scalp ellipse
    skull_dist = (xx / 0.66) ** 2 + (yy / 0.80) ** 2
    scalp_ring = np.exp(-(((skull_dist - 0.96) / 0.06) ** 2)) * 95.0
    brain_mask = (skull_dist < 0.84).astype(np.float32)
    brain_smooth = cv2.GaussianBlur(brain_mask, (11, 11), 3)

    # 2. Parenchyma base intensity and cortical sulci folds
    parenchyma_base = 108.0 if with_lesion else 122.0
    canvas += brain_smooth * parenchyma_base + scalp_ring

    # Create subtle gyral/sulcal texture using smoothed random noise + radial ripples
    raw_noise = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    sulci_texture = cv2.GaussianBlur(raw_noise, (17, 17), 4.5)
    radial_r = np.sqrt((xx / 0.66) ** 2 + (yy / 0.80) ** 2)
    cortex_band = np.exp(-(((radial_r - 0.78) / 0.10) ** 2))
    canvas += brain_smooth * (sulci_texture * 32.0 - cortex_band * 16.0)

    # 3. Midline falx cerebri
    falx = np.exp(-((xx / 0.018) ** 2)) * brain_smooth * (np.abs(yy) < 0.72)
    canvas -= falx * 28.0

    # 4. Butterfly-shaped lateral ventricles
    ventricle_r = np.exp(-(((xx + 0.09) / 0.065) ** 2 + ((yy + 0.02 + 0.35 * xx) / 0.18) ** 2))
    ventricle_l = np.exp(-(((xx - 0.09) / 0.065) ** 2 + ((yy + 0.02 - 0.35 * xx) / 0.18) ** 2))
    ventricles = np.clip(ventricle_r + ventricle_l, 0.0, 1.0)
    # Dark CSF in T1/FLAIR-suppressed ventricles
    canvas -= ventricles * 78.0

    # 5. Optional focal hyperintense lesion (viewer upper-right hemisphere)
    if with_lesion:
        # Edema halo + bright rim-enhancing nodule
        lesion_dist = np.sqrt(((xx - 0.28) / 0.13) ** 2 + ((yy + 0.20) / 0.12) ** 2)
        edema = np.exp(-(lesion_dist ** 2) * 0.9) * 78.0
        bright_rim = np.exp(-(((lesion_dist - 0.52) / 0.24) ** 2)) * 96.0
        necrotic_core = np.exp(-(lesion_dist ** 2) * 5.0) * 32.0
        canvas += (edema + bright_rim - necrotic_core) * brain_smooth

    # 6. MRI Rician-like subtle noise & smooth vignette
    noise = rng.normal(0.0, 2.8, (size, size)).astype(np.float32)
    canvas = np.where(skull_dist < 1.08, canvas + noise, canvas + noise * 0.35)

    return _normalize_to_uint8(canvas)


def generate_sample_image(case_key: str, size: int = 384) -> Tuple[Image.Image, SampleCase]:
    """
    Generate one of the built-in synthetic sample images by key.

    Parameters
    ----------
    case_key : str
        One of the keys defined in SAMPLE_CASES.
    size : int
        Output square resolution in pixels (default 384).

    Returns
    -------
    (PIL.Image.Image, SampleCase)
        RGB-converted PIL Image (safe for both PyTorch transforms and OpenCV overlays)
        and its corresponding metadata record.
    """
    case_lookup: Dict[str, SampleCase] = {case.key: case for case in SAMPLE_CASES}
    if case_key not in case_lookup:
        available = ", ".join(case_lookup.keys())
        raise ValueError(f"Unknown sample case '{case_key}'. Available keys: {available}")

    if case_key == "chest_xray_opacity":
        gray = _generate_chest_xray(size=size, with_opacity=True, seed=42)
    elif case_key == "chest_xray_normal":
        gray = _generate_chest_xray(size=size, with_opacity=False, seed=77)
    elif case_key == "brain_mri_lesion":
        gray = _generate_brain_mri(size=size, with_lesion=True, seed=108)
    else:  # "brain_mri_normal"
        gray = _generate_brain_mri(size=size, with_lesion=False, seed=215)

    # Convert single-channel grayscale to 3-channel RGB so models & heatmaps behave identically
    rgb_image = Image.fromarray(gray, mode="L").convert("RGB")
    return rgb_image, case_lookup[case_key]


def load_uploaded_image(file_obj: Union[str, BinaryIO]) -> Image.Image:
    """
    Safely open a user-uploaded PNG/JPG/JPEG image and normalize it to RGB.

    Handles EXIF orientation tags, 16-bit grayscale, palette PNGs, and RGBA
    transparency without crashing.
    """
    try:
        with Image.open(file_obj) as raw_img:
            # Respect camera/scanner EXIF orientation if present
            img = ImageOps.exif_transpose(raw_img)

            # Handle 16-bit grayscale medical exports (mode "I;16" or "I")
            if img.mode.startswith("I"):
                arr = np.array(img, dtype=np.float32)
                max_val = float(arr.max()) if arr.size else 1.0
                min_val = float(arr.min()) if arr.size else 0.0
                denom = max(max_val - min_val, 1e-6)
                scaled = ((arr - min_val) / denom * 255.0).astype(np.uint8)
                return Image.fromarray(scaled, mode="L").convert("RGB")

            # Composite transparent PNGs onto a dark background
            if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
                composited = Image.alpha_composite(background, rgba)
                return composited.convert("RGB")

            return img.convert("RGB")
    except Exception as exc:
        raise ValueError(
            "Unable to decode the uploaded file as a valid PNG/JPG/JPEG image."
        ) from exc
