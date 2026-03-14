"""
model_utils.py
Core model loading + inference helpers for the Satellite Intelligence Platform.
All inference functions return PIL images or dicts of results.
"""
import os
import sys
import base64
import io
import logging
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import cv2
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image, ImageOps, ImageEnhance
import matplotlib.cm as cm

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SAM_CD_ROOT  = os.path.join(PROJECT_ROOT, "SAM-CD")
TARGET_SIZE  = (256, 256)

# Land-cover colour palette (class_idx → RGB)
# Derived from probability thresholds of the binary UNET output:
#   0.80-1.00 → roads/impervious surface (white)
#   0.60-0.80 → buildings / built-up (red)
#   0.40-0.60 → dense vegetation (dark-green)
#   0.20-0.40 → sparse vegetation / agriculture (lime)
#   0.00-0.20 → bare soil / water (blue)
LAND_PALETTE: Dict[int, Tuple[int,int,int]] = {
    4: (240, 240, 255),   # roads / impervious — near-white
    3: (220,  60,  60),   # buildings — red
    2: ( 34, 139,  34),   # dense vegetation — forest-green
    1: (144, 238,  80),   # sparse vegetation — lime
    0: ( 30, 100, 200),   # bare soil / water — blue
}
CLASS_NAMES = {4: "Roads", 3: "Buildings", 2: "Dense Vegetation", 1: "Sparse Vegetation", 0: "Bare Soil / Water"}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def img_to_b64(pil_img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


def pil_to_tensor(pil_img: Image.Image, size: Tuple[int,int] = TARGET_SIZE) -> torch.Tensor:
    """PIL → normalised float32 tensor [1, 3, H, W]."""
    pil_img = pil_img.convert("RGB").resize(size, Image.LANCZOS)
    tfm = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return tfm(pil_img).unsqueeze(0)


def pil_to_numpy(pil_img: Image.Image, size: Tuple[int,int] = TARGET_SIZE) -> np.ndarray:
    """PIL → normalised float32 numpy [1, H, W, 3]."""
    pil_img = pil_img.convert("RGB").resize(size, Image.LANCZOS)
    arr = np.array(pil_img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)


def prob_to_color_overlay(prob: np.ndarray, alpha: float = 0.6) -> Image.Image:
    """
    Convert a 2-D probability map [0,1] to an RGBA colour overlay using
    the LAND_PALETTE thresholds. Returns RGBA PIL image.
    """
    h, w = prob.shape
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    thresholds = [0.20, 0.40, 0.60, 0.80, 1.01]
    for i, (lo, hi) in enumerate(zip([0]+thresholds[:-1], thresholds)):
        mask = (prob >= lo) & (prob < hi)
        r, g, b = LAND_PALETTE[i]
        overlay[mask] = [r, g, b, int(alpha * 255)]
    return Image.fromarray(overlay, mode="RGBA")


def apply_color_overlay(base_pil: Image.Image, overlay_rgba: Image.Image) -> Image.Image:
    base_rgba = base_pil.convert("RGBA").resize(overlay_rgba.size, Image.LANCZOS)
    return Image.alpha_composite(base_rgba, overlay_rgba).convert("RGB")


def heatmap_from_prob(prob: np.ndarray, colormap: str = "jet") -> Image.Image:
    cmap = cm.get_cmap(colormap)
    rgba = cmap(np.clip(prob, 0, 1))
    rgb  = (rgba[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb)


def edge_map(pil_img: Image.Image) -> Image.Image:
    """Canny + Sobel combined edge map."""
    gray = np.array(pil_img.convert("L"))
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blur, 50, 150)
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    sobel  = np.uint8(np.clip(np.sqrt(sobelx**2 + sobely**2) / 4, 0, 255))
    combined = cv2.addWeighted(canny, 0.6, sobel, 0.4, 0)
    # colour edges green on dark
    rgb = np.zeros((*gray.shape, 3), dtype=np.uint8)
    rgb[combined > 40] = [0, 255, 100]
    return Image.fromarray(rgb)


def stats_from_mask(change_mask: np.ndarray) -> Dict[str, Any]:
    total = change_mask.size
    changed = int(np.sum(change_mask > 0))
    pct = round(changed / total * 100, 2)
    return {"changed_pixels": changed, "total_pixels": total, "change_percent": pct}


# ─────────────────────────────────────────────
# Model Loaders
# ─────────────────────────────────────────────
def load_unet():
    """Load Keras UNET from firstunet.h5."""
    import tensorflow as tf

    class _Conv2DTranspose(tf.keras.layers.Conv2DTranspose):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    try:
        model = tf.keras.models.load_model(
            os.path.join(PROJECT_ROOT, "firstunet.h5"),
            custom_objects={"Conv2DTranspose": _Conv2DTranspose},
        )
        logger.info("UNET loaded OK")
        return model
    except Exception as e:
        logger.error(f"UNET load failed: {e}")
        return None


def load_samcd():
    """Load SAM_CD model + Ssecond.pth checkpoint."""
    for p in [PROJECT_ROOT, SAM_CD_ROOT]:
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from models.SAM_CD import SAM_CD
        fastsam_pt = os.path.join(SAM_CD_ROOT, "models", "FastSAM", "FastSAM-x.pt")
        # Fall back to project root download location
        if not os.path.exists(fastsam_pt):
            fastsam_pt = "FastSAM-x.pt"
        model = SAM_CD(num_embed=8, model_name=fastsam_pt, device="cpu",
                       conf=0.4, iou=0.9, imgsz=1024)
        ckpt = torch.load(os.path.join(PROJECT_ROOT, "Ssecond.pth"), map_location="cpu")
        sd = ckpt.get("state_dict", ckpt)
        model.load_state_dict(sd, strict=False)
        # Set eval mode bypassing FastSAM override
        for m in model.modules():
            if isinstance(m, nn.Module) and not isinstance(m, type(model.model)):
                m.training = False
        if hasattr(model.model, "model") and isinstance(model.model.model, nn.Module):
            nn.Module.eval(model.model.model)
        logger.info("SAM_CD loaded OK")
        return model
    except Exception as e:
        logger.error(f"SAM_CD load failed: {e}")
        return None


def load_fastsam_backbone(model_name: str = "FastSAM-x.pt"):
    """Load FastSAM directly from ultralytics for object proposal tasks."""
    try:
        from ultralytics import FastSAM
        m = FastSAM(model_name)
        logger.info("FastSAM backbone loaded OK")
        return m
    except Exception as e:
        logger.error(f"FastSAM load failed: {e}")
        return None


# ─────────────────────────────────────────────
# Inference Helpers
# ─────────────────────────────────────────────
def run_land_cover_segmentation(
    pil_img: Image.Image,
    unet_model,
    threshold: float = 0.5,
    alpha: float = 0.6,
) -> Dict[str, Any]:
    """UNET single-image land cover segmentation."""
    arr = pil_to_numpy(pil_img)
    with torch.no_grad():
        pred = unet_model.predict(arr)            # (1, H, W, 1)
    prob = np.squeeze(pred)                       # (H, W)

    overlay_rgba = prob_to_color_overlay(prob, alpha)
    result_rgb   = apply_color_overlay(pil_img.resize(TARGET_SIZE), overlay_rgba)
    heatmap      = heatmap_from_prob(prob)
    binary       = ((prob > threshold) * 255).astype(np.uint8)

    # Class coverage stats
    coverage = {}
    thresholds = [0.00, 0.20, 0.40, 0.60, 0.80, 1.01]
    for i, (lo, hi) in enumerate(zip(thresholds[:-1], thresholds[1:])):
        mask = (prob >= lo) & (prob < hi)
        coverage[CLASS_NAMES[i]] = round(float(mask.mean()) * 100, 1)

    return {
        "overlay_b64":  img_to_b64(result_rgb),
        "heatmap_b64":  img_to_b64(heatmap),
        "binary_b64":   img_to_b64(Image.fromarray(binary)),
        "coverage":     coverage,
        "prob_min":     float(prob.min()),
        "prob_max":     float(prob.max()),
        "prob_mean":    float(prob.mean()),
    }


def run_edge_detection(pil_img: Image.Image) -> Dict[str, Any]:
    """Sobel + Canny edge detection."""
    resized = pil_img.resize(TARGET_SIZE)
    edges   = edge_map(resized)
    # Also return overlay on original
    base_arr = np.array(resized.convert("RGB"))
    edge_arr = np.array(edges)
    blended  = cv2.addWeighted(base_arr, 0.55, edge_arr, 0.75, 0)
    return {
        "edges_b64":   img_to_b64(edges),
        "overlay_b64": img_to_b64(Image.fromarray(blended)),
    }


def run_multiscale_segmentation(
    pil_img: Image.Image,
    unet_model,
    scales: List[float] = [0.5, 1.0, 1.5],
) -> Dict[str, Any]:
    """Multi-scale UNET: run at multiple resolutions, average prob maps."""
    probs = []
    base_arr = None
    for scale in scales:
        size = (int(TARGET_SIZE[0]*scale), int(TARGET_SIZE[1]*scale))
        arr  = pil_to_numpy(pil_img, size=size)
        pred = unet_model.predict(arr)
        prob = np.squeeze(pred)
        # resize all to TARGET_SIZE for averaging
        prob_resized = cv2.resize(prob, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
        probs.append(prob_resized)
    avg_prob = np.mean(probs, axis=0)
    overlay_rgba = prob_to_color_overlay(avg_prob, 0.65)
    result_rgb   = apply_color_overlay(pil_img.resize(TARGET_SIZE), overlay_rgba)
    heatmap      = heatmap_from_prob(avg_prob)
    return {
        "overlay_b64": img_to_b64(result_rgb),
        "heatmap_b64": img_to_b64(heatmap),
        "scales_used": scales,
    }


def run_medical_segmentation(
    pil_img: Image.Image,
    unet_model,
    alpha: float = 0.55,
) -> Dict[str, Any]:
    """
    Medical-domain segmentation: convert to grayscale + CLAHE pre-processing,
    then run UNET; colour overlay uses medical palette (lesion=red, organ=green).
    """
    gray = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    enhanced_pil = Image.fromarray(enhanced_rgb)

    arr  = pil_to_numpy(enhanced_pil)
    pred = unet_model.predict(arr)
    prob = np.squeeze(pred)

    # Medical palette: high prob = lesion (red), mid = organ (green), low = bg (dark)
    h, w  = prob.shape
    med   = np.zeros((h, w, 3), dtype=np.uint8)
    med[prob > 0.7]  = [220,  50,  50]   # lesion
    med[(prob > 0.4) & (prob <= 0.7)] = [50, 200,  80]  # organ
    med[prob <= 0.4] = [20,   20,  30]   # background

    base = enhanced_pil.resize(TARGET_SIZE).convert("RGB")
    blended = cv2.addWeighted(np.array(base), 1-alpha, med, alpha, 0)
    return {
        "overlay_b64":  img_to_b64(Image.fromarray(blended)),
        "enhanced_b64": img_to_b64(enhanced_pil.resize(TARGET_SIZE)),
        "prob_mean":    float(prob.mean()),
        "lesion_pct":   round(float((prob > 0.7).mean()) * 100, 2),
        "organ_pct":    round(float(((prob > 0.4) & (prob <= 0.7)).mean()) * 100, 2),
    }


def run_change_detection(
    img1: Image.Image,
    img2: Image.Image,
    samcd_model,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """SAM_CD bi-temporal change detection."""
    t1 = pil_to_tensor(img1)
    t2 = pil_to_tensor(img2)
    with torch.no_grad():
        outC, outA, outB = samcd_model(t1, t2)
    prob_c = torch.sigmoid(outC).squeeze().numpy()   # (H, W)

    change_mask = ((prob_c > threshold) * 255).astype(np.uint8)
    stats = stats_from_mask(change_mask)

    # Change heatmap (red=changed)
    h, w  = prob_c.shape
    heat  = np.zeros((h, w, 3), dtype=np.uint8)
    heat[..., 0] = (prob_c * 255).astype(np.uint8)  # red channel

    # Overlay on later image
    later = np.array(img2.resize((w, h)).convert("RGB"))
    blended = cv2.addWeighted(later, 0.65, heat, 0.45, 0)

    # Per-image segmentation preview from SAM_CD embeddings
    prob_a = torch.sigmoid(outA).squeeze(0).mean(0).numpy()
    prob_b = torch.sigmoid(outB).squeeze(0).mean(0).numpy()

    return {
        "change_heatmap_b64":  img_to_b64(heatmap_from_prob(prob_c, "hot")),
        "change_overlay_b64":  img_to_b64(Image.fromarray(blended)),
        "before_seg_b64":      img_to_b64(heatmap_from_prob(np.clip(prob_a, 0, 1))),
        "after_seg_b64":       img_to_b64(heatmap_from_prob(np.clip(prob_b, 0, 1))),
        "change_mask_b64":     img_to_b64(Image.fromarray(change_mask)),
        "stats":               stats,
    }


def run_object_proposals(
    pil_img: Image.Image,
    fastsam_model,
    conf: float = 0.35,
    iou: float  = 0.8,
) -> Dict[str, Any]:
    """FastSAM auto object proposals — returns bounding boxes + annotated image."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        pil_img.save(tmp.name)
        tmp_path = tmp.name
    try:
        results = fastsam_model(tmp_path, device="cpu", conf=conf, iou=iou,
                                retina_masks=True, imgsz=640)
        result  = results[0]
        annotated = Image.fromarray(result.plot()[..., ::-1])  # BGR→RGB
        boxes_data = []
        if result.boxes is not None:
            for box in result.boxes.xyxy.tolist():
                boxes_data.append({"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]})
    finally:
        os.unlink(tmp_path)
    return {
        "annotated_b64": img_to_b64(annotated),
        "proposals":     len(boxes_data),
        "boxes":         boxes_data[:50],   # cap at 50
    }


def run_interactive_segment(
    pil_img: Image.Image,
    fastsam_model,
    click_x: float,  # normalised [0,1]
    click_y: float,
    conf: float = 0.3,
) -> Dict[str, Any]:
    """FastSAM prompt-based segmentation — isolate object clicked by user."""
    import tempfile
    from models.FastSAM.fastsam import FastSAMPrompt
    w, h = pil_img.size
    px, py = int(click_x * w), int(click_y * h)

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        pil_img.save(tmp.name)
        tmp_path = tmp.name
    try:
        results     = fastsam_model(tmp_path, device="cpu", conf=conf, retina_masks=True, imgsz=640)
        prompt_proc = FastSAMPrompt(tmp_path, results, device="cpu")
        ann         = prompt_proc.point_prompt(points=[[px, py]], pointlabel=[1])
        if ann is not None and len(ann) > 0:
            mask = ann[0].astype(np.uint8) * 255
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
    finally:
        os.unlink(tmp_path)

    # Draw mask overlay
    base  = np.array(pil_img.convert("RGB"))
    color = np.zeros_like(base)
    color[mask > 0] = [0, 200, 255]
    blended = cv2.addWeighted(base, 0.6, color, 0.4, 0)
    # Draw click point
    cv2.circle(blended, (px, py), 6, (255, 255, 0), -1)

    isolated = base.copy()
    isolated[mask == 0] = 0

    return {
        "overlay_b64":  img_to_b64(Image.fromarray(blended)),
        "isolated_b64": img_to_b64(Image.fromarray(isolated)),
        "mask_b64":     img_to_b64(Image.fromarray(mask)),
        "click":        {"x": px, "y": py},
    }
