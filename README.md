# 🛰️ SatelliteIQ — Multitemporal Satellite Intelligence Platform

> **FastAPI + SPA platform for AI-powered satellite and medical image analysis.**  
> Runs multiple deep learning models (U-Net, SAM_CD, FastSAM) with a Gemini AI integration, all served through a premium dark-themed web interface.

---

## Table of Contents

1. [Features](#features)
2. [Architecture Overview](#architecture-overview)
3. [Project Structure](#project-structure)
4. [Models](#models)
5. [Quick Start](#quick-start)
6. [Docker Deployment](#docker-deployment)
7. [API Reference](#api-reference)
8. [Frontend Usage](#frontend-usage)
9. [Configuration](#configuration)
10. [Tech Stack](#tech-stack)
11. [Development Guide](#development-guide)

---

## Features

| Capability | Description | Model Used |
|------------|-------------|------------|
| **Land Cover Segmentation** | Detects roads, buildings, dense/sparse vegetation, bare soil with colour overlays | U-Net (UNET) |
| **Edge Detection** | Pixel-level boundary extraction on buildings, field borders, road edges | Canny + Sobel |
| **Multi-Scale Analysis** | Simultaneous detection of large structures and fine details via image pyramids | U-Net |
| **Medical Imaging** | CLAHE-enhanced segmentation for MRI/CT — delineates organs and lesions | U-Net |
| **Bi-Temporal Change Detection** | Upload before/after satellite pair → change heatmap + statistics | SAM_CD |
| **Object Proposals** | Auto-detect all candidate object regions — no human click needed | FastSAM |
| **Interactive Segmentation** | Click a point on an image → instantly isolate that object | FastSAM |
| **AI Analysis** | Gemini 1.5 Flash deep-dive: road networks, environmental, infrastructure, medical | Gemini API |
| **Batch Processing** | Multi-image upload → ZIP of all results | U-Net / FastSAM |

---

## Architecture Overview

```
Browser (SPA)
     │  AJAX / FormData
     ▼
FastAPI (main.py)
├── /api/segment/*  ──► model_utils.run_*()  ──► U-Net (firstunet.h5)
├── /api/change/*   ──► model_utils.run_change_detection()  ──► SAM_CD
├── /api/detect/*   ──► model_utils.run_object_proposals()  ──► FastSAM
├── /api/edit/*     ──► model_utils.run_interactive_segment() ──► FastSAM
├── /api/ai/*       ──► Gemini 1.5 Flash API
└── /api/batch/*    ──► ZIP streaming response
     │
     └── /static/*  ──► frontend/ (HTML + CSS + JS)
```

**Models are loaded once at startup** via FastAPI's `lifespan` context and stored in `app.state`. No re-loading per request.

---

## Project Structure

```
freesatellite/
├── main.py                # FastAPI app entry point
├── model_utils.py         # Model loaders + all inference functions
│
├── routers/               # One router per feature domain
│   ├── __init__.py
│   ├── segment.py         # /api/segment/{land-cover,edges,multiscale,medical}
│   ├── change.py          # /api/change/detect
│   ├── detect.py          # /api/detect/proposals
│   ├── edit.py            # /api/edit/interactive
│   ├── ai.py              # /api/ai/{analyze,compare}
│   └── batch.py           # /api/batch/{process,change-pairs}
│
├── frontend/
│   ├── index.html         # Single-page app (8 capability tabs)
│   ├── style.css          # Dark glassmorphism design system
│   └── app.js             # Vanilla JS – AJAX, drag-drop, canvas, slider
│
├── models/                # SAM_CD model code
│   ├── __init__.py
│   ├── SAM_CD.py          # SAM_CD change detection model class
│   ├── ResNet_CD.py       # ResNet change detection baseline
│   ├── effSAM_CD.py       # EfficientSAM variant
│   └── FastSAM/           # FastSAM inference code
│
├── SAM-CD/                # SAM_CD training project (reference)
│   ├── models/
│   ├── utils/
│   └── ...
│
├── EfficientSAM/          # EfficientSAM code (reference)
│
├── utils/                 # Shared utilities (misc.py, metrics, etc.)
│
├── app.py                 # Legacy Streamlit app (kept as backup)
│
├── Dockerfile             # Multi-stage Docker build
├── docker-compose.yml     # Compose with model file volume mounts
├── requirements_api.txt   # FastAPI runtime dependencies
├── requirements.txt       # Original Streamlit dependencies
│
├── firstunet.h5           # U-Net weights [~24MB] — NOT in git
├── Ssecond.pth            # SAM_CD adapter weights [~10MB] — NOT in git
├── FastSAM-x.pt           # FastSAM backbone [~138MB] — NOT in git
└── gemini_config.py       # API key config — NOT in git
```

---

## Models

### 1. U-Net (`firstunet.h5`)
- **Type:** Keras TensorFlow encoder-decoder (U-Net architecture)
- **Input:** RGB satellite image, resized to 256×256
- **Output:** Single-channel probability map [0, 1] per pixel
- **Trained for:** Satellite road/feature segmentation
- **Used in:** Land Cover, Edges, Multi-Scale, Medical tabs

### 2. SAM_CD (`Ssecond.pth`)
- **Type:** PyTorch — FastSAM backbone + adapter/decoder layers trained on LEVIR-CD dataset
- **Input:** Two tensors of shape `[1, 3, 256, 256]` (before + after image pair)
- **Output:** `(outC, outA, outB)` — change map + per-image segmentation embeddings
- **Trained for:** Bi-temporal change detection in satellite imagery
- **Checkpoint:** Contains only adapter/decoder weights (~10MB). FastSAM backbone weights (`FastSAM-x.pt`) are loaded separately.
- **Used in:** Change Detection tab

### 3. FastSAM (`FastSAM-x.pt`)
- **Type:** PyTorch — FastSAM (YOLO-based segmentation model from Ultralytics)
- **Input:** Any image
- **Output:** Segmentation masks + bounding boxes for all detected objects
- **Used in:** Object Proposals tab, Interactive Edit tab, SAM_CD backbone

---

## Quick Start

### Prerequisites
- Python 3.11+
- ~4GB RAM (for loading all models simultaneously)
- Model weight files (see below)

### 1. Clone and set up virtual environment

```powershell
git clone <your-repo-url>
cd freesatellite
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows
# source .venv/bin/activate  # Linux/Mac
```

### 2. Install dependencies

```powershell
pip install -r requirements_api.txt
```

### 3. Add model weights

Place these files in the project root (they are excluded from git):

| File | Source | Size |
|------|--------|------|
| `firstunet.h5` | Your training run or shared drive | ~24 MB |
| `Ssecond.pth` | Your training run or shared drive | ~10 MB |
| `FastSAM-x.pt` | Auto-downloads from Ultralytics on first run | ~138 MB |

### 4. Configure Gemini API key

Create `gemini_config.py` in the project root:
```python
GEMINI_API_KEY = "your-key-here"
```
Get a free key at [aistudio.google.com](https://raw.githubusercontent.com/shivendra911/Automated-Road-Extraction-Using-Multitemporal-Satellite-Images/master/utils/v2.8.zip).

### 5. Run the server

```powershell
.venv\Scripts\uvicorn.exe main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

---

## Docker Deployment

### Build and run

```bash
docker compose up --build
```

### What the compose file does
- Builds the image from `Dockerfile`
- Mounts model weight files as **read-only volumes** (so the image stays small, you update weights without rebuilding)
- Runs 2 uvicorn workers for concurrency
- Sets up a healthcheck at `/api/models/status`

### Production scaling
To run more workers:
```yaml
# docker-compose.yml — override the CMD
command: uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

---

## API Reference

Interactive docs: **http://localhost:8000/docs** (Swagger UI)

### Health

| Method | Path | Response |
|--------|------|----------|
| `GET` | `/api/models/status` | `{"unet":"loaded","samcd":"loaded","fastsam":"loaded","gemini":"configured"}` |

### Segmentation

#### `POST /api/segment/land-cover`
Multi-class land cover from a single satellite image.

**Form fields:**
- `image` — image file (jpg/png/tif)
- `threshold` — float [0,1], default 0.5
- `alpha` — overlay transparency [0,1], default 0.6

**Response:**
```json
{
  "overlay_b64": "<base64 PNG>",
  "heatmap_b64": "<base64 PNG>",
  "binary_b64":  "<base64 PNG>",
  "coverage": {
    "Roads": 12.3,
    "Buildings": 8.1,
    "Dense Vegetation": 35.2,
    "Sparse Vegetation": 28.4,
    "Bare Soil / Water": 16.0
  }
}
```

#### `POST /api/segment/edges`
Canny + Sobel edge detection.
- **Fields:** `image`
- **Response:** `{ "edges_b64", "overlay_b64" }`

#### `POST /api/segment/multiscale`
Runs U-Net at 3 scales (0.5×, 1×, 1.5×), averages probability maps.
- **Fields:** `image`
- **Response:** `{ "overlay_b64", "heatmap_b64", "scales_used" }`

#### `POST /api/segment/medical`
CLAHE-enhanced segmentation for MRI/CT.
- **Fields:** `image`, `alpha`
- **Response:** `{ "overlay_b64", "enhanced_b64", "lesion_pct", "organ_pct", "prob_mean" }`

### Change Detection

#### `POST /api/change/detect`
Bi-temporal change detection with SAM_CD.
- **Fields:** `image_before`, `image_after`, `threshold`
- **Response:** `{ "change_heatmap_b64", "change_overlay_b64", "before_seg_b64", "after_seg_b64", "change_mask_b64", "stats": { "changed_pixels", "total_pixels", "change_percent" } }`

### Detection

#### `POST /api/detect/proposals`
FastSAM auto-propose all objects in image.
- **Fields:** `image`, `conf` (0.35), `iou` (0.8)
- **Response:** `{ "annotated_b64", "proposals": 42, "boxes": [{x1,y1,x2,y2}, ...] }`

### Interactive Editing

#### `POST /api/edit/interactive`
Click a point → isolate the object there.
- **Fields:** `image`, `click_x` [0–1], `click_y` [0–1], `conf`
- **Response:** `{ "overlay_b64", "isolated_b64", "mask_b64", "click": {x, y} }`

### AI Analysis

#### `POST /api/ai/analyze`
Gemini 1.5 Flash analysis with 6 preset focus types.
- **Fields:** `image`, `analysis_type` (`general` | `road_network` | `change_detection` | `environmental` | `infrastructure` | `medical`), `custom_prompt`
- **Response:** `{ "analysis": "<text>", "type": "..." }`

#### `POST /api/ai/compare`
Compare two images with Gemini.
- **Fields:** `image_before`, `image_after`, `custom_prompt`
- **Response:** `{ "analysis": "<text>" }`

### Batch Processing

#### `POST /api/batch/process`
Process many images; download ZIP.
- **Fields:** `images[]`, `mode` (`segment`|`edges`|`multiscale`), `threshold`
- **Response:** `application/zip` stream

#### `POST /api/batch/change-pairs`
Bulk change detection for many image pairs.
- **Fields:** `images_before[]`, `images_after[]`, `threshold`
- **Response:** `{ "results": [{ "file", "stats", "change_heatmap_b64" }, ...] }`

---

## Frontend Usage

### Land Cover Analysis
1. Drag and drop any satellite image onto the upload zone
2. Adjust **Threshold** (higher = stricter road/building detection)
3. Adjust **Overlay Alpha** (how opaque the colour overlay is)
4. Click **▶ Analyse**
5. Download the overlay or heatmap with ⬇ buttons

### Change Detection
1. Drop the **earlier** satellite image in the top zone
2. Drop the **later** satellite image in the bottom zone
3. Click **🔄 Detect Changes**
4. Drag the **before/after comparison slider** to compare
5. Check **Change Statistics** — an alert fires if >15% of area changed

### Interactive Segmentation
1. Drop any image onto the canvas area
2. **Click anywhere** on the image to segment that object
3. The isolated object and overlay appear on the right

---

## Configuration

| Variable | File | Description |
|----------|------|-------------|
| `GEMINI_API_KEY` | `gemini_config.py` | Gemini 1.5 Flash API key |
| `TARGET_SIZE` | `model_utils.py` | Inference resolution (default 256×256) |
| `LAND_PALETTE` | `model_utils.py` | Colour mapping for land cover classes |
| `--workers` | `Dockerfile` CMD | Number of uvicorn workers |
| `--port` | CLI / compose | Server port (default 8000) |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend framework | FastAPI (Python 3.11) |
| ASGI server | Uvicorn |
| Deep learning (PyTorch) | SAM_CD, FastSAM |
| Deep learning (TensorFlow/Keras) | U-Net |
| Computer vision | OpenCV, Pillow |
| AI language model | Google Gemini 1.5 Flash |
| Frontend | Vanilla HTML5, CSS3, JavaScript |
| Map library | Leaflet.js |
| Containerisation | Docker, Docker Compose |
| Package management | pip / virtualenv |

---

## Development Guide

### Add a new API endpoint

1. Pick the right router file (or create a new one in `routers/`)
2. Add an inference function in `model_utils.py`
3. Create a `@router.post("/your-endpoint")` handler
4. If using a new model, add it to `load_*()` and `lifespan()` in `main.py`
5. Add a new tab in `frontend/index.html` and wire it up in `app.js`

### Run tests

```powershell
# Syntax check all Python files
.venv\Scripts\python.exe -c "
import py_compile, glob
for f in glob.glob('**/*.py', recursive=True):
    if '.venv' not in f:
        py_compile.compile(f, doraise=True)
        print(f'OK: {f}')
"
```

### Upgrade model weights

Just replace the `.h5` / `.pth` / `.pt` files in the project root.  
The models reload on the next server restart (or uvicorn `--reload` picks up changes automatically).
