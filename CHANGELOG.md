# Changelog

All notable changes to **SatelliteIQ — Automated Road Extraction & Multitemporal Satellite Analysis** are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).  
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [2.0.0] — 2026-03-14

### 🚀 Major Upgrade — FastAPI Platform Redesign

This is a complete architectural overhaul. The monolithic Streamlit script has been replaced with a production-grade FastAPI backend + premium SPA frontend, serving 8 specialized AI capabilities through dedicated REST API endpoints.

### Added
- **FastAPI backend** (`main.py`) with full async support, CORS, and auto-generated Swagger UI at `/docs`
- **Model lifespan loading** — U-Net, SAM_CD, and FastSAM loaded once at startup via `@asynccontextmanager`, accessible via `app.state`
- **`model_utils.py`** — centralized model loading and all inference logic with clean separation from API layer
- **`routers/segment.py`** — 4 segmentation endpoints:
  - `POST /api/segment/land-cover` — multi-class land cover (roads, buildings, vegetation, water)
  - `POST /api/segment/edges` — Canny + Sobel edge detection
  - `POST /api/segment/multiscale` — image pyramid multi-scale analysis (0.5×, 1×, 1.5×)
  - `POST /api/segment/medical` — CLAHE-enhanced organ/lesion delineation
- **`routers/change.py`** — `POST /api/change/detect` — SAM_CD bi-temporal change detection
- **`routers/detect.py`** — `POST /api/detect/proposals` — FastSAM auto object proposals
- **`routers/edit.py`** — `POST /api/edit/interactive` — click-to-isolate FastSAM segmentation
- **`routers/ai.py`** — Gemini 1.5 Flash analysis (`/api/ai/analyze`, `/api/ai/compare`)
- **`routers/batch.py`** — batch processing with ZIP streaming download
- **`frontend/index.html`** — Premium dark-theme SPA with 8 capability tabs, drag-and-drop upload, before/after comparison slider, canvas click for interactive segmentation
- **`frontend/style.css`** — Deep space glassmorphism design system (`#080c18` bg, `#6c63ff` accent, `backdrop-filter: blur`)
- **`frontend/app.js`** — Vanilla JS: AJAX FormData requests, drag-drop, compare slider, canvas click, coverage bar animation, real-time model status chips
- **`Dockerfile`** — Multi-stage build, 2 uvicorn workers, OpenCV system deps
- **`docker-compose.yml`** — Volume-mounted model weights (keeps image small), healthcheck
- **`requirements_api.txt`** — FastAPI-specific dependency manifest
- **`README.md`** — Comprehensive documentation: architecture diagram, model descriptions, quickstart, full API reference, Docker guide, dev guide
- **`STUDY_NOTES.md`** — Deep study notes covering every technology from scratch (16 sections, 10-week study roadmap)
- **`.gitignore`** — Covers Python bytecode, virtual environments, model weights, secrets, OS junk

### Changed
- **SAM_CD model loading** — switched from incorrect inline `SimpleSAMCD` to the real `SAM_CD` class from `models/SAM_CD.py`
- **FastSAM import** — updated from legacy bundled fastsam v1 import (`from .FastSAM.fastsam import FastSAM`) to modern ultralytics v8 package (`from ultralytics import FastSAM`)
- **SAM_CD eval mode** — fixed `NotImplementedError` from FastSAM v8's overridden `.eval()` by manually iterating submodules and setting `.training = False`
- **Model checkpoint loading** — switched to `strict=False` to correctly handle missing FastSAM backbone keys (backbone is frozen during training and not saved in checkpoint)

### Fixed
- `[Errno 2] No such file or directory: 'SecondModel_e42_OA99.24_F86.73_IoU79.30.pth'` — updated to use the correct checkpoint file `Ssecond.pth`
- Missing `__init__.py` files in `models/` and `models/FastSAM/` — created to make them proper Python packages
- Legacy ultralytics v1 API incompatibility in `models/SAM_CD.py` and `SAM-CD/models/SAM_CD.py`
- All Streamlit deprecation warnings (`use_container_width`, `folium_static`)

### Removed
- Deleted junk/scratch files: `ls*.txt`, `LS2.TXT`, `15cp.txt`, `fls.txt`, `sdump1.txt`, `udump.txt`, `udump2.txt`
- Removed `secrets.toml`, `st.secrets` (security risk — now in `.gitignore`)
- Removed `batch_processing/` directory (replaced by `/api/batch/process` endpoint)
- Removed duplicate model files: `UNET.h5`, `UNET.onnx` (superseded by `firstunet.h5`)

---

## [1.0.0] — Initial Release

### Added
- Streamlit application (`app.py`) with the following tabs:
  - **Road Extraction** — U-Net inference on single satellite images with threshold slider
  - **Change Detection** — Preliminary change detection (single model, single image)
  - **Map Integration** — Folium interactive satellite map with draw tools
  - **Batch Processing** — Multi-file upload with PDF report generation
  - **AI Analysis** — Gemini AI analysis of uploaded images
- U-Net model loading from `firstunet.h5` (TensorFlow/Keras)
- SAM_CD model loading from `Ssecond.pth` (PyTorch)
- FPDF-based PDF report generation for batch processing
- Gemini 1.5 Flash integration for image analysis
- Folium + streamlit-folium map component with satellite tile layer
- `requirements.txt` for Streamlit dependencies

---

## Version History Summary

| Version | Date | Highlights |
|---------|------|-----------|
| 2.0.0 | 2026-03-14 | FastAPI redesign, 8 capability endpoints, premium SPA, Docker support |
| 1.0.0 | Initial | Streamlit MVP: U-Net segmentation, basic change detection, Gemini AI |
