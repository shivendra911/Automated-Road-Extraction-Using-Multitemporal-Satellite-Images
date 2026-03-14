"""routers/segment.py — /api/segment/* endpoints"""
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from PIL import Image
import io, model_utils as mu

router = APIRouter()


@router.post("/land-cover")
async def land_cover(
    request: Request,
    image: UploadFile = File(...),
    threshold: float  = Form(0.5),
    alpha: float      = Form(0.6),
):
    """Multi-class land cover segmentation (roads, buildings, vegetation, water)."""
    unet = request.app.state.unet
    if unet is None:
        return JSONResponse({"error": "UNET model not loaded"}, 503)
    pil = Image.open(io.BytesIO(await image.read()))
    result = mu.run_land_cover_segmentation(pil, unet, threshold, alpha)
    return JSONResponse(result)


@router.post("/edges")
async def edges(
    request: Request,
    image: UploadFile = File(...),
):
    """Pixel-level boundary / edge detection (Canny + Sobel)."""
    pil    = Image.open(io.BytesIO(await image.read()))
    result = mu.run_edge_detection(pil)
    return JSONResponse(result)


@router.post("/multiscale")
async def multiscale(
    request: Request,
    image: UploadFile = File(...),
):
    """Multi-scale segmentation — detects large structures and fine details simultaneously."""
    unet = request.app.state.unet
    if unet is None:
        return JSONResponse({"error": "UNET model not loaded"}, 503)
    pil    = Image.open(io.BytesIO(await image.read()))
    result = mu.run_multiscale_segmentation(pil, unet)
    return JSONResponse(result)


@router.post("/medical")
async def medical(
    request: Request,
    image: UploadFile = File(...),
    alpha: float      = Form(0.55),
):
    """Medical imaging: CLAHE enhancement + organ/lesion boundary delineation."""
    unet = request.app.state.unet
    if unet is None:
        return JSONResponse({"error": "UNET model not loaded"}, 503)
    pil    = Image.open(io.BytesIO(await image.read()))
    result = mu.run_medical_segmentation(pil, unet, alpha)
    return JSONResponse(result)
