"""routers/change.py — /api/change/* endpoints"""
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from PIL import Image
import io, model_utils as mu

router = APIRouter()


@router.post("/detect")
async def detect_changes(
    request: Request,
    image_before: UploadFile = File(...),
    image_after:  UploadFile = File(...),
    threshold: float         = Form(0.5),
):
    """
    Bi-temporal change detection with SAM_CD.
    Upload two satellite images (before + after) to get a change heatmap,
    overlay, statistics, and per-image segmentation previews.
    """
    samcd = request.app.state.samcd
    if samcd is None:
        return JSONResponse({"error": "SAM_CD model not loaded"}, 503)
    img1 = Image.open(io.BytesIO(await image_before.read()))
    img2 = Image.open(io.BytesIO(await image_after.read()))
    result = mu.run_change_detection(img1, img2, samcd, threshold)
    return JSONResponse(result)
