"""routers/edit.py — /api/edit/* endpoints"""
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from PIL import Image
import io, model_utils as mu

router = APIRouter()


@router.post("/interactive")
async def interactive_segment(
    request: Request,
    image:   UploadFile = File(...),
    click_x: float      = Form(...),   # normalised [0.0 – 1.0]
    click_y: float      = Form(...),
    conf: float         = Form(0.3),
):
    """
    Interactive click-to-isolate segmentation using FastSAM.
    User clicks a point on the image (normalised coords); the model
    segments and isolates the object at that location.
    """
    fastsam = request.app.state.fastsam
    if fastsam is None:
        return JSONResponse({"error": "FastSAM model not loaded"}, 503)
    pil    = Image.open(io.BytesIO(await image.read()))
    result = mu.run_interactive_segment(pil, fastsam, click_x, click_y, conf)
    return JSONResponse(result)
