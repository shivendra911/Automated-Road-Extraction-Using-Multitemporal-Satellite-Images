"""routers/detect.py — /api/detect/* endpoints"""
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from PIL import Image
import io, model_utils as mu

router = APIRouter()


@router.post("/proposals")
async def object_proposals(
    request: Request,
    image: UploadFile = File(...),
    conf: float       = Form(0.35),
    iou: float        = Form(0.8),
):
    """
    Auto object proposal — FastSAM identifies all candidate object regions
    in the image without any human input. Returns annotated image + bounding boxes.
    """
    fastsam = request.app.state.fastsam
    if fastsam is None:
        return JSONResponse({"error": "FastSAM model not loaded"}, 503)
    pil    = Image.open(io.BytesIO(await image.read()))
    result = mu.run_object_proposals(pil, fastsam, conf, iou)
    return JSONResponse(result)
