"""routers/ai.py — /api/ai/* endpoints"""
import base64, io
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse
from PIL import Image

router = APIRouter()


def _analyze(pil_img: Image.Image, prompt: str, api_key: str) -> str:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    response = model.generate_content([
        prompt,
        {"mime_type": "image/png", "data": buf.getvalue()},
    ])
    return response.text


@router.post("/analyze")
async def analyze(
    request:  Request,
    image:    UploadFile = File(...),
    analysis_type: str   = Form("general"),
    custom_prompt: str   = Form(""),
):
    """
    Gemini AI deep-dive analysis. analysis_type one of:
    general | road_network | change_detection | medical | environmental | infrastructure
    """
    api_key = request.app.state.gemini_key
    if not api_key:
        return JSONResponse({"error": "Gemini API key not configured"}, 503)

    prompts = {
        "general":          "Analyse this satellite/medical image comprehensively. Identify features, patterns, anomalies, and provide actionable insights.",
        "road_network":     "Analyse the road network in this satellite image. Describe connectivity, quality, gaps, and recommend improvements.",
        "change_detection": "Describe what has changed in this satellite scene. Focus on land-cover changes, new construction, deforestation or flooding.",
        "medical":          "Analyse this medical image. Identify visible structures, potential anomalies, boundary characteristics, and clinical significance.",
        "environmental":    "Assess the environmental state of this scene. Identify vegetation health, water bodies, erosion, pollution indicators.",
        "infrastructure":   "Evaluate infrastructure in this image. Assess roads, buildings, utilities, urban density and development patterns.",
    }
    prompt = custom_prompt if custom_prompt.strip() else prompts.get(analysis_type, prompts["general"])
    pil    = Image.open(io.BytesIO(await image.read()))

    try:
        text = _analyze(pil, prompt, api_key)
        return JSONResponse({"analysis": text, "type": analysis_type})
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


@router.post("/compare")
async def compare_images(
    request:       Request,
    image_before:  UploadFile = File(...),
    image_after:   UploadFile = File(...),
    custom_prompt: str        = Form(""),
):
    """Compare two images with Gemini AI and describe differences."""
    api_key = request.app.state.gemini_key
    if not api_key:
        return JSONResponse({"error": "Gemini API key not configured"}, 503)

    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = custom_prompt or (
        "Compare these two satellite images taken at different times. "
        "Describe all notable changes: new buildings, road changes, vegetation loss or gain, "
        "flooding, urban sprawl, deforestation, or any other land-cover change."
    )
    def _to_bytes(upload: UploadFile, data: bytes) -> dict:
        return {"mime_type": "image/png", "data": data}

    b1 = await image_before.read()
    b2 = await image_after.read()
    try:
        response = model.generate_content([prompt, {"mime_type": "image/png", "data": b1},
                                                    {"mime_type": "image/png", "data": b2}])
        return JSONResponse({"analysis": response.text})
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)
