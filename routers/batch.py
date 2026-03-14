"""routers/batch.py — /api/batch/* endpoints"""
import io, zipfile
from fastapi import APIRouter, UploadFile, File, Form, Request
from fastapi.responses import JSONResponse, StreamingResponse
from PIL import Image
import model_utils as mu

router = APIRouter()


@router.post("/process")
async def batch_process(
    request:   Request,
    images:    list[UploadFile] = File(...),
    mode:      str              = Form("segment"),  # segment | edges | multiscale
    threshold: float            = Form(0.5),
):
    """
    Batch process multiple images. Mode: segment | edges | multiscale.
    Returns a ZIP file containing all result overlay images.
    """
    unet = request.app.state.unet
    results_zip = io.BytesIO()

    with zipfile.ZipFile(results_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for upload in images:
            data = await upload.read()
            pil  = Image.open(io.BytesIO(data))
            stem = upload.filename.rsplit(".", 1)[0]

            try:
                if mode == "edges":
                    res = mu.run_edge_detection(pil)
                    overlay_b64 = res["overlay_b64"]
                elif mode == "multiscale":
                    if unet is None:
                        continue
                    res = mu.run_multiscale_segmentation(pil, unet)
                    overlay_b64 = res["overlay_b64"]
                else:
                    if unet is None:
                        continue
                    res = mu.run_land_cover_segmentation(pil, unet, threshold)
                    overlay_b64 = res["overlay_b64"]

                import base64
                img_bytes = base64.b64decode(overlay_b64)
                zf.writestr(f"{stem}_result.png", img_bytes)
            except Exception as e:
                zf.writestr(f"{stem}_error.txt", str(e))

    results_zip.seek(0)
    return StreamingResponse(
        results_zip,
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=batch_results.zip"},
    )


@router.post("/change-pairs")
async def batch_change_pairs(
    request: Request,
    images_before: list[UploadFile] = File(...),
    images_after:  list[UploadFile] = File(...),
    threshold: float                = Form(0.5),
):
    """
    Batch change detection for multiple image pairs.
    Returns JSON list of per-pair change statistics.
    """
    samcd = request.app.state.samcd
    if samcd is None:
        return JSONResponse({"error": "SAM_CD model not loaded"}, 503)
    if len(images_before) != len(images_after):
        return JSONResponse({"error": "Number of before/after images must match"}, 400)

    results = []
    for before, after in zip(images_before, images_after):
        try:
            img1 = Image.open(io.BytesIO(await before.read()))
            img2 = Image.open(io.BytesIO(await after.read()))
            res  = mu.run_change_detection(img1, img2, samcd, threshold)
            results.append({
                "file": before.filename,
                "stats": res["stats"],
                "change_heatmap_b64": res["change_heatmap_b64"],
            })
        except Exception as e:
            results.append({"file": before.filename, "error": str(e)})
    return JSONResponse({"results": results})
