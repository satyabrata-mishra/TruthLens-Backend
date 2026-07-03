from fastapi import APIRouter, File, UploadFile, HTTPException, Response
from services.prediction import PredictionService

router = APIRouter(
    prefix="/api/predict",
    tags=["Prediction"]
)

@router.post("/normal")
def predict_normal(file: UploadFile = File(...), image: bool = False):
    """
    Normal model prediction endpoint.
    Pass query parameter `image=true` to get the raw PNG heatmap overlay.
    """
    try:
        file_bytes = file.file.read()
        label, confidence, heatmap_base64, png_bytes = PredictionService.predict_and_explain(
            "normal", file_bytes
        )
        if image:
            return Response(content=png_bytes, media_type="image/png")
            
        return {
            "prediction": label,
            "confidence": confidence,
            "heatmap": heatmap_base64
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@router.post("/premium")
def predict_premium(file: UploadFile = File(...), image: bool = False):
    """
    Premium model prediction endpoint (currently points to same custom_cnn model).
    Pass query parameter `image=true` to get the raw PNG heatmap overlay.
    """
    try:
        file_bytes = file.file.read()
        label, confidence, heatmap_base64, png_bytes = PredictionService.predict_and_explain(
            "premium", file_bytes
        )
        if image:
            return Response(content=png_bytes, media_type="image/png")
            
        return {
            "prediction": label,
            "confidence": confidence,
            "heatmap": heatmap_base64
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")
