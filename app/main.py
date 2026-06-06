from __future__ import annotations

import io
from functools import lru_cache

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .model_registry import (
    ModelRegistry,
    disease_key_for,
    display_name_for,
    is_healthy_label,
    severity_for,
)
from .settings import Settings, get_settings

app = FastAPI(title="Smart Farming Ethiopia Inference Service", version="1.0.0")


@lru_cache
def get_registry() -> ModelRegistry:
    return ModelRegistry(get_settings())


def authorize(
    authorization: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    token = settings.inference_token.strip()
    if not token:
        return
    expected = f"Bearer {token}"
    if authorization != expected:
        raise HTTPException(status_code=401, detail="Invalid inference token.")


@app.get("/health")
def health(_: None = Depends(authorize), registry: ModelRegistry = Depends(get_registry)) -> dict:
    return {
        "status": "ok",
        "model_version": registry.version,
        "pixel_scale": registry.pixel_scale,
        "labels_count": registry.labels_count,
        "configured_models_count": registry.configured_models_count,
        "available_models_count": registry.available_models_count,
    }


@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    crop_id: int | None = Form(default=None),
    selected_crop: str | None = Form(default=None),
    _: None = Depends(authorize),
    settings: Settings = Depends(get_settings),
    registry: ModelRegistry = Depends(get_registry),
) -> dict:
    content = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(content))
        pil_image.verify()
        pil_image = Image.open(io.BytesIO(content))
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a valid image.") from exc

    spec = registry.find(crop_id, selected_crop)
    if spec is None:
        return rejected(
            code="MODEL_NOT_CONFIGURED",
            message="No crop-specific disease model is configured for this crop.",
            selected_crop=selected_crop,
            model_version=registry.version,
        )

    if not spec.model_path.is_file():
        return rejected(
            code="MODEL_FILE_MISSING",
            message=f"Configured model file is missing for {spec.crop_name}.",
            selected_crop=selected_crop,
            detected_crop=spec.crop_name,
            model_version=registry.version,
        )

    try:
        label, confidence, top_scores = registry.predict(spec, pil_image)
    except Exception as exc:
        return rejected(
            code="MODEL_RUNTIME_ERROR",
            message=str(exc),
            selected_crop=selected_crop,
            detected_crop=spec.crop_name,
            model_version=registry.version,
        )

    candidate = candidate_payload(label, confidence, spec, top_scores)
    reject_threshold = max(settings.confidence_reject_threshold, spec.confidence_threshold)
    if confidence < reject_threshold:
        return rejected(
            code="LOW_CONFIDENCE",
            message="Model confidence is too low for automatic disease naming.",
            selected_crop=selected_crop,
            detected_crop=spec.crop_name,
            confidence_score=confidence,
            model_version=registry.version,
            candidate=candidate,
        )

    margin = confidence_margin(top_scores)
    if spec.margin_threshold > 0 and margin is not None and margin < spec.margin_threshold:
        return rejected(
            code="AMBIGUOUS_PREDICTION",
            message="Top disease probabilities are too close for automatic disease naming.",
            selected_crop=selected_crop,
            detected_crop=spec.crop_name,
            confidence_score=confidence,
            model_version=registry.version,
            candidate={**candidate, "margin": round(margin, 4)},
        )

    confidence_flag = "high" if confidence >= settings.confidence_high_threshold else "low"
    return {
        "ok": True,
        "gate": 3,
        "selected_crop": selected_crop,
        "detected_crop": spec.crop_name,
        "disease_name": label,
        "display_disease_name": display_name_for(label),
        "disease_key": disease_key_for(label),
        "is_healthy": is_healthy_label(label),
        "severity": severity_for(label, confidence, spec),
        "confidence_score": round(confidence, 4),
        "confidence_flag": confidence_flag,
        "top_scores": top_scores,
        "description": f"Crop-specific inference predicted {label} for {spec.crop_name}.",
        "model_version": spec.model_version or registry.version,
    }


def rejected(
    *,
    code: str,
    message: str,
    selected_crop: str | None,
    model_version: str,
    detected_crop: str | None = None,
    confidence_score: float | None = None,
    candidate: dict | None = None,
) -> dict:
    payload = {
        "ok": False,
        "gate": 0,
        "code": code,
        "message": message,
        "selected_crop": selected_crop,
        "detected_crop": detected_crop,
        "confidence_score": confidence_score,
        "model_version": model_version,
    }
    if candidate is not None:
        payload.update(
            {
                "candidate_disease_name": candidate["disease_name"],
                "candidate_display_disease_name": candidate["display_disease_name"],
                "candidate_disease_key": candidate["disease_key"],
                "candidate_severity": candidate["severity"],
                "candidate_confidence_score": candidate["confidence_score"],
                "candidate_is_healthy": candidate["is_healthy"],
                "top_scores": candidate["top_scores"],
            }
        )
        if "margin" in candidate:
            payload["margin"] = candidate["margin"]
    return payload


def candidate_payload(
    label: str,
    confidence: float,
    spec,
    top_scores: list[dict[str, float | str]],
) -> dict:
    return {
        "disease_name": label,
        "display_disease_name": display_name_for(label),
        "disease_key": disease_key_for(label),
        "severity": severity_for(label, confidence, spec),
        "confidence_score": round(confidence, 4),
        "is_healthy": is_healthy_label(label),
        "top_scores": top_scores,
    }


def confidence_margin(top_scores: list[dict[str, float | str]]) -> float | None:
    if len(top_scores) < 2:
        return None
    first = top_scores[0].get("score")
    second = top_scores[1].get("score")
    if not isinstance(first, (float, int)) or not isinstance(second, (float, int)):
        return None
    return max(0.0, float(first) - float(second))
