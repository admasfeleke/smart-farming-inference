from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .settings import Settings


def normalize_key(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (value or "").strip().lower()).strip("_")


@dataclass(frozen=True)
class ModelSpec:
    crop_id: int | None
    crop_name: str
    model_path: Path
    labels: list[str]
    input_width: int
    input_height: int
    input_scale: float
    input_mean: list[float]
    input_std: list[float]
    confidence_threshold: float
    margin_threshold: float
    severity_by_label: dict[str, str]
    model_version: str | None = None

    @property
    def crop_key(self) -> str:
        return normalize_key(self.crop_name)


class ModelRegistry:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.version = settings.model_version
        self.pixel_scale = settings.pixel_scale
        self.image_size = settings.image_size
        self.specs: list[ModelSpec] = []
        self._loaded: dict[Path, Any] = {}
        self._load_manifest()

    @property
    def labels_count(self) -> int:
        return sum(len(spec.labels) for spec in self.specs)

    @property
    def configured_models_count(self) -> int:
        return len(self.specs)

    @property
    def available_models_count(self) -> int:
        return sum(1 for spec in self.specs if spec.model_path.is_file())

    def _load_manifest(self) -> None:
        path = self.settings.manifest_path
        if not path.is_file():
            return

        data = json.loads(path.read_text(encoding="utf-8"))
        self.version = str(data.get("version") or self.version)
        self.pixel_scale = str(data.get("pixel_scale") or self.pixel_scale)
        self.image_size = int(data.get("image_size") or self.image_size)
        specs: list[ModelSpec] = []
        for item in data.get("models", []):
            labels = [str(label) for label in item.get("labels", []) if str(label).strip()]
            if not labels:
                continue
            specs.append(
                ModelSpec(
                    crop_id=int(item["crop_id"]) if item.get("crop_id") is not None else None,
                    crop_name=str(item.get("crop_name") or ""),
                    model_path=Path(str(item.get("model_path") or "")),
                    labels=labels,
                    input_width=int(item.get("input_width") or data.get("image_size") or self.image_size),
                    input_height=int(item.get("input_height") or data.get("image_size") or self.image_size),
                    input_scale=float(item.get("input_scale") if item.get("input_scale") is not None else 1.0),
                    input_mean=[float(v) for v in (item.get("input_mean") or [0.0, 0.0, 0.0])],
                    input_std=[float(v) for v in (item.get("input_std") or [1.0, 1.0, 1.0])],
                    confidence_threshold=float(item.get("confidence_threshold") or 0.75),
                    margin_threshold=float(item.get("margin_threshold") or 0.0),
                    severity_by_label={
                        str(key): str(value)
                        for key, value in (item.get("severity_by_label") or {}).items()
                    },
                    model_version=str(item.get("model_version") or "") or None,
                )
            )
        self.specs = specs

    def find(self, crop_id: int | None, selected_crop: str | None) -> ModelSpec | None:
        if crop_id is not None:
            for spec in self.specs:
                if spec.crop_id == crop_id:
                    return spec

        selected_key = normalize_key(selected_crop)
        if selected_key:
            for spec in self.specs:
                if spec.crop_key == selected_key:
                    return spec
        return None

    def predict(self, spec: ModelSpec, image: Image.Image) -> tuple[str, float, list[dict[str, float | str]]]:
        model = self._load_model(spec.model_path)
        tensor = self._preprocess(image, spec)
        if spec.model_path.suffix.lower() == ".tflite":
            scores = self._predict_tflite(model, tensor)
        else:
            predictions = model.predict(tensor, verbose=0)
            scores = np.asarray(predictions[0], dtype=np.float32)
        index = int(np.argmax(scores))
        confidence = float(scores[index])
        if index >= len(spec.labels):
            raise RuntimeError("Model output has more classes than configured labels.")
        top_scores = self._top_scores(spec, scores)
        return spec.labels[index], max(0.0, min(1.0, confidence)), top_scores

    def _top_scores(self, spec: ModelSpec, scores: np.ndarray, limit: int = 3) -> list[dict[str, float | str]]:
        bounded_count = min(len(scores), len(spec.labels))
        if bounded_count <= 0:
            return []
        ranked = np.argsort(scores[:bounded_count])[::-1][:limit]
        return [
            {
                "label": spec.labels[int(index)],
                "score": round(max(0.0, min(1.0, float(scores[int(index)]))), 4),
            }
            for index in ranked
        ]

    def _load_model(self, path: Path) -> Any:
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")
        if path in self._loaded:
            return self._loaded[path]

        if path.suffix.lower() == ".tflite":
            interpreter_cls = self._tflite_interpreter_class()
            interpreter = interpreter_cls(model_path=str(path))
            interpreter.allocate_tensors()
            self._loaded[path] = interpreter
            return interpreter

        try:
            from tensorflow import keras  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on runtime install
            raise RuntimeError(
                "TensorFlow is not installed. Install the model runtime package before enabling predictions."
            ) from exc

        model = keras.models.load_model(path)
        self._loaded[path] = model
        return model

    def _preprocess(self, image: Image.Image, spec: ModelSpec) -> np.ndarray:
        size = (spec.input_width, spec.input_height)
        rgb = image.convert("RGB").resize(size)
        array = np.asarray(rgb, dtype=np.float32)
        array = array * float(spec.input_scale)
        mean = np.asarray(spec.input_mean, dtype=np.float32).reshape((1, 1, 3))
        std = np.asarray(spec.input_std, dtype=np.float32).reshape((1, 1, 3))
        std = np.where(std == 0, 1.0, std)
        array = (array - mean) / std
        return np.expand_dims(array, axis=0)

    def _predict_tflite(self, interpreter: Any, tensor: np.ndarray) -> np.ndarray:
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        if not input_details or not output_details:
            raise RuntimeError("TFLite model has invalid input/output metadata.")

        input_info = input_details[0]
        input_tensor = tensor
        input_dtype = input_info.get("dtype")
        if input_dtype is not None and input_dtype != np.float32:
            quantization = input_info.get("quantization") or (0.0, 0)
            scale, zero_point = quantization
            if scale:
                input_tensor = (input_tensor / float(scale) + int(zero_point)).round()
            input_tensor = input_tensor.astype(input_dtype)

        interpreter.set_tensor(input_info["index"], input_tensor)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])
        return np.asarray(output[0], dtype=np.float32)

    def _tflite_interpreter_class(self) -> Any:
        try:
            from ai_edge_litert.interpreter import Interpreter  # type: ignore

            return Interpreter
        except Exception:
            pass

        try:
            from tflite_runtime.interpreter import Interpreter  # type: ignore

            return Interpreter
        except Exception:
            pass

        try:
            from tensorflow.lite.python.interpreter import Interpreter  # type: ignore

            return Interpreter
        except Exception as exc:  # pragma: no cover - depends on runtime install
            raise RuntimeError(
                "No TFLite interpreter is installed. Install ai-edge-litert, tflite-runtime, or tensorflow."
            ) from exc


def severity_for(label: str, confidence: float, spec: ModelSpec | None = None) -> str:
    if spec is not None:
        configured = spec.severity_by_label.get(label)
        if configured in {"low", "medium", "high", "critical"}:
            return configured
    key = normalize_key(label)
    if "healthy" in key:
        return "low"
    if confidence >= 0.9:
        return "high"
    if confidence >= 0.7:
        return "medium"
    return "low"


def is_healthy_label(label: str) -> bool:
    return "healthy" in normalize_key(label)


def disease_key_for(label: str) -> str:
    key = normalize_key(label)
    if key == "maize_healthy":
        return "corn_healthy"
    if key.startswith("maize_"):
        return f"corn_{key[len('maize_'):]}"
    if key.startswith("corn_maize_"):
        return f"corn_{key[len('corn_maize_'):]}"
    return key or "pending_analysis"


def display_name_for(label: str) -> str:
    key = disease_key_for(label)
    if key == "pending_analysis":
        return ""
    words: list[str] = []
    for part in key.split("_"):
        if not part:
            continue
        words.append(part.upper() if len(part) <= 2 else part.capitalize())
    return " ".join(words)
