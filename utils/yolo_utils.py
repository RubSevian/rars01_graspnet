## @file yolo_utils.py
# @brief YOLO model loading and raw detection parsing helpers.
"""YOLO model loading and raw detection parsing helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from rars01_graspnet.mask_geometry import restore_mask

try:
    from .common_utils import class_name, clip_bbox, detection_count, tensor_to_numpy
except ImportError:  
    from common_utils import class_name, clip_bbox, detection_count, tensor_to_numpy


## @brief Identify one normalized YOLO result/detection, its pixel bounds, confidence and mask
#   source.
@dataclass
class YoloDetection:
    result_index: int
    detection_index: int
    class_name: str
    conf: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray
    mask_source: str = "unknown"


# Backward-compatible alias for older scripts. New code should use YoloDetection.
DetectionTarget = YoloDetection


## @brief Resolve a YOLO model from an absolute path, project-relative path or project model name.
# @param model_name YOLO weights file path or basename resolved against the project models
#   directory.
# @param project_root Project root used to resolve SDK, model and configuration resources.
# @return Depending on the accepted/rejected branch: `model_path`, `project_root / model_path`,
#   `project_root / 'models' / model_path`.
def resolve_yolo_model_path(model_name: str, project_root: Path) -> Path:
    model_path = Path(str(model_name)).expanduser()
    if model_path.is_absolute():
        return model_path
    if len(model_path.parts) > 1:
        return project_root / model_path
    return project_root / "models" / model_path


## @brief Load configured YOLO weights, apply CLI overrides and prepare optional open-vocabulary
#   classes.
# @param cfg Component configuration mapping used by the current operation.
# @param project_root Project root used to resolve SDK, model and configuration resources.
# @param no_yolo Whether to disable detector construction and return the disabled inference
#   options.
# @param model_override Optional explicit YOLO weights path/name overriding configuration.
# @param device_override Optional explicit detector device overriding configuration.
# @param conf_override Optional explicit confidence threshold overriding configuration.
# @param iou_override Optional explicit IoU threshold overriding configuration.
# @param infer_every_override Optional live detector frame interval overriding configuration.
# @param extra_classes Additional nonempty open-vocabulary class names appended without duplicates.
# @return Depending on the accepted/rejected branch: `tuple(None, yolo_opts)`, `tuple(model,
#   yolo_opts)`.
# @throws ValueError Raised with `'text_encoder_timeout_s must be finite and positive'`.
# @throws ValueError Raised with `'Invalid YOLO text embeddings'`.
def load_yolo(
    cfg: dict[str, Any],
    *,
    project_root: Path,
    no_yolo: bool = False,
    model_override: Optional[str] = None,
    device_override: Optional[str] = None,
    conf_override: Optional[float] = None,
    iou_override: Optional[float] = None,
    infer_every_override: Optional[int] = None,
    extra_classes: Optional[list[str]] = None,
) -> tuple[Optional[Any], dict[str, Any]]:
    gp_cfg = cfg.get("grasp_pipeline", {})
    yolo_opts: dict[str, Any] = {
        "enabled": not no_yolo,
        "infer_every": max(1, int(infer_every_override or gp_cfg.get("infer_every_live", 3))),
    }
    if no_yolo:
        return None, yolo_opts

    from ultralytics import YOLO

    yolo_cfg = cfg.get("yolo", {})
    det_cfg = cfg.get("detection", {})
    model_name = str(model_override or yolo_cfg.get("model_name", "yoloe-26s-seg.pt"))
    model_path = resolve_yolo_model_path(model_name, project_root)
    device = device_override or yolo_cfg.get("device", "cpu")
    conf = float(conf_override if conf_override is not None else det_cfg.get("conf_threshold", 0.25))
    iou = float(iou_override if iou_override is not None else det_cfg.get("iou_threshold", 0.45))
    custom_classes = list(yolo_cfg.get("custom_classes", []))
    for extra_class in extra_classes or []:
        if extra_class and extra_class not in custom_classes:
            custom_classes.append(extra_class)
    use_world = bool(yolo_cfg.get("use_world", True))

    print(f"Loading YOLO target detector: {model_path}")
    model = YOLO(str(model_path))
    if use_world and ("world" in model_name.lower() or "yoloe" in model_name.lower()) and custom_classes:
        if "yoloe" in model_name.lower() and yolo_cfg.get("text_encoder_subprocess", False):
            # Text encoding is startup-only. Exiting its process also releases
            # TorchScript/text-library memory that survives Python gc.collect().
            import json
            import subprocess
            import sys
            import tempfile
            import torch

            timeout = float(yolo_cfg.get("text_encoder_timeout_s", 120.0))
            if not np.isfinite(timeout) or timeout <= 0:
                raise ValueError("text_encoder_timeout_s must be finite and positive")
            with tempfile.TemporaryDirectory(prefix="yolo_text_") as directory:
                output = Path(directory) / "embeddings.npy"
                subprocess.run(
                    [sys.executable, str(Path(__file__).with_name("yolo_text_embeddings.py")),
                     str(model_path.resolve()), str(output)],
                    input=json.dumps(custom_classes), text=True, check=True, timeout=timeout,
                )
                embeddings = np.load(output, allow_pickle=False)
            if (embeddings.ndim != 3 or embeddings.shape[:2] != (1, len(custom_classes))
                    or not np.isfinite(embeddings).all()):
                raise ValueError("Invalid YOLO text embeddings")
            model.set_classes(custom_classes, torch.from_numpy(embeddings))
        else:
            model.set_classes(custom_classes)
        print(f"YOLO open-vocabulary classes: {custom_classes}")

    yolo_opts.update(
        {
            "model_name": model_name,
            "device": device,
            "conf": conf,
            "iou": iou,
            "custom_classes": custom_classes,
        }
    )
    yolo_opts.update({key: yolo_cfg[key] for key in ('imgsz', 'retina_masks') if key in yolo_cfg})
    return model, yolo_opts


## @brief Restore the original segmentation mask or use a bounded box mask with explicit source
#   identity.
# @param result One YOLO model result supplying optional original detection-mask data.
# @param index Zero-based index into the configured sequence/model slots.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @param bbox_xyxy Fallback XYXY bounding box in original-image pixels.
# @param with_source Whether to return the mask-source label together with the original-grid mask.
# @return Depending on the accepted/rejected branch: `(mask, 'segmentation') if with_source else
#   mask`, `(mask, 'bbox') if with_source else mask`.
def detection_mask(result: Any, index: int, image_shape: tuple[int, int], bbox_xyxy: tuple[int, int, int, int], *, with_source: bool = False):
    h, w = image_shape
    masks = getattr(result, "masks", None)
    data = getattr(masks, "data", None)
    if data is not None:
        try:
            if len(data) > index:
                mask = tensor_to_numpy(data[index])
                if mask is not None:
                    mask = restore_mask(mask, (h, w))
                    return (mask, "segmentation") if with_source else mask
        except Exception:
            pass

    x1, y1, x2, y2 = bbox_xyxy
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y1 : y2 + 1, x1 : x2 + 1] = 1
    return (mask, "bbox") if with_source else mask


## @brief Normalize oriented-box corners into a four-point polygon on the original image grid.
# @param result One YOLO result supplying the indexed oriented-box corners.
# @param index Zero-based index into the configured sequence/model slots.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return Result of `points.astype(np.float32)` as Optional[np.ndarray]. Returns None on the
#   no-value branch.
def obb_points(result: Any, index: int, image_shape: tuple[int, int]) -> Optional[np.ndarray]:
    obb = getattr(result, "obb", None)
    if obb is None:
        return None
    points = None
    for attr in ("xyxyxyxy", "xyxyxyxyn"):
        values = getattr(obb, attr, None)
        if values is None:
            continue
        try:
            points = tensor_to_numpy(values[index])
        except Exception:
            points = None
        if points is not None:
            break
    if points is None:
        return None

    points = np.asarray(points, dtype=np.float32)
    if points.ndim == 3 and points.shape[0] == 1:
        points = points[0]
    if points.ndim == 1 and points.size == 8:
        points = points.reshape(4, 2)
    if points.shape != (4, 2):
        return None
    if float(np.max(np.abs(points))) <= 1.5:
        h, w = image_shape
        points = points * np.array([w, h], dtype=np.float32)
    return points.astype(np.float32)


## @brief Extract oriented-box class, confidence and clipped bounds, requiring valid box or polygon
#   geometry.
# @param result One YOLO result supplying oriented-box class, confidence and pixel bounds.
# @param index Zero-based index into the configured sequence/model slots.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return Tuple containing `class_name(names, cls_id)`, `conf`, `bbox`.
# @throws ValueError Raised with `'YOLO result has no OBB detections'`.
# @throws ValueError Raised with `'YOLO OBB result has neither xyxy nor polygon points'`.
def obb_detection_meta(result: Any, index: int, image_shape: tuple[int, int]) -> tuple[str, float, tuple[int, int, int, int]]:
    names = getattr(result, "names", {})
    obb = getattr(result, "obb", None)
    if obb is None:
        raise ValueError("YOLO result has no OBB detections")

    cls_row = tensor_to_numpy(getattr(obb, "cls")[index])
    conf_row = tensor_to_numpy(getattr(obb, "conf")[index])
    cls_id = int(np.asarray(cls_row).reshape(-1)[0])
    conf = float(np.asarray(conf_row).reshape(-1)[0])

    xyxy = getattr(obb, "xyxy", None)
    if xyxy is not None:
        bbox = clip_bbox(np.asarray(tensor_to_numpy(xyxy[index])).reshape(-1), image_shape)
    else:
        points = obb_points(result, index, image_shape)
        if points is None:
            raise ValueError("YOLO OBB result has neither xyxy nor polygon points")
        bbox = clip_bbox(np.concatenate([points.min(axis=0), points.max(axis=0)]), image_shape)
    return class_name(names, cls_id), conf, bbox


## @brief Extract axis-aligned detection class, confidence and clipped image bounds.
# @param result One YOLO result supplying axis-aligned class, confidence and pixel bounds.
# @param index Zero-based index into the configured sequence/model slots.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return Tuple containing `class_name(names, cls_id)`, `conf`, `clip_bbox(xyxy, image_shape)`.
# @throws ValueError Raised with `'YOLO result has no box detections'`.
def box_detection_meta(result: Any, index: int, image_shape: tuple[int, int]) -> tuple[str, float, tuple[int, int, int, int]]:
    names = getattr(result, "names", {})
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        raise ValueError("YOLO result has no box detections")
    box = boxes[index]
    xyxy = tensor_to_numpy(box.xyxy[0]).reshape(-1)
    cls_id = int(tensor_to_numpy(box.cls[0]).reshape(-1)[0])
    conf = float(tensor_to_numpy(box.conf[0]).reshape(-1)[0])
    return class_name(names, cls_id), conf, clip_bbox(xyxy, image_shape)


## @brief Extract detection metadata through the oriented-box or axis-aligned-box adapter.
# @param result One YOLO result routed through its supported box/oriented-box metadata adapter.
# @param index Zero-based index into the configured sequence/model slots.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return Depending on the accepted/rejected branch: `obb_detection_meta(...)`,
#   `box_detection_meta(...)`.
def detection_meta(result: Any, index: int, image_shape: tuple[int, int]) -> tuple[str, float, tuple[int, int, int, int]]:
    if getattr(result, "obb", None) is not None:
        return obb_detection_meta(result, index, image_shape)
    return box_detection_meta(result, index, image_shape)


## @brief Rasterize a rounded detection polygon into a binary image-grid mask.
# @param points Detection polygon vertex rows in original-image pixels to rasterize.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return `mask` with declared type np.ndarray.
def detection_polygon_mask(points: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(image_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask


## @brief Collect valid detection records and preserve whether their masks came from OBB,
#   segmentation or a box.
# @param results Ordered model results normalized into project detection records.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return `detections` with declared type list[YoloDetection].
def collect_detections(results: list[Any], image_shape: tuple[int, int]) -> list[YoloDetection]:
    detections: list[YoloDetection] = []
    for result_index, result in enumerate(results):
        for detection_index in range(detection_count(result)):
            try:
                name, conf, bbox = detection_meta(result, detection_index, image_shape)
                points = obb_points(result, detection_index, image_shape)
                if points is not None:
                    mask, mask_source = detection_polygon_mask(points, image_shape), "obb"
                else:
                    mask, mask_source = detection_mask(result, detection_index, image_shape, bbox, with_source=True)
            except Exception:
                continue
            detections.append(YoloDetection(result_index, detection_index, name, conf, bbox, mask, mask_source))
    return detections


## @brief Run configured YOLO prediction and normalize its outputs into project detection records.
# @param model Loaded YOLO model whose predict method receives the original BGR image.
# @param color_bgr Color image in BGR pixel order.
# @param yolo_opts Detector device, confidence, IoU and live-inference cadence settings.
# @return Tuple containing `results`, `detections`.
def detect_objects(
    model: Any,
    color_bgr: np.ndarray,
    yolo_opts: dict[str, Any],
) -> tuple[list[Any], list[YoloDetection]]:
    extra = {key: yolo_opts[key] for key in ('imgsz', 'retina_masks') if key in yolo_opts}
    results = model.predict(
        color_bgr,
        **extra,
        verbose=False,
        device=yolo_opts.get("device", "cpu"),
        conf=float(yolo_opts.get("conf", 0.25)),
        iou=float(yolo_opts.get("iou", 0.45)),
    )
    detections = collect_detections(results, color_bgr.shape[:2])
    return results, detections


# Compatibility names kept for existing callers; they do not perform target selection.
target_mask = detection_mask
collect_targets = collect_detections
detect_targets = detect_objects
