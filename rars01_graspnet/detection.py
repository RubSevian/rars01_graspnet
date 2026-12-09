## @file detection.py
# @brief Run configured YOLO detection and reconstruct depth-backed target positions.
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .mask_geometry import restore_mask
from .contracts import Detection2D, RgbdFrame


## @brief Honor an explicit Torch device, otherwise select available CUDA or fall back to CPU.
# @param requested Explicit Torch device string or auto to select available CUDA before CPU
#   fallback.
# @return Depending on the accepted/rejected branch: `requested`, `'cuda:0' if
#   torch.cuda.is_available() else 'cpu'`, `'cpu'`.
def select_torch_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


## @brief Own configured target detection without granting robot motion authority.
class YoloDetector:
    """Ultralytics adapter with transport-neutral Detection2D output."""

    ## @brief Load configured YOLO weights and prepare device, thresholds and optional vocabulary.
    # @param model_path YOLO weights file path resolved before loading the detector.
    # @param device Explicit Torch device or auto to select available CUDA before CPU fallback.
    # @param confidence Minimum model detection confidence threshold.
    # @param iou Intersection-over-union threshold passed to model detection/NMS.
    # @param image_size Requested square model inference size in pixels.
    # @param classes Configured target class names supplied to the inference worker.
    # @param use_open_vocabulary Whether configured target class names are installed into a
    #   compatible model.
    # @throws RuntimeError Raised with `'Ultralytics is missing: uv sync --extra vision'`.
    # @throws FileNotFoundError Raised with `f'YOLO model not found: {self.model_path}'`.
    # @throws RuntimeError Raised with `f'Model {self.model_path.name} does not support
    #   open-vocabulary classes'`.
    def __init__(self, model_path: str | Path, *, device: str = "auto", confidence: float = 0.5,
                 iou: float = 0.45, image_size: int = 640,
                 classes: list[str] | None = None, use_open_vocabulary: bool = False):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is missing: uv sync --extra vision") from exc
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")
        self.device = select_torch_device(device)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.model = YOLO(str(self.model_path))
        if use_open_vocabulary and classes:
            if not hasattr(self.model, "set_classes"):
                raise RuntimeError(f"Model {self.model_path.name} does not support open-vocabulary classes")
            self.model.set_classes(classes)
        print(f"YOLO: {self.model_path.name}, device={self.device}, imgsz={self.image_size}")

    ## @brief Detect configured target classes and reconstruct depth-backed observations from one
    #   frame.
    # @param frame Original RGB-D capture with its image arrays, calibration and acquisition
    #   header.
    # @return `detections` with declared type list[Detection2D].
    def detect(self, frame: RgbdFrame) -> list[Detection2D]:
        results = self.model.predict(
            frame.color_bgr, verbose=False, device=self.device,
            conf=self.confidence, iou=self.iou, imgsz=self.image_size,
        )
        detections: list[Detection2D] = []
        height, width = frame.color_bgr.shape[:2]
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for index, box in enumerate(boxes):
                xyxy = np.asarray(box.xyxy[0].detach().cpu(), dtype=np.float64)
                x1, y1, x2, y2 = _clip_bbox(xyxy, width, height)
                class_id = int(np.asarray(box.cls[0].detach().cpu()).item())
                confidence = float(np.asarray(box.conf[0].detach().cpu()).item())
                names: Any = getattr(result, "names", getattr(self.model, "names", {}))
                name = str(names.get(class_id, class_id) if isinstance(names, dict) else names[class_id])
                mask = _result_mask(result, index, (height, width), (x1, y1, x2, y2))
                center = _object_center_3d(frame, mask)
                detections.append(Detection2D(
                    header=frame.header, class_name=name, confidence=confidence,
                    bbox_xyxy=(x1, y1, x2, y2), mask=mask, center_xyz_m=center,
                ))
        return detections


## @brief Construct the YOLO detector from configured model, device and inference thresholds.
# @param config Project YOLO configuration with weights, device, thresholds and optional class
#   vocabulary.
# @param resolve_path Callable resolving configured resource paths against the owning project root.
# @return Result of `YoloDetector(resolve_path(config, yc['model']), device=str(yc.get('device',
#   'auto')), confidence=float(yc.get('confidence', 0.5)), iou=float(yc.get('iou', 0.45)),
#   image_size=int(yc.get('image_size', 640)), classes=list(yc.get('classes', [])),
#   use_open_vocabulary=bool(yc.get('use_open_vocabulary', False)))` as YoloDetector.
def detector_from_config(config: dict, resolve_path) -> YoloDetector:
    yc = config["yolo"]
    return YoloDetector(
        resolve_path(config, yc["model"]), device=str(yc.get("device", "auto")),
        confidence=float(yc.get("confidence", 0.5)), iou=float(yc.get("iou", 0.45)),
        image_size=int(yc.get("image_size", 640)), classes=list(yc.get("classes", [])),
        use_open_vocabulary=bool(yc.get("use_open_vocabulary", False)),
    )


## @brief Round and clamp an XYXY bounding box to valid image coordinates.
# @param values Four XYXY bounding coordinates to round and clamp onto the image grid.
# @param width Image width in pixels.
# @param height Image height in pixels.
# @return Tuple containing `int(np.clip(round(x1), 0, width - 1))`, `int(np.clip(round(y1), 0,
#   height - 1))`, `int(np.clip(round(x2), 0, width - 1))`, `int(np.clip(round(y2), 0, height - 1))`.
def _clip_bbox(values: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = values.reshape(-1)[:4]
    return (
        int(np.clip(round(x1), 0, width - 1)), int(np.clip(round(y1), 0, height - 1)),
        int(np.clip(round(x2), 0, width - 1)), int(np.clip(round(y2), 0, height - 1)),
    )


## @brief Restore a predicted mask to the image grid or fill its fallback bounding rectangle.
# @param result One model result containing optional original detection-mask data.
# @param index Zero-based index into the configured sequence/model slots.
# @param shape Convex hull/equation representation used by the point-in-solid test.
# @param bbox Clipped target bounding rectangle in the original image pixel grid.
# @return Depending on the accepted/rejected branch: `restore_mask(mask, shape).astype(...)`,
#   `mask`.
def _result_mask(result, index: int, shape: tuple[int, int], bbox) -> np.ndarray:
    masks = getattr(getattr(result, "masks", None), "data", None)
    if masks is not None and len(masks) > index:
        mask = np.asarray(masks[index].detach().cpu(), dtype=np.float32)
        return restore_mask(mask, shape).astype(bool)
    mask = np.zeros(shape, dtype=bool)
    x1, y1, x2, y2 = bbox
    mask[y1:y2 + 1, x1:x2 + 1] = True
    return mask


## @brief Estimate a robust masked depth center in camera coordinates, converting millimetres to
#   metres.
# @param frame Original RGB-D capture with its image arrays, calibration and acquisition header.
# @param mask Target/selection mask aligned with the corresponding image or point grid.
# @return Three-component metric target center in camera coordinates, or None if fewer than ten
#   valid masked depth pixels exist.
def _object_center_3d(frame: RgbdFrame, mask: np.ndarray) -> np.ndarray | None:
    valid = mask & (frame.depth_mm > 0)
    ys, xs = np.nonzero(valid)
    if xs.size < 10:
        return None
    depths = frame.depth_mm[ys, xs]
    # Median depth rejects holes and background outliers inside a bbox.
    z_mm = float(np.median(depths))
    near = np.abs(depths.astype(np.float64) - z_mm) < max(15.0, z_mm * 0.03)
    if np.count_nonzero(near) >= 5:
        u, v, z_mm = float(np.median(xs[near])), float(np.median(ys[near])), float(np.median(depths[near]))
    else:
        u, v = float(np.median(xs)), float(np.median(ys))
    z = z_mm / 1000.0
    K = frame.intrinsics.K
    return np.array([(u - K[0, 2]) * z / K[0, 0],
                     (v - K[1, 2]) * z / K[1, 1], z], dtype=np.float64)


## @brief Draw detection boxes, confidence and optional metric target centers on an image copy.
# @param image Image array in the camera pixel grid.
# @param detections Stamped project detection records whose boxes, class labels and metric centers
#   are drawn.
# @return `output` with declared type np.ndarray.
def draw_detections(image: np.ndarray, detections: list[Detection2D]) -> np.ndarray:
    output = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox_xyxy
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 80), 2)
        label = f"{detection.class_name} {detection.confidence:.2f}"
        if detection.center_xyz_m is not None:
            x, y, z = detection.center_xyz_m
            label += f" | {x:+.3f} {y:+.3f} {z:.3f}m"
        cv2.putText(output, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(output, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 120), 1, cv2.LINE_AA)
    return output

