## @file common_utils.py
# @brief Small shared helpers used by perception utilities.
"""Small shared helpers used by perception utilities."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


## @brief Detach tensor-like values, move them to CPU and expose them as NumPy arrays.
# @param value Optional NumPy or tensor-like object detached and moved to CPU before conversion.
# @return Depending on the accepted/rejected branch: `value`, `np.asarray(...)`. Returns None on
#   the no-value branch.
def tensor_to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


## @brief Resolve a detection class ID through mapping/sequence names, falling back to its numeric
#   text.
# @param names Model class-ID name mapping or indexable class-name sequence.
# @param cls_id Zero-based model class identifier to resolve into display text.
# @return Depending on the accepted/rejected branch: `str(...)`.
def class_name(names: Any, cls_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(cls_id, cls_id))
    try:
        return str(names[cls_id])
    except Exception:
        return str(cls_id)


## @brief Order, round and clamp bounding-box endpoints onto the image grid.
# @param values Four XYXY image coordinates whose order is normalized before clipping.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return Tuple containing `x1`, `y1`, `x2`, `y2`.
def clip_bbox(values: np.ndarray, image_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = image_shape
    x1, y1, x2, y2 = [int(round(float(v))) for v in values[:4]]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = int(np.clip(x1, 0, max(0, w - 1)))
    y1 = int(np.clip(y1, 0, max(0, h - 1)))
    x2 = int(np.clip(x2, 0, max(0, w - 1)))
    y2 = int(np.clip(y2, 0, max(0, h - 1)))
    return x1, y1, x2, y2


## @brief Count nonempty oriented-box or axis-aligned-box detections in a model result.
# @param result One model result containing optional oriented or axis-aligned detections.
# @return Depending on the accepted/rejected branch: `count`, `0`.
def detection_count(result: Any) -> int:
    for attr in ("obb", "boxes"):
        container = getattr(result, attr, None)
        if container is None:
            continue
        try:
            count = len(container)
        except Exception:
            continue
        if count > 0:
            return count
    return 0
