## @file __init__.py
# @brief Expose the camera package interface.
from __future__ import annotations

from pathlib import Path

from .base import CameraDriver, CameraFrameError
from .orbbec_gemini2 import OrbbecGemini2
from .realsense import RealsenseCamera

__all__ = ["CameraDriver", "CameraFrameError", "OrbbecGemini2", "RealsenseCamera", "make_camera"]


## @brief Create a camera driver from config/default.yaml.
# @param cfg Component configuration mapping used by the current operation.
# @return Depending on the accepted/rejected branch: `OrbbecGemini2(...)`, `RealsenseCamera(...)`.
# @throws ValueError Raised with `f'Unsupported camera type: {cam_type!r}\nSet camera.type in
#   config/default.yaml to:\n  orbbec_gemini2 | realsense_d435i | realsense_d405'`.
def make_camera(cfg: dict) -> CameraDriver:
    """Create a camera driver from config/default.yaml."""
    cam_cfg  = cfg.get("camera", {})
    cam_type = cam_cfg.get("type", "").lower()
    w   = cam_cfg.get("color_width",  1280)
    h   = cam_cfg.get("color_height", 720)
    fps = cam_cfg.get("fps", 30)
    alignment = cam_cfg.get("alignment", "auto")

    _root     = Path(__file__).resolve().parent.parent.parent
    calib_dir = str(_root / "config" / "calibration" / cam_type)

    if "orbbec" in cam_type:
        return OrbbecGemini2(w, h, fps, calib_dir=calib_dir, alignment=alignment,
            sdk_queue_size=cam_cfg.get("sdk_queue_size"),sdk_config_path=cam_cfg.get("sdk_config_path"))
    elif "realsense" in cam_type:
        return RealsenseCamera(w, h, fps, calib_dir=calib_dir)
    else:
        raise ValueError(
            f"Unsupported camera type: {cam_type!r}\n"
            f"Set camera.type in config/default.yaml to:\n"
            f"  orbbec_gemini2 | realsense_d435i | realsense_d405"
        )
