## @file camera_utils.py
# @brief Shared camera/config helpers for scripts.
"""Shared camera/config helpers for scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    from ..drivers.camera import CameraDriver, make_camera
except ImportError:
    from drivers.camera import CameraDriver, make_camera

from rars01_graspnet.config import load_config as _load_project_config


## @brief Load the shared config, including an optional ``extends`` parent.
# @param path Input/output filesystem path used by the operation.
# @return Result of `_load_project_config(path)` as dict[str, Any].
def load_config(path: str | Path) -> dict[str, Any]:
    """Load the shared config, including an optional ``extends`` parent."""
    return _load_project_config(path)


## @brief Load the selected camera's saved hand-eye matrix and calibration mode if present.
# @param project_root Project root used to resolve SDK, model and configuration resources.
# @param cam_type Camera configuration name selecting its saved calibration subdirectory.
# @return Depending on the accepted/rejected branch: `tuple(None, None)`, `tuple(T, mode)`.
def load_hand_eye(project_root: str | Path, cam_type: str) -> tuple[Optional[np.ndarray], Optional[str]]:
    hand_eye_path = Path(project_root) / "config" / "calibration" / str(cam_type).lower() / "hand_eye.npz"
    if not hand_eye_path.exists():
        return None, None

    data = np.load(str(hand_eye_path), allow_pickle=False)
    T = data["T_result"].astype(np.float64)
    mode = str(data["mode"][0])
    return T, mode


## @brief Build the configured metric translation compensation in the base frame.
# @param cfg Component configuration mapping used by the current operation.
# @return `T` with declared type np.ndarray.
def hand_eye_compensation_matrix(cfg: dict[str, Any]) -> np.ndarray:
    calibration = cfg.get("calibration") or {}
    compensation = calibration.get("hand_eye_compensation_m") or {}
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = [
        float(compensation.get("x", 0.0)),
        float(compensation.get("y", 0.0)),
        float(compensation.get("z", 0.0)),
    ]
    return T


## @brief Compose base-frame compensation, measured TCP pose and hand-eye camera transform.
# @param T_tcp2base Homogeneous transform mapping tcp coordinates into base coordinates;
#   translation is in metres.
# @param T_hand_eye Homogeneous transform mapping hand coordinates into eye coordinates;
#   translation is in metres.
# @param cfg Component configuration mapping used by the current operation.
# @return `T_compensation @ np.asarray(T_tcp2base, dtype=np.float64) @ np.asarray(T_hand_eye,
#   dtype=np.float64)` with declared type np.ndarray.
def compose_cam_to_base_transform(T_tcp2base: np.ndarray, T_hand_eye: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    T_compensation = hand_eye_compensation_matrix(cfg)
    return T_compensation @ np.asarray(T_tcp2base, dtype=np.float64) @ np.asarray(T_hand_eye, dtype=np.float64)


## @brief Apply explicit CLI camera overrides and the selected RealSense default frame rate.
# @param cfg Component configuration mapping used by the current operation.
# @param args Parsed CLI camera-type, width, height and frame-rate overrides.
# @param realsense_default_fps Optional default RealSense frame rate applied only when its explicit
#   type is selected without an FPS override.
# @return `cfg` with declared type dict[str, Any].
# @throws ValueError Raised with `'camera.type is missing in config; pass --camera-type or set it
#   in YAML'`.
def configure_camera(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    realsense_default_fps: int | None = 15,
) -> dict[str, Any]:
    cam_cfg = cfg.setdefault("camera", {})
    camera_type = getattr(args, "camera_type", None)
    width = getattr(args, "width", None)
    height = getattr(args, "height", None)
    fps = getattr(args, "fps", None)

    if camera_type is not None:
        cam_cfg["type"] = camera_type
    cam_type = str(cam_cfg.get("type", "")).lower()
    if not cam_type:
        raise ValueError("camera.type is missing in config; pass --camera-type or set it in YAML")

    if width is not None:
        cam_cfg["color_width"] = int(width)
        cam_cfg["depth_width"] = int(width)
    if height is not None:
        cam_cfg["color_height"] = int(height)
        cam_cfg["depth_height"] = int(height)
    if fps is not None:
        cam_cfg["fps"] = int(fps)
    elif camera_type is not None and realsense_default_fps is not None and "realsense" in cam_type:
        cam_cfg["fps"] = int(realsense_default_fps)
    return cfg


## @brief Apply CLI camera overrides and construct the selected camera driver.
# @param cfg Component configuration mapping used by the current operation.
# @param args Parsed CLI camera-type, width, height and frame-rate overrides.
# @param realsense_default_fps Optional default RealSense frame rate forwarded to camera
#   configuration.
# @return Result of `make_camera(configure_camera(cfg, args,
#   realsense_default_fps=realsense_default_fps))` as CameraDriver.
def create_camera_from_args(
    cfg: dict[str, Any],
    args: argparse.Namespace,
    *,
    realsense_default_fps: int | None = 15,
) -> CameraDriver:
    return make_camera(configure_camera(cfg, args, realsense_default_fps=realsense_default_fps))
