## @file contracts.py
# @brief Transport-neutral data contracts designed to map cleanly to ROS 2 messages.
"""Transport-neutral data contracts designed to map cleanly to ROS 2 messages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


## @brief Identify a sample by its original timestamp, coordinate frame and sequence number.
@dataclass(frozen=True)
class Header:
    stamp_ns: int
    frame_id: str
    sequence: int = 0


## @brief Carry camera intrinsic/distortion arrays and their calibrated pixel-grid dimensions.
@dataclass(frozen=True)
class CameraIntrinsics:
    K: np.ndarray
    D: np.ndarray
    width: int
    height: int


## @brief Carry one original RGB-D capture with BGR color, millimetre depth and matching intrinsics.
@dataclass(frozen=True)
class RgbdFrame:
    header: Header
    color_bgr: np.ndarray
    depth_mm: np.ndarray
    intrinsics: CameraIntrinsics


## @brief Carry named motor positions, velocities, efforts, validity, errors and available
#   temperatures.
@dataclass(frozen=True)
class RobotState:
    header: Header
    names: tuple[str, ...]
    position: np.ndarray
    velocity: np.ndarray
    effort: np.ndarray
    valid: np.ndarray
    error: np.ndarray
    mos_temperature: np.ndarray
    rotor_temperature: np.ndarray


## @brief Carry a stamped image detection with optional original-grid mask and metric camera center.
@dataclass(frozen=True)
class Detection2D:
    header: Header
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    mask: Optional[np.ndarray] = None
    center_xyz_m: Optional[np.ndarray] = None


## @brief Store a metric translation and rotation matrix in the owning sample's declared frame.
@dataclass(frozen=True)
class Pose:
    position_m: np.ndarray
    rotation: np.ndarray


## @brief Carry one stamped grasp pose, network score and metric inner-jaw opening.
@dataclass(frozen=True)
class GraspCandidate:
    header: Header
    pose: Pose
    score: float
    width_m: float

