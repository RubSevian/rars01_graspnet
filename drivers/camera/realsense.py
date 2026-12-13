## @file realsense.py
# @brief Intel RealSense camera driver.
"""Intel RealSense camera driver.

RealsenseCamera:
  open() / close(): manage the pyrealsense2 pipeline.
  get_frame(): return color-aligned BGR and depth-mm frames.
  K / D: camera matrix and distortion coefficients.
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Optional, Tuple

from .base import CameraDriver, CameraFrameError


## @brief Own an explicit RealSense RGB-D acquisition pipeline and calibration.
class RealsenseCamera(CameraDriver):
    """Intel RealSense RGB-D camera driver."""

    ## @brief Retain requested stream dimensions/rate, calibration directory and unopened pipeline
    #   state.
    # @param width Image width in pixels.
    # @param height Image height in pixels.
    # @param fps Requested camera acquisition frequency in frames per second.
    # @param calib_dir Optional directory containing the camera's saved intrinsic/distortion
    #   calibration.
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        calib_dir: Optional[str] = None,
    ) -> None:
        self._w = width
        self._h = height
        self._fps = fps
        self._calib_dir = Path(calib_dir) if calib_dir else None

        self._pipeline = None
        self._align = None
        self._depth_scale_mm: float = 1.0   # raw uint16 to mm
        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._aruco = None
        self._reset_frame_failures()

    # Lifecycle

    ## @brief Open matching RealSense color/depth streams and retain device intrinsics.
    # @details Updates stored `_pipeline`, `_align`, `_K`, `_depth_scale_mm`, `_D`.
    # @details Invokes `pipeline.start` on the owned/configured resources.
    # @throws RuntimeError Raised with `f'pyrealsense2 is not installed: {e}'`.
    # @throws RuntimeError Raised with `'RealSense camera not found or no RGB-D profile is
    #   available:\n  ' + '\n  '.join(errors) + '\n  Check USB connection or other camera clients.'`.
    # @throws RuntimeError Raised with `f'Invalid RealSense intrinsics: {intr!r}'`.
    def open(self) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise RuntimeError(f"pyrealsense2 is not installed: {e}") from e

        errors = []
        for width, height, fps in self._profile_candidates():
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
            try:
                profile = pipeline.start(config)
                self._pipeline = pipeline
                self._align = rs.align(rs.stream.color)
                self._w, self._h, self._fps = width, height, fps
                self._reset_frame_failures()
                break
            except RuntimeError as e:
                errors.append(f"{width}x{height}@{fps}: {e}")
                try:
                    pipeline.stop()
                except Exception:
                    pass
        else:
            raise RuntimeError(
                "RealSense camera not found or no RGB-D profile is available:\n  "
                + "\n  ".join(errors)
                + "\n  Check USB connection or other camera clients."
            )

        # Intrinsics
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        cx = getattr(intr, "ppx", getattr(intr, "cx", None))
        cy = getattr(intr, "ppy", getattr(intr, "cy", None))
        if cx is None or cy is None:
            raise RuntimeError(f"Invalid RealSense intrinsics: {intr!r}")
        self._K = np.array([
            [intr.fx, 0,        cx],
            [0,        intr.fy, cy],
            [0,        0,       1      ],
        ], dtype=np.float64)

        # raw uint16 * depth_scale (m/unit) * 1000 -> mm
        ds = profile.get_device().first_depth_sensor().get_depth_scale()
        self._depth_scale_mm = ds * 1000.0

        self._D = self._load_distortion()
        print(f"[RealsenseCamera] Ready ({intr.width}x{intr.height}, "
              f"depth_scale={ds:.6f} m/unit)")

    ## @brief Stop the owned RealSense pipeline and release its stream resources.
    # @details Updates stored `_pipeline`.
    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None

    # Frames

    ## @brief Acquire an aligned color/depth pair with the current device calibration.
    # @return Depending on the accepted/rejected branch: `tuple(None, None)`, `tuple(color_bgr,
    #   depth_mm)`.
    def get_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self._pipeline is None:
            return None, None
        try:
            frames = self._pipeline.wait_for_frames(500)
            aligned = self._align.process(frames)
            cf = aligned.get_color_frame()
            df = aligned.get_depth_frame()
            if not cf or not df:
                self._record_frame_failure("missing color or depth frame")
                return None, None

            color_bgr = np.asanyarray(cf.get_data())
            depth_raw = np.asanyarray(df.get_data())   # uint16, depth units
            depth_mm  = (depth_raw * self._depth_scale_mm).astype(np.uint16)
            self._reset_frame_failures()
            return color_bgr, depth_mm
        except CameraFrameError:
            raise
        except RuntimeError as exc:
            self._record_frame_failure(str(exc))
            return None, None

    # Intrinsics

    ## @brief Read the camera intrinsic matrix in pixel units.
    # @return The stored `_K` value.
    # @throws RuntimeError Raised with `'Camera is not open'`.
    @property
    def K(self) -> np.ndarray:
        if self._K is None:
            raise RuntimeError("Camera is not open")
        return self._K

    ## @brief Read the camera lens-distortion coefficient array.
    # @return The stored `_D` value.
    # @throws RuntimeError Raised with `'Camera is not open'`.
    @property
    def D(self) -> np.ndarray:
        if self._D is None:
            raise RuntimeError("Camera is not open")
        return self._D

    # Internals

    ## @brief Load calibrated distortion coefficients, falling back to zero for missing or
    #   implausible calibration.
    # @return Depending on the accepted/rejected branch: `np.zeros(...)`, `D.reshape(...)`.
    def _load_distortion(self) -> np.ndarray:
        if self._calib_dir is not None:
            npz_path = self._calib_dir / "intrinsics.npz"
            if npz_path.exists():
                try:
                    data = np.load(str(npz_path))
                    D = data["dist_coeffs"].flatten()
                    if abs(D[0]) > 5.0:
                        print(f"[RealsenseCamera] Invalid k1={D[0]:.2f}; using zero distortion")
                        return np.zeros((1, 5), dtype=np.float64)
                    return D.reshape(1, -1)
                except Exception:
                    pass
        return np.zeros((1, 5), dtype=np.float64)

    ## @brief Enumerate stream profiles that satisfy the requested image dimensions/rate.
    # @return `unique` with declared type list[tuple[int, int, int]].
    def _profile_candidates(self) -> list[tuple[int, int, int]]:
        requested = (int(self._w), int(self._h), int(self._fps))
        candidates = [
            requested,
            (1280, 720, 15),
            (848, 480, 30),
            (640, 480, 30),
            (640, 480, 15),
        ]
        unique = []
        seen = set()
        for item in candidates:
            if item not in seen:
                unique.append(item)
                seen.add(item)
        return unique
