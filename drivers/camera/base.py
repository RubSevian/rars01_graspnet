## @file base.py
# @brief Shared RGB-D camera interface.
"""Shared RGB-D camera interface.

CameraDriver:
  open() / close(): start or stop camera streams.
  get_frame(): return one BGR color frame and one depth-mm frame.
  K / D: camera matrix and distortion coefficients.
  warm_up(): drop early frames before inference or calibration.
  setup_aruco() / detect_aruco() / draw_aruco(): optional ArUco helpers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

import numpy as np


## @brief Raised after repeated camera frame acquisition failures.
class CameraFrameError(RuntimeError):
    """Raised after repeated camera frame acquisition failures."""


## @brief Define camera lifecycle, calibration and measured-frame failure handling.
class CameraDriver(ABC):
    """Common color and depth camera interface."""

    _FRAME_FAIL_WARN = 10
    _FRAME_FAIL_LIMIT = 60

    ## @brief Clear the consecutive RGB-D capture failure counter after a successful frame.
    # @details Updates stored `_frame_failures`.
    def _reset_frame_failures(self) -> None:
        self._frame_failures = 0

    ## @brief Count failed captures, warn at the configured threshold and raise after repeated
    #   failures.
    # @param reason Explicit status/rejection reason retained in diagnostics.
    # @details Updates stored `_frame_failures`.
    # @throws CameraFrameError Raised with `f'Camera failed for {count} consecutive frames:
    #   {reason}\n  Check connection, USB permissions, or other camera clients.'`.
    def _record_frame_failure(self, reason: str) -> None:
        count = int(getattr(self, "_frame_failures", 0)) + 1
        self._frame_failures = count
        if count == self._FRAME_FAIL_WARN:
            print(f"[Camera] {count} consecutive frame failures: {reason}")
        if count >= self._FRAME_FAIL_LIMIT:
            raise CameraFrameError(
                f"Camera failed for {count} consecutive frames: {reason}\n"
                "  Check connection, USB permissions, or other camera clients."
            )

    # Lifecycle

    ## @brief Open camera streams.
    @abstractmethod
    def open(self) -> None:
        """Open camera streams."""

    ## @brief Stop streams and release resources.
    @abstractmethod
    def close(self) -> None:
        """Stop streams and release resources."""

    # Frames

    ## @brief Return one color/depth frame pair.
    # @return Implementation result with the declared interface type `Tuple[Optional[np.ndarray],
    #   Optional[np.ndarray]]`.
    @abstractmethod
    def get_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return one color/depth frame pair.

        Returns:
            color_bgr: uint8 BGR image, or None.
            depth_mm: uint16 depth image in millimeters, or None.
        """

    # Intrinsics

    ## @brief Camera matrix, shape (3, 3), float64.
    # @return Implementation result with the declared interface type `np.ndarray`.
    @property
    @abstractmethod
    def K(self) -> np.ndarray:
        """Camera matrix, shape (3, 3), float64."""

    ## @brief Distortion coefficients, shape (1, N), float64.
    # @return Implementation result with the declared interface type `np.ndarray`.
    @property
    @abstractmethod
    def D(self) -> np.ndarray:
        """Distortion coefficients, shape (1, N), float64."""

    # Helpers

    ## @brief Drop early frames while exposure settles.
    # @param n_frames Number of initial measured frames to discard during camera warmup.
    def warm_up(self, n_frames: int = 20) -> None:
        """Drop early frames while exposure settles."""
        for _ in range(n_frames):
            self.get_frame()

    ## @brief Create an ArUco detector using this camera calibration.
    # @param marker_length_m Marker length m in metres in the operation declared coordinate frame.
    # @param dict_id OpenCV predefined ArUco dictionary identifier.
    # @param target_marker_id Requested marker ID, or None to accept the available detected marker.
    # @details Updates stored `_aruco`.
    def setup_aruco(
        self,
        marker_length_m: float,
        dict_id: int = 0,
        target_marker_id: Optional[int] = None,
    ) -> None:
        """Create an ArUco detector using this camera calibration.

        Args:
            marker_length_m: marker side length in meters.
            dict_id: cv2.aruco dictionary id.
            target_marker_id: detect only this id; None selects the nearest one.
        """
        from calibration.aruco_pose import ArUcoDetector
        self._aruco = ArUcoDetector(marker_length_m, dict_id, target_marker_id)

    ## @brief Detect an ArUco marker. Call setup_aruco first.
    # @param bgr Color image in BGR pixel order.
    # @return Result of `self._aruco.detect(bgr, self.K, self.D)`.
    def detect_aruco(self, bgr: np.ndarray):
        """Detect an ArUco marker. Call setup_aruco first."""
        return self._aruco.detect(bgr, self.K, self.D)

    ## @brief Draw detected ArUco markers. Call setup_aruco first.
    # @param bgr Color image in BGR pixel order.
    # @return Result of `self._aruco.draw_detected(bgr, self.K, self.D)` as np.ndarray.
    def draw_aruco(self, bgr: np.ndarray) -> np.ndarray:
        """Draw detected ArUco markers. Call setup_aruco first."""
        return self._aruco.draw_detected(bgr, self.K, self.D)

    # Context manager

    ## @brief Open the selected camera driver for this context and return the driver instance.
    # @return This component instance for context-managed use.
    def __enter__(self) -> "CameraDriver":
        self.open()
        return self

    ## @brief Close the camera driver when its context exits.
    # @param _ Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    def __exit__(self, *_) -> None:
        self.close()
