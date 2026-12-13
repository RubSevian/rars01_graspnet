## @file interfaces.py
# @brief Protocols implemented now by SDK drivers and later by ROS 2 adapters.
"""Protocols implemented now by SDK drivers and later by ROS 2 adapters."""
from __future__ import annotations

from typing import Protocol

from .contracts import Detection2D, RgbdFrame, RobotState


## @brief Declare explicit camera opening, original-frame acquisition and resource cleanup.
class CameraSource(Protocol):
    ## @brief Open the explicitly configured component resources.
    def open(self) -> None: ...
    ## @brief Declare acquisition of an original RGB-D frame or an explicit unavailable result.
    # @return Implementation result with the declared interface type `RgbdFrame | None`.
    def read(self) -> RgbdFrame | None: ...
    ## @brief Release the resources owned by this component.
    def close(self) -> None: ...


## @brief Declare explicit robot connection, measured-state retrieval and cleanup.
class RobotStateSource(Protocol):
    ## @brief Open the explicitly configured driver/transport connection.
    def connect(self) -> None: ...
    ## @brief Declare retrieval of the adapter's robot-state contract.
    # @return Implementation result with the declared interface type `RobotState`.
    def read_state(self) -> RobotState: ...
    ## @brief Release the resources owned by this component.
    def close(self) -> None: ...


## @brief Declare object detection from a calibrated original RGB-D sample.
class ObjectDetector(Protocol):
    ## @brief Declare detection of image-grid objects from one original RGB-D capture.
    # @param frame Unused compatibility argument accepted to match the existing callback, adapter
    #   or regression-fixture signature.
    # @return Implementation result with the declared interface type `list[Detection2D]`.
    def detect(self, frame: RgbdFrame) -> list[Detection2D]: ...

