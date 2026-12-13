## @file gripper_geometry.py
# @brief Geometry of the symmetric crank-linkage gripper installed on RARS01.
"""Geometry of the symmetric crank-linkage gripper installed on RARS01."""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, cos, sin, sqrt

import numpy as np


## @brief Describe a requested/actual jaw opening, motor angle and grasp-to-End-link geometry.
@dataclass(frozen=True)
class GripperOpening:
    requested_width_m: float
    motor_angle_rad: float
    actual_width_m: float
    center_End_link_m: np.ndarray
    T_grasp_End_link: np.ndarray


## @brief Map linkage angle to measured-unit jaw geometry and tool/collision features.
class RarsGripperGeometry:
    """Map inner-jaw width to motor travel using the physical linkage."""

    ## @brief Validate linkage dimensions and prepare closed-angle, maximum-opening and jaw-frame
    #   geometry.
    # @param linkage_radius_m Linkage radius m in metres in the operation declared coordinate
    #   frame.
    # @param connecting_rod_length_m Connecting rod length m in metres in the operation declared
    #   coordinate frame.
    # @param carriage_width_m Carriage width m in metres in the operation declared coordinate
    #   frame.
    # @param maximum_width_m Maximum width m in metres in the operation declared coordinate frame.
    # @param jaw_center_End_link_m Jaw center end link m in metres in the operation declared
    #   coordinate frame.
    # @param jaw_depth_m Jaw depth m in metres in the operation declared coordinate frame.
    # @param jaw_height_m Jaw height m in metres in the operation declared coordinate frame.
    # @param R_grasp_End_link Rigid-transform/rotation array using the frame direction encoded in
    #   this argument name.
    # @param motor_angle_limit_rad Motor angle limit rad in radians.
    # @throws ValueError Raised with `'All gripper dimensions and limits must be positive'`.
    # @throws ValueError Raised with `'R_grasp_End_link must be an orthonormal rotation'`.
    # @throws ValueError Raised with `f'Linkage needs {self.maximum_angle_rad:.4f} rad for maximum
    #   width, above motor limit {self.motor_angle_limit_rad:.4f} rad'`.
    def __init__(self, *, linkage_radius_m: float, connecting_rod_length_m: float,
                 carriage_width_m: float, maximum_width_m: float,
                 jaw_center_End_link_m, jaw_depth_m: float, jaw_height_m: float,
                 R_grasp_End_link, motor_angle_limit_rad: float):
        self.radius_m = float(linkage_radius_m)
        self.rod_length_m = float(connecting_rod_length_m)
        self.carriage_width_m = float(carriage_width_m)
        self._maximum_width_m = float(maximum_width_m)
        self.jaw_center = np.asarray(jaw_center_End_link_m, dtype=np.float64).reshape(3)
        self.jaw_depth_m = float(jaw_depth_m)
        self.jaw_height_m = float(jaw_height_m)
        self.R_grasp_End_link = np.asarray(R_grasp_End_link, dtype=np.float64).reshape(3, 3)
        self.motor_angle_limit_rad = abs(float(motor_angle_limit_rad))
        dimensions = (self.radius_m, self.rod_length_m, self.carriage_width_m,
                      self._maximum_width_m, self.jaw_depth_m, self.jaw_height_m,
                      self.motor_angle_limit_rad)
        if any(value <= 0.0 for value in dimensions):
            raise ValueError("All gripper dimensions and limits must be positive")
        if not np.allclose(self.R_grasp_End_link.T @ self.R_grasp_End_link,
                           np.eye(3), atol=1e-6):
            raise ValueError("R_grasp_End_link must be an orthonormal rotation")

        self._closed_linkage_angle_rad = self.linkage_angle_for_width(0.0)
        # Kept as a public attribute for the older diagnostic scripts.
        self.maximum_angle_rad = self.motor_angle_for_width(self._maximum_width_m)
        if self.maximum_angle_rad > self.motor_angle_limit_rad + 1e-9:
            raise ValueError(
                f"Linkage needs {self.maximum_angle_rad:.4f} rad for maximum width, "
                f"above motor limit {self.motor_angle_limit_rad:.4f} rad"
            )

    ## @brief Construct a linkage-geometry model from its validated configuration fields.
    # @param config Configuration mapping governing this component; values are validated by the
    #   owning loader.
    # @return Result of `cls(**config)` as 'RarsGripperGeometry'.
    @classmethod
    def from_config(cls, config: dict) -> "RarsGripperGeometry":
        return cls(**config)

    ## @brief Read the maximum inner-jaw opening permitted by the configured linkage.
    # @return Configured maximum inner-jaw opening in metres.
    @property
    def maximum_width_m(self) -> float:
        return self._maximum_width_m

    ## @brief Solve the linkage angle in radians for an inner-jaw opening in metres.
    # @param width_m Requested/modelled inner-jaw opening in metres.
    # @return Linkage angle in radians corresponding to the requested inner-jaw opening.
    # @throws ValueError Raised with `'Gripper width cannot be negative'`.
    # @throws ValueError Raised with `f'Width {width:.4f} m is outside the linkage workspace'`.
    def linkage_angle_for_width(self, width_m: float) -> float:
        width = float(width_m)
        if width < 0.0:
            raise ValueError("Gripper width cannot be negative")
        x = 0.5 * (width + self.carriage_width_m)
        denominator = 2.0 * x * self.radius_m
        cosine = (x * x + self.radius_m**2 - self.rod_length_m**2) / denominator
        if cosine < -1.0 - 1e-9 or cosine > 1.0 + 1e-9:
            raise ValueError(f"Width {width:.4f} m is outside the linkage workspace")
        return acos(float(np.clip(cosine, -1.0, 1.0)))

    ## @brief Convert a bounded desired jaw opening in metres to the motor angle from the closed
    #   position.
    # @param width_m Requested/modelled inner-jaw opening in metres.
    # @return Motor travel angle in radians measured from the configured closed linkage state.
    # @throws ValueError Raised with `f'Requested gripper width {width:.4f} m exceeds maximum
    #   {self._maximum_width_m:.4f} m'`.
    def motor_angle_for_width(self, width_m: float) -> float:
        width = float(width_m)
        if width > self._maximum_width_m + 1e-9:
            raise ValueError(
                f"Requested gripper width {width:.4f} m exceeds maximum "
                f"{self._maximum_width_m:.4f} m"
            )
        return self._closed_linkage_angle_rad - self.linkage_angle_for_width(width)

    ## @brief Convert a bounded motor angle in radians to the linkage's inner-jaw opening in metres.
    # @param motor_angle_rad Motor angle rad in radians.
    # @return Actual inner-jaw opening in metres for the bounded motor angle.
    # @throws ValueError Raised with `'Gripper motor angle is outside configured limits'`.
    def opening_width(self, motor_angle_rad: float) -> float:
        motor_angle = float(motor_angle_rad)
        if not 0.0 <= motor_angle <= self.motor_angle_limit_rad + 1e-9:
            raise ValueError("Gripper motor angle is outside configured limits")
        theta = self._closed_linkage_angle_rad - motor_angle
        root = max(0.0, self.rod_length_m**2 - self.radius_m**2 * sin(theta) ** 2)
        x = self.radius_m * cos(theta) + sqrt(root)
        return 2.0 * x - self.carriage_width_m

    ## @brief Solve a nonnegative jaw opening into its motor and conservative collision-geometry
    #   representation.
    # @param width_m Requested/modelled inner-jaw opening in metres.
    # @return GripperOpening with requested/actual width in metres, motor angle in radians and
    #   metric grasp-to-End-link geometry.
    # @throws ValueError Raised with `'Gripper width cannot be negative'`.
    def solve_opening(self, width_m: float) -> GripperOpening:
        width = float(width_m)
        if width < 0:
            raise ValueError("Gripper width cannot be negative")
        angle = self.motor_angle_for_width(width)
        return self.opening_at_angle(angle, requested_width_m=width)

    ## @brief Return jaw-center geometry for an already known motor angle.
    # @param angle_rad Angle rad in radians.
    # @param requested_width_m Requested width m in metres in the operation declared coordinate
    #   frame.
    # @return Result of `GripperOpening(requested_width, angle, actual_width,
    #   self.jaw_center.copy(), transform)` as GripperOpening.
    def opening_at_angle(self, angle_rad: float, *,
                         requested_width_m: float | None = None) -> GripperOpening:
        """Return jaw-center geometry for an already known motor angle."""
        angle = float(angle_rad)
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = self.R_grasp_End_link
        transform[:3, 3] = self.jaw_center
        actual_width = self.opening_width(angle)
        requested_width = actual_width if requested_width_m is None else float(requested_width_m)
        return GripperOpening(
            requested_width, angle, actual_width, self.jaw_center.copy(), transform
        )

    ## @brief Return conservative corners of both carriages in End_link.
    # @param width_m Requested/modelled inner-jaw opening in metres.
    # @param include_max_open Whether collision geometry must also cover the gripper's maximum
    #   configured opening.
    # @return Result of `np.asarray(points, dtype=np.float64)` as np.ndarray.
    def jaw_collision_points(self, width_m: float,
                             include_max_open: bool = True) -> np.ndarray:
        """Return conservative corners of both carriages in End_link."""
        widths = [float(np.clip(width_m, 0.0, self._maximum_width_m))]
        if include_max_open and widths[0] != self._maximum_width_m:
            widths.append(self._maximum_width_m)
        points = []
        for width in widths:
            for side in (-1.0, 1.0):
                y_inner = side * width / 2.0
                y_outer = side * (width / 2.0 + self.carriage_width_m)
                for x in (-self.jaw_depth_m / 2.0, self.jaw_depth_m / 2.0):
                    for y in (y_inner, y_outer):
                        for z in (-self.jaw_height_m / 2.0, self.jaw_height_m / 2.0):
                            points.append(self.jaw_center + np.array([x, y, z]))
        return np.asarray(points, dtype=np.float64)
