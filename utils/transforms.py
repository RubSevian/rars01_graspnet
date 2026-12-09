## @file transforms.py
# @brief Coordinate transform utilities.
"""Coordinate transform utilities."""
import numpy as np


_ROT_X_PI = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


## @brief Project a near-rotation matrix onto SO(3).
# @param R Three-by-three matrix projected onto a proper orthogonal rotation.
# @return Result of `R_ortho.astype(np.float64)` as np.ndarray.
# @throws ValueError Raised with `f'rotation matrix must be (3, 3), got {R.shape}'`.
# @throws ValueError Raised with `'rotation matrix contains non-finite values'`.
def _nearest_rotation_matrix(R: np.ndarray) -> np.ndarray:
    """Project a near-rotation matrix onto SO(3)."""
    R = np.asarray(R, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"rotation matrix must be (3, 3), got {R.shape}")

    if not np.all(np.isfinite(R)):
        raise ValueError("rotation matrix contains non-finite values")

    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0.0:
        U[:, -1] *= -1.0
        R_ortho = U @ Vt
    return R_ortho.astype(np.float64)


## @brief Convert a 6D pose to a 4x4 homogeneous transform.
# @param x X coordinate in the function declared geometric frame.
# @param y Y coordinate in the function declared geometric frame.
# @param z Z coordinate in the function declared geometric frame.
# @param rx Cartesian pose roll angle in radians under the helper's Euler convention.
# @param ry Cartesian pose pitch angle in radians under the helper's Euler convention.
# @param rz Cartesian pose yaw angle in radians under the helper's Euler convention.
# @param degrees Whether the supplied pose angles use degrees instead of the default radians.
# @return `T` with declared type np.ndarray.
def pose6d_to_mat4(x, y, z, rx, ry, rz, degrees=False) -> np.ndarray:
    """
    Convert a 6D pose to a 4x4 homogeneous transform.

    Args:
        x, y, z: translation in meters.
        rx, ry, rz: intrinsic ZYX Euler angles in roll, pitch, yaw order.
        degrees: True when angles are in degrees; False for radians.

    Returns:
        T: (4, 4) numpy array
    """
    if degrees:
        rx, ry, rz = np.radians(rx), np.radians(ry), np.radians(rz)

    # Rotation around X.
    Rx = np.array([
        [1,          0,           0],
        [0,  np.cos(rx), -np.sin(rx)],
        [0,  np.sin(rx),  np.cos(rx)],
    ])
    # Rotation around Y.
    Ry = np.array([
        [ np.cos(ry), 0, np.sin(ry)],
        [          0, 1,          0],
        [-np.sin(ry), 0, np.cos(ry)],
    ])
    # Rotation around Z.
    Rz = np.array([
        [np.cos(rz), -np.sin(rz), 0],
        [np.sin(rz),  np.cos(rz), 0],
        [         0,           0, 1],
    ])

    # Intrinsic ZYX rotation: R = Rz @ Ry @ Rx.
    R = Rz @ Ry @ Rx

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = [x, y, z]
    return T


## @brief Convert translation and quaternion to a 4x4 homogeneous transform.
# @param x X coordinate in the function declared geometric frame.
# @param y Y coordinate in the function declared geometric frame.
# @param z Z coordinate in the function declared geometric frame.
# @param qx X component of the XYZW quaternion.
# @param qy Y component of the XYZW quaternion.
# @param qz Z component of the XYZW quaternion.
# @param qw W component of the XYZW quaternion.
# @return `T` with declared type np.ndarray.
def quat_to_mat4(x, y, z, qx, qy, qz, qw) -> np.ndarray:
    """
    Convert translation and quaternion to a 4x4 homogeneous transform.

    Args:
        x, y, z: translation in meters.
        qx, qy, qz, qw: Hamilton quaternion.

    Returns:
        T: (4, 4) numpy array
    """
    norm = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    R = np.array([
        [1 - 2*(qy**2 + qz**2),   2*(qx*qy - qz*qw),   2*(qx*qz + qy*qw)],
        [  2*(qx*qy + qz*qw), 1 - 2*(qx**2 + qz**2),   2*(qy*qz - qx*qw)],
        [  2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw), 1 - 2*(qx**2 + qy**2)],
    ], dtype=np.float64)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3,  3] = [x, y, z]
    return T


## @brief Convert a 4x4 transform to (x, y, z, rx, ry, rz) in radians.
# @param T Homogeneous rigid pose with translation in metres converted into XYZ/RPY representation.
# @return Tuple containing `float(x)`, `float(y)`, `float(z)`, `float(rpy[0])`, `float(rpy[1])`,
#   `float(rpy[2])`.
def mat4_to_pose6d(T: np.ndarray) -> tuple:
    """
    Convert a 4x4 transform to (x, y, z, rx, ry, rz) in radians.
    """
    x, y, z = T[0, 3], T[1, 3], T[2, 3]
    rpy = rotation_matrix_to_euler_zyx(T[:3, :3])
    return float(x), float(y), float(z), float(rpy[0]), float(rpy[1]), float(rpy[2])


## @brief Convert a rotation matrix to intrinsic ZYX Euler angles.
# @param R Proper orientation matrix converted into ZYX Euler angles in radians.
# @return Result of `np.array([rx, ry, rz], dtype=np.float64)` as np.ndarray.
def rotation_matrix_to_euler_zyx(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to intrinsic ZYX Euler angles."""
    R = _nearest_rotation_matrix(R)
    sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    if sy > 1e-6:
        rx = np.arctan2(R[2, 1], R[2, 2])
        ry = np.arctan2(-R[2, 0], sy)
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        rx = np.arctan2(-R[1, 2], R[1, 1])
        ry = np.arctan2(-R[2, 0], sy)
        rz = 0.0
    return np.array([rx, ry, rz], dtype=np.float64)


## @brief Pick a stable equivalent TCP rotation for a parallel gripper.
# @param R TCP orientation matrix whose equivalent parallel-jaw branch is canonicalized.
# @return `alt if abs(alt_roll) < abs(roll) else R` with declared type np.ndarray.
def canonicalize_parallel_gripper_tcp_rotation(R: np.ndarray) -> np.ndarray:
    """Pick a stable equivalent TCP rotation for a parallel gripper.

    For a symmetric parallel gripper, a 180-degree twist around the tool X axis
    is usually grasp-equivalent. Choose the branch between ``R`` and
    ``R @ Rx(pi)`` that has the smaller absolute roll, making the output RPY
    easier to inspect and debug.
    """
    R = _nearest_rotation_matrix(R)
    alt = R @ _ROT_X_PI

    roll = float(rotation_matrix_to_euler_zyx(R)[0])
    alt_roll = float(rotation_matrix_to_euler_zyx(alt)[0])
    return alt if abs(alt_roll) < abs(roll) else R


## @brief Map grasp-frame axes to the parallel-gripper TCP frame.
# @param grip_axis Three-dimensional grip direction used to construct the TCP orientation basis.
# @param open_axis Three-dimensional jaw-opening direction used to construct the TCP orientation
#   basis.
# @param approach_axis Three-dimensional approach direction used to construct the TCP orientation
#   basis.
# @return `R` with declared type np.ndarray.
def grasp_axes_to_tcp_rotation(
    grip_axis: np.ndarray,
    open_axis: np.ndarray,
    approach_axis: np.ndarray,
) -> np.ndarray:
    """Map grasp-frame axes to the parallel-gripper TCP frame.

    Vision grasp convention:
      - X = grip_axis
      - Y = open_axis
      - Z = approach_axis

    parallel-gripper TCP convention:
      - X = tool-forward / approach direction
      - Y = gripper opening direction
      - Z = right-handed completion
    """
    grip = np.asarray(grip_axis, dtype=np.float64)
    open_vec = np.asarray(open_axis, dtype=np.float64)
    approach = np.asarray(approach_axis, dtype=np.float64)

    grip /= max(np.linalg.norm(grip), 1e-8)
    open_vec /= max(np.linalg.norm(open_vec), 1e-8)
    approach /= max(np.linalg.norm(approach), 1e-8)

    # tcp_x = tool-forward = approach direction pointing INTO the object (downward in base).
    # plane.normal points toward the camera (upward), so negate it here.
    tcp_x = -approach
    tcp_y = open_vec - float(np.dot(open_vec, tcp_x)) * tcp_x
    tcp_y /= max(np.linalg.norm(tcp_y), 1e-8)
    tcp_z = np.cross(tcp_x, tcp_y)
    tcp_z /= max(np.linalg.norm(tcp_z), 1e-8)

    # Keep tcp_z aligned with the grip axis after the approach-axis flip.
    if float(np.dot(tcp_z, grip)) < 0.0:
        tcp_y = -tcp_y
        tcp_z = -tcp_z

    R = np.column_stack([tcp_x, tcp_y, tcp_z]).astype(np.float64)
    if np.linalg.det(R) < 0.0:
        R[:, 2] *= -1.0
    return R


## @brief Convert a [grip, open, approach] rotation matrix to parallel-gripper TCP rotation.
# @param grasp_rotation Source grasp orientation matrix converted into the selected TCP axis
#   convention.
# @return Result of `grasp_axes_to_tcp_rotation(R[:, 0], R[:, 1], R[:, 2])` as np.ndarray.
# @throws ValueError Raised with `f'grasp_rotation must be (3, 3), got {R.shape}'`.
def grasp_rotation_to_tcp_rotation(grasp_rotation: np.ndarray) -> np.ndarray:
    """Convert a [grip, open, approach] rotation matrix to parallel-gripper TCP rotation."""
    R = np.asarray(grasp_rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"grasp_rotation must be (3, 3), got {R.shape}")
    return grasp_axes_to_tcp_rotation(R[:, 0], R[:, 1], R[:, 2])


## @brief Transform a camera grasp into base coordinates and canonicalize its parallel-jaw
#   orientation.
# @param position_cam XYZ translation in metres in the capture camera coordinate frame.
# @param tcp_rotation_cam TCP orientation matrix expressed in the capture camera frame.
# @param T_cam2base Homogeneous transform mapping cam coordinates into base coordinates;
#   translation is in metres.
# @return `T_grasp_base` with declared type np.ndarray.
def _make_grasp_base_transform(
    position_cam: np.ndarray,
    tcp_rotation_cam: np.ndarray,
    T_cam2base: np.ndarray,
) -> np.ndarray:
    T_grasp_cam = np.eye(4, dtype=np.float64)
    T_grasp_cam[:3, :3] = np.asarray(tcp_rotation_cam, dtype=np.float64)
    T_grasp_cam[:3, 3] = np.asarray(position_cam, dtype=np.float64)

    T_grasp_base = np.asarray(T_cam2base, dtype=np.float64) @ T_grasp_cam
    T_grasp_base[:3, :3] = canonicalize_parallel_gripper_tcp_rotation(T_grasp_base[:3, :3])
    return T_grasp_base


## @brief Copy a pose and subtract the requested metric offset along its tool X axis.
# @param T Homogeneous pose copied before subtracting the metric tool-X offset.
# @param offset_m Offset m in metres in the operation declared coordinate frame.
# @return `T_offset` with declared type np.ndarray.
def _offset_along_tool_x(T: np.ndarray, offset_m: float) -> np.ndarray:
    T_offset = T.copy()
    T_offset[:3, 3] = T[:3, 3] - T[:3, 0] * float(offset_m)
    return T_offset


## @brief Convert a camera-frame grasp pose to base-frame grasp/pregrasp poses.
# @param position_cam XYZ translation in metres in the capture camera coordinate frame.
# @param tcp_rotation_cam TCP orientation matrix expressed in the capture camera frame.
# @param T_cam2base Homogeneous transform mapping cam coordinates into base coordinates;
#   translation is in metres.
# @param pregrasp_offset_m Pregrasp offset m in metres in the operation declared coordinate frame.
# @param insertion_depth_m Insertion depth m in metres in the operation declared coordinate frame.
# @return Tuple containing `mat4_to_pose6d(T_grasp_base)`, `mat4_to_pose6d(T_pregrasp_base)`.
def transform_grasp_pose_to_base(
    position_cam: np.ndarray,
    tcp_rotation_cam: np.ndarray,
    T_cam2base: np.ndarray,
    pregrasp_offset_m: float,
    insertion_depth_m: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Convert a camera-frame grasp pose to base-frame grasp/pregrasp poses."""
    T_grasp_base = _make_grasp_base_transform(position_cam, tcp_rotation_cam, T_cam2base)
    T_grasp_base = _offset_along_tool_x(T_grasp_base, -insertion_depth_m)
    T_pregrasp_base = _offset_along_tool_x(T_grasp_base, pregrasp_offset_m)
    return mat4_to_pose6d(T_grasp_base), mat4_to_pose6d(T_pregrasp_base)


## @brief Convert a camera-frame grasp pose to base-frame grasp, pregrasp, and retreat poses.
# @param position_cam XYZ translation in metres in the capture camera coordinate frame.
# @param tcp_rotation_cam TCP orientation matrix expressed in the capture camera frame.
# @param T_cam2base Homogeneous transform mapping cam coordinates into base coordinates;
#   translation is in metres.
# @param pregrasp_offset_m Pregrasp offset m in metres in the operation declared coordinate frame.
# @param retreat_offset_m Retreat offset m in metres in the operation declared coordinate frame.
# @param insertion_depth_m Insertion depth m in metres in the operation declared coordinate frame.
# @return Tuple containing `mat4_to_pose6d(T_grasp_base)`, `mat4_to_pose6d(T_pregrasp_base)`,
#   `mat4_to_pose6d(T_retreat_base)`.
def transform_grasp_pose_to_base_with_retreat(
    position_cam: np.ndarray,
    tcp_rotation_cam: np.ndarray,
    T_cam2base: np.ndarray,
    pregrasp_offset_m: float,
    retreat_offset_m: float,
    insertion_depth_m: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Convert a camera-frame grasp pose to base-frame grasp, pregrasp, and retreat poses."""
    T_grasp_base = _make_grasp_base_transform(position_cam, tcp_rotation_cam, T_cam2base)
    T_grasp_base = _offset_along_tool_x(T_grasp_base, -insertion_depth_m)
    T_pregrasp_base = _offset_along_tool_x(T_grasp_base, pregrasp_offset_m)
    T_retreat_base = _offset_along_tool_x(T_grasp_base, retreat_offset_m)
    return mat4_to_pose6d(T_grasp_base), mat4_to_pose6d(T_pregrasp_base), mat4_to_pose6d(T_retreat_base)


## @brief Transform a grasp-center pose when the TCP is offset from jaw center.
# @param position_cam XYZ translation in metres in the capture camera coordinate frame.
# @param grasp_rotation_cam GraspNet grasp orientation matrix expressed in the capture camera
#   frame.
# @param T_cam2base Homogeneous transform mapping cam coordinates into base coordinates;
#   translation is in metres.
# @param T_grasp_tcp Homogeneous transform mapping grasp coordinates into tcp coordinates;
#   translation is in metres.
# @param pregrasp_offset_m Pregrasp offset m in metres in the operation declared coordinate frame.
# @param retreat_offset_m Retreat offset m in metres in the operation declared coordinate frame.
# @param insertion_depth_m Insertion depth m in metres in the operation declared coordinate frame.
# @param allow_parallel_flip Whether the equivalent 180-degree parallel-jaw orientation may be
#   considered.
# @return Tuple containing `mat4_to_pose6d(T_grasp_base @ T_tcp_grasp)`,
#   `mat4_to_pose6d(T_pregrasp_base @ T_tcp_grasp)`, `mat4_to_pose6d(T_retreat_base @ T_tcp_grasp)`.
def transform_grasp_frame_to_tcp_base_with_retreat(
    position_cam: np.ndarray,
    grasp_rotation_cam: np.ndarray,
    T_cam2base: np.ndarray,
    T_grasp_tcp: np.ndarray,
    pregrasp_offset_m: float,
    retreat_offset_m: float,
    insertion_depth_m: float = 0.0,
    allow_parallel_flip: bool = True,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Transform a grasp-center pose when the TCP is offset from jaw center."""
    T_grasp_tcp = np.asarray(T_grasp_tcp, dtype=np.float64).reshape(4, 4)
    R_raw = _nearest_rotation_matrix(grasp_rotation_cam)
    alternatives = []
    branches = (np.eye(3), _ROT_X_PI) if allow_parallel_flip else (np.eye(3),)
    for branch in branches:
        R_grasp = R_raw @ branch
        R_tcp = R_grasp @ T_grasp_tcp[:3, :3].T
        roll = abs(float(rotation_matrix_to_euler_zyx(R_tcp)[0]))
        alternatives.append((roll, R_grasp))
    R_grasp = min(alternatives, key=lambda item: item[0])[1]

    T_grasp_cam = np.eye(4, dtype=np.float64)
    T_grasp_cam[:3, :3] = R_grasp
    T_grasp_cam[:3, 3] = np.asarray(position_cam, dtype=np.float64)
    T_grasp_base = np.asarray(T_cam2base, dtype=np.float64) @ T_grasp_cam
    T_grasp_base = _offset_along_tool_x(T_grasp_base, -insertion_depth_m)
    T_pregrasp_base = _offset_along_tool_x(T_grasp_base, pregrasp_offset_m)
    T_retreat_base = _offset_along_tool_x(T_grasp_base, retreat_offset_m)

    T_tcp_grasp = np.linalg.inv(T_grasp_tcp)
    return (
        mat4_to_pose6d(T_grasp_base @ T_tcp_grasp),
        mat4_to_pose6d(T_pregrasp_base @ T_tcp_grasp),
        mat4_to_pose6d(T_retreat_base @ T_tcp_grasp),
    )


## @brief Map a GraspNet grasp front edge to RARS01 ``End_link`` poses.
# @param position_cam XYZ translation in metres in the capture camera coordinate frame.
# @param grasp_rotation_cam GraspNet grasp orientation matrix expressed in the capture camera
#   frame.
# @param grasp_depth_m Grasp depth m in metres in the operation declared coordinate frame.
# @param T_cam2base Homogeneous transform mapping cam coordinates into base coordinates;
#   translation is in metres.
# @param T_grasp_End_link Homogeneous transform mapping grasp coordinates into End_link
#   coordinates; translation is in metres.
# @param pregrasp_offset_m Pregrasp offset m in metres in the operation declared coordinate frame.
# @param retreat_offset_m Retreat offset m in metres in the operation declared coordinate frame.
# @param allow_parallel_flip Whether the equivalent 180-degree parallel-jaw orientation may be
#   considered.
# @return Tuple containing `mat4_to_pose6d(T_end_base)`, `mat4_to_pose6d(T_pregrasp_base)`,
#   `mat4_to_pose6d(T_retreat_base)`.
# @throws ValueError Raised with `'grasp_depth_m must be a finite non-negative value'`.
# @throws ValueError Raised with `'R_grasp_End_link must preserve the GraspNet approach axis:
#   End_link +X must equal GraspNet +X'`.
def transform_graspnet_grasp_to_end_link_base_with_retreat(
    position_cam: np.ndarray,
    grasp_rotation_cam: np.ndarray,
    grasp_depth_m: float,
    T_cam2base: np.ndarray,
    T_grasp_End_link: np.ndarray,
    pregrasp_offset_m: float,
    retreat_offset_m: float,
    allow_parallel_flip: bool = True,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """Map a GraspNet grasp front edge to RARS01 ``End_link`` poses.

    GraspNet defines its local X axis as the approach direction and ``depth``
    as the displacement from ``translation`` to the front edge of its virtual
    fingers.  The RARS01 ``End_link`` is physically located at that front edge.
    Therefore its target position is ``p_GN + depth * R_GN[:, 0]``.  The jaw
    centre translation in ``T_grasp_End_link`` is deliberately not used here:
    it describes physical jaw volume for collision/height checks, not the TCP.
    """
    depth = float(grasp_depth_m)
    if not np.isfinite(depth) or depth < 0.0:
        raise ValueError("grasp_depth_m must be a finite non-negative value")

    T_grasp_End_link = np.asarray(T_grasp_End_link, dtype=np.float64).reshape(4, 4)
    R_grasp_End_link = _nearest_rotation_matrix(T_grasp_End_link[:3, :3])
    R_raw = _nearest_rotation_matrix(grasp_rotation_cam)
    branches = (np.eye(3), _ROT_X_PI) if allow_parallel_flip else (np.eye(3),)
    alternatives = []
    for branch in branches:
        R_grasp = R_raw @ branch
        R_end = R_grasp @ R_grasp_End_link.T
        approach_axis = R_grasp[:, 0]
        # The target formula is valid only when End_link +X is the GraspNet
        # approach axis.  Reject a mismatched configured axis convention.
        if not np.allclose(R_end[:, 0], approach_axis, atol=1e-6):
            raise ValueError(
                "R_grasp_End_link must preserve the GraspNet approach axis: "
                "End_link +X must equal GraspNet +X"
            )
        roll = abs(float(rotation_matrix_to_euler_zyx(R_end)[0]))
        alternatives.append((roll, R_grasp, R_end, approach_axis))

    _, R_grasp, R_end_cam, approach_axis_cam = min(
        alternatives, key=lambda item: item[0]
    )
    p_end_cam = np.asarray(position_cam, dtype=np.float64).reshape(3) + depth * approach_axis_cam

    T_end_cam = np.eye(4, dtype=np.float64)
    T_end_cam[:3, :3] = R_end_cam
    T_end_cam[:3, 3] = p_end_cam
    T_end_base = np.asarray(T_cam2base, dtype=np.float64).reshape(4, 4) @ T_end_cam
    T_pregrasp_base = _offset_along_tool_x(T_end_base, pregrasp_offset_m)
    T_retreat_base = _offset_along_tool_x(T_end_base, retreat_offset_m)
    return (
        mat4_to_pose6d(T_end_base),
        mat4_to_pose6d(T_pregrasp_base),
        mat4_to_pose6d(T_retreat_base),
    )


## @brief Convert a GraspNet rotation_matrix to parallel-gripper TCP rotation.
# @param grasp_rotation Source grasp orientation matrix converted into the selected TCP axis
#   convention.
# @return Result of `_nearest_rotation_matrix(np.column_stack([R[:, 0], R[:, 1], np.cross(R[:, 0],
#   R[:, 1])]))` as np.ndarray.
# @throws ValueError Raised with `f'grasp_rotation must be (3, 3), got {R.shape}'`.
def graspnet_rotation_to_tcp_rotation(grasp_rotation: np.ndarray) -> np.ndarray:
    """Convert a GraspNet rotation_matrix to parallel-gripper TCP rotation."""
    R = np.asarray(grasp_rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"grasp_rotation must be (3, 3), got {R.shape}")

    return _nearest_rotation_matrix(np.column_stack([R[:, 0], R[:, 1], np.cross(R[:, 0], R[:, 1])]))


## @brief Map GraspNet axes to parallel RARS End_link: X=approach, Y=opening.
# @param grasp_rotation Source grasp orientation matrix converted into the selected TCP axis
#   convention.
# @return Result of `_nearest_rotation_matrix(np.column_stack([R[:, 0], R[:, 1], np.cross(R[:, 0],
#   R[:, 1])]))` as np.ndarray.
# @throws ValueError Raised with `f'grasp_rotation must be (3, 3), got {R.shape}'`.
def graspnet_rotation_to_rars_tcp_rotation(grasp_rotation: np.ndarray) -> np.ndarray:
    """Map GraspNet axes to parallel RARS End_link: X=approach, Y=opening."""
    R = np.asarray(grasp_rotation, dtype=np.float64)
    if R.shape != (3, 3):
        raise ValueError(f"grasp_rotation must be (3, 3), got {R.shape}")
    return _nearest_rotation_matrix(
        np.column_stack([R[:, 0], R[:, 1], np.cross(R[:, 0], R[:, 1])])
    )
