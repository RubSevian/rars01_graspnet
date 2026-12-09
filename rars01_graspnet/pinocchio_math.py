## @file pinocchio_math.py
# @brief Evaluate model FK and iterative SE(3) IK with explicit joint bounds.
"""Локальная FK, DLS IK и SE(3) minimum-jerk математика RARS01.

Единицы: метры, радианы, секунды. Модель задаёт вызывающий код; здесь нет
загрузки чужого hardware YAML, обращения к моторам или выбора оборудования.
Эти функции проверяют кинематику, но не геометрические коллизии.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin


## @brief Configure iterative IK convergence, step size, damping and maximum iteration count.
@dataclass
class IKParams:
    max_iter: int = 200
    tolerance: float = 1e-4
    step_size: float = 0.5
    damping: float = 1e-6


## @brief Report iterative IK joints, convergence, residual norm, iteration count and termination
#   reason.
@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    error: float
    iterations: int
    termination: str = "iteration_limit"


## @brief Find the adapter's TCP alias; never read configuration outside RARS01.
# @param model Pinocchio robot model whose configured end-effector frame is selected.
# @return Index of the end_link frame, or the End_link alias; missing both configured aliases
#   raises ValueError.
# @throws ValueError Raised with `'RARS01 model has no End_link TCP frame'`.
def get_end_effector_frame_id(model: pin.Model) -> int:
    """Find the adapter's TCP alias; never read configuration outside RARS01."""
    frame = model.getFrameId("end_link")
    if frame >= model.nframes:
        frame = model.getFrameId("End_link")
    if frame >= model.nframes:
        raise ValueError("RARS01 model has no End_link TCP frame")
    return frame


## @brief Copy the controlled joint prefix into a zero-filled full-model configuration.
# @param model Pinocchio model defining the full configuration size used for zero padding.
# @param q Joint configuration used by the kinematic/command calculation, in the configured joint
#   order.
# @param controlled_joints Optional number of leading model configuration coordinates controlled by
#   the arm.
# @return Zero-filled configuration array of length model.nq with the available controlled joint
#   prefix copied in its original order.
def pad_q_for_model(model, q, controlled_joints=None):
    values = np.asarray(q, dtype=np.float64).reshape(-1)
    count = min(values.size, model.nq,
                model.nq if controlled_joints is None else controlled_joints)
    padded = np.zeros(model.nq)
    padded[:count] = values[:count]
    return padded


## @brief Return TCP position, rotation and homogeneous transform in model root.
# @param model Pinocchio model whose root-frame end-effector pose is evaluated.
# @param q Joint configuration used by the kinematic/command calculation, in the configured joint
#   order.
# @param frame_name Configured model end-frame name whose FK pose is evaluated.
# @return Tuple of metric translation (3,), orientation (3, 3) and homogeneous pose (4, 4), each
#   copied from model-root FK.
# @throws ValueError Raised with `f'Expected q shape ({model.nq},), got {np.shape(q)}'`.
# @throws ValueError Raised with `f'Unknown frame: {frame_name}'`.
def compute_fk(model, q, frame_name=None):
    """Return TCP position, rotation and homogeneous transform in model root."""
    if np.shape(q) != (model.nq,):
        raise ValueError(f"Expected q shape ({model.nq},), got {np.shape(q)}")
    frame = (get_end_effector_frame_id(model) if frame_name is None
             else model.getFrameId(frame_name))
    if frame >= model.nframes:
        raise ValueError(f"Unknown frame: {frame_name}")
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacement(model, data, frame)
    pose = data.oMf[frame]
    return pose.translation.copy(), pose.rotation.copy(), pose.homogeneous.copy()


## @brief Construct a Pinocchio SE3 target from translation and a matrix or RPY rotation.
# @param pos Three-component Cartesian translation in metres in the model-root frame.
# @param rot Optional 3-by-3 orientation matrix; absent values use the supplied RPY radians.
# @param roll Roll angle in radians for the requested Cartesian orientation.
# @param pitch Pitch angle in radians for the requested Cartesian orientation.
# @param yaw Heading angle in radians in the associated map/vehicle frame.
# @return Pinocchio SE3 pose with the supplied metric translation and explicit matrix or RPY-radian
#   orientation.
def pos_rot_to_se3(pos, rot=None, roll=0.0, pitch=0.0, yaw=0.0):
    if rot is None:
        rot = pin.rpy.rpyToMatrix(roll, pitch, yaw)
    return pin.SE3(rot, np.asarray(pos, dtype=np.float64))


## @brief Clamp the model configuration to finite position limits, treating unbounded entries as
#   zero bounds.
# @param model Pinocchio model supplying lower and upper joint-position limits.
# @param q Joint configuration used by the kinematic/command calculation, in the configured joint
#   order.
# @return Joint configuration clamped elementwise to the model's finite position bounds; nonfinite
#   bounds are replaced by zero.
def _clamp(model, q):
    lo = np.where(np.isfinite(model.lowerPositionLimit), model.lowerPositionLimit, 0.0)
    hi = np.where(np.isfinite(model.upperPositionLimit), model.upperPositionLimit, 0.0)
    return np.minimum(np.maximum(q, lo), hi)


## @brief Evaluate the current end-frame SE(3) error vector and its Euclidean norm.
# @param model Pinocchio model used to evaluate the selected end-frame SE(3) residual.
# @param data Matching mutable Pinocchio computation data updated by forward kinematics.
# @param frame Pinocchio frame index of the end effector whose pose residual is measured.
# @param q Joint configuration used by the kinematic/command calculation, in the configured joint
#   order.
# @param target Target value/pose in the frame and model order declared by this operation.
# @return Tuple of the SE(3) logarithm-vector norm and its six-component local-frame error vector.
def _error(model, data, frame, q, target):
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacement(model, data, frame)
    error = pin.log6(data.oMf[frame].inverse() * target).vector
    return float(np.linalg.norm(error)), error


## @brief Damped local-frame IK with four-step backtracking.
# @param model Pinocchio model supplying kinematics, Jacobians and mechanical position bounds.
# @param data Matching mutable Pinocchio computation data used by the iterative solve.
# @param end_frame_id Pinocchio frame index of the controlled end effector.
# @param target Target value/pose in the frame and model order declared by this operation.
# @param q_init Initial model/arm joint configuration in radians for the iterative pose solve.
# @param params Iterative IK tolerance, damping, step-size and iteration-limit settings.
# @param controlled_joints Optional number of leading model configuration coordinates controlled by
#   the arm.
# @param cancel_check Cancellation predicate checked during the bounded planning/inference
#   operation.
# @param iterate_callback Callback observing each IK iterate for independent qualification or
#   cancellation.
# @return IKResult containing the retained joint configuration, convergence flag, residual norm,
#   iteration count and explicit termination reason, including unsuccessful solves.
def solve_ik(model, data, end_frame_id, target, q_init,
             params=None, controlled_joints=None, cancel_check=None, iterate_callback=None):
    """Damped local-frame IK with four-step backtracking.

    Keep the baseline iteration policy (including refinement after reaching
    tolerance). Stop only at an exact deterministic fixed point; repeating
    the same rejected step cannot improve the result. An optional observer sees
    the initial and every accepted iterate without changing the solver policy.
    """
    params = params or IKParams()
    n = model.nq if controlled_joints is None else controlled_joints
    q = pad_q_for_model(model, q_init, n)
    norm, error = _error(model, data, end_frame_id, q, target)

    ## @brief Report a copy of the current IK iterate and evaluated end-frame pose to the optional
    #   observer.
    def observe():
        if iterate_callback is not None:
            pose = data.oMf[end_frame_id]
            iterate_callback(q[:n].copy(), norm, pose.translation.copy(), pose.rotation.copy())

    observe()
    if norm < params.tolerance:
        return IKResult(q[:n], True, norm, 0, "initial_converged")
    # The model and the SE(3) residual dimensions are fixed during one solve.
    lower_limit = np.where(np.isfinite(model.lowerPositionLimit), model.lowerPositionLimit, 0.0)
    upper_limit = np.where(np.isfinite(model.upperPositionLimit), model.upperPositionLimit, 0.0)
    diagonal = np.diag_indices(error.size)
    for iteration in range(params.max_iter):
        if cancel_check is not None:
            cancel_check()
        pin.computeJointJacobians(model, data, q)
        jacobian = pin.getFrameJacobian(model, data, end_frame_id, pin.LOCAL)
        matrix = jacobian @ jacobian.T
        matrix[diagonal] += params.damping * max(1.0, norm * 10.0)
        step = params.step_size * jacobian.T @ np.linalg.solve(matrix, error)
        for alpha in (1.0, 0.5, 0.25, 0.125):
            candidate = np.minimum(np.maximum(pin.integrate(model, q, alpha * step), lower_limit), upper_limit)
            new_norm, new_error = _error(model, data, end_frame_id, candidate, target)
            if new_norm < norm:
                q, norm, error = candidate, new_norm, new_error
                observe()
                break
        else:
            return IKResult(q[:n], norm < params.tolerance, norm, iteration + 1, "no_improving_step")
    return IKResult(q[:n], norm < params.tolerance, norm, params.max_iter)


## @brief Normalized blend with zero first and second derivatives at endpoints.
# @param phase Normalized interpolation phase used by the minimum-jerk blend.
# @return `10.0 * s ** 3 - 15.0 * s ** 4 + 6.0 * s ** 5`.
def minimum_jerk(phase):
    """Normalized blend with zero first and second derivatives at endpoints."""
    s = np.clip(phase, 0.0, 1.0)
    return 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5


## @brief Sample the baseline SE(3) geodesic; this is not a collision planner.
# @param start Starting homogeneous Cartesian pose with translation in metres.
# @param end Ending homogeneous Cartesian pose with translation in metres.
# @param duration Requested motion duration in seconds.
# @param dt Control/update interval in seconds.
# @return `[start * pin.exp6(delta * minimum_jerk(i / (count - 1))) for i in range(count)]`.
# @throws ValueError Raised with `'duration and dt must be positive'`.
def cartesian_geodesic(start, end, duration, dt):
    """Sample the baseline SE(3) geodesic; this is not a collision planner."""
    if duration <= 0.0 or dt <= 0.0:
        raise ValueError("duration and dt must be positive")
    start, end = pin.SE3(start), pin.SE3(end)
    count = max(2, int(np.ceil(duration / dt)) + 1)
    delta = pin.log6(start.inverse() * end)
    return [start * pin.exp6(delta * minimum_jerk(i / (count - 1)))
            for i in range(count)]


## @brief Compute an interior joint-limit barrier gradient for finite bounded coordinates.
# @param model Pinocchio model supplying finite joint-position limits for the barrier gradient.
# @param q Joint configuration used by the kinematic/command calculation, in the configured joint
#   order.
# @return Vector of length model.nv; finite interior joints receive the limit-avoidance gradient
#   and other entries remain zero.
def _limit_gradient(model, q):
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    dl, dh = q - lo, hi - q
    mask = np.isfinite(lo) & np.isfinite(hi) & (dl > 1e-6) & (dh > 1e-6)
    result = np.zeros(model.nv)
    result[mask] = (dh[mask] - dl[mask]) / (dl[mask] * dh[mask])
    return result


## @brief Track Cartesian poses with DLS; return configurations and convergence flags.
# @param model Pinocchio model used to track the ordered Cartesian poses.
# @param end_frame_id Pinocchio frame index of the controlled end effector.
# @param poses Ordered Cartesian pose targets used by the existing tracker.
# @param q_init Initial model/arm joint configuration in radians for the iterative pose solve.
# @param params Iterative IK tolerance, damping, step-size and iteration-limit settings.
# @param null_gain Gain of the joint-limit avoidance term projected into the IK null space.
# @return Tuple of ordered joint-configuration copies and corresponding convergence flags, one
#   entry per requested Cartesian pose.
def track_poses(model, end_frame_id, poses, q_init, params=None, null_gain=0.1):
    """Track Cartesian poses with DLS; return configurations and convergence flags."""
    params = params or IKParams(step_size=0.8)
    q = np.asarray(q_init, dtype=np.float64).copy()
    data = model.createData()
    points, converged = [], []
    for pose in poses:
        success = False
        for _ in range(params.max_iter):
            pin.computeJointJacobians(model, data, q)
            pin.updateFramePlacements(model, data)
            error = pin.log6(data.oMf[end_frame_id].inverse() * pose).vector
            norm = np.linalg.norm(error)
            if norm < params.tolerance:
                success = True
                break
            jacobian = pin.getFrameJacobian(model, data, end_frame_id, pin.LOCAL)
            matrix = jacobian @ jacobian.T
            matrix[np.diag_indices_from(matrix)] += params.damping * max(1.0, norm * 10.0)
            step = params.step_size * jacobian.T @ np.linalg.solve(matrix, error)
            if null_gain > 0.0:
                gradient = _limit_gradient(model, q)
                step += null_gain * (gradient - jacobian.T @ np.linalg.solve(matrix, jacobian @ gradient))
            q = _clamp(model, pin.integrate(model, q, step))
        points.append(q.copy())
        converged.append(success)
    return points, converged
