## @file grasp_driver.py
# @brief RARS01 SDK transport, feedback checks, joint trajectories and gripper control.
"""RARS01 SDK transport, feedback checks, joint trajectories and gripper control.

The pose controller owns local FK/IK. This adapter is the only motor interface
used by grasping and automatic hand-eye calibration.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np

from rars01_graspnet.gripper_geometry import RarsGripperGeometry
from rars01_graspnet.real_grasp_trajectory import joint_motion_samples, waypoint_motion_samples


GRIPPER_MAX_DISTANCE_M = 0.100


## @brief One measured arm state and its FK pose in the End_link frame.
@dataclass(frozen=True)
class EndLinkFeedback:
    """One measured arm state and its FK pose in the End_link frame."""

    joints: np.ndarray
    velocity: np.ndarray
    pose: np.ndarray
    sequence: int
    age_s: float
    valid: bool


## @brief Validate and flatten a seven-motor configuration vector.
# @param value Seven motor configuration values flattened in configured driver order.
# @param name Stable identifier used in configuration lookup or diagnostics.
# @return `values` with declared type np.ndarray.
# @throws ValueError Raised with `f'robot.rars01.{name} must contain seven values'`.
def _motor_array(value: Any, name: str) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64).reshape(-1)
    if values.size != 7:
        raise ValueError(f"robot.rars01.{name} must contain seven values")
    return values


## @brief Expose one indexed motor's last accepted adapter position, velocity and torque.
class _RarsMotor:
    ## @brief Bind one motor view to its owner and zero-based feedback index.
    # @param owner Owning RARS arm adapter that retains command and accepted measured-feedback
    #   arrays.
    # @param index Zero-based index into the configured sequence/model slots.
    def __init__(self, owner: "RarsArmAdapter", index: int) -> None:
        self._owner = owner
        self._index = index

    ## @brief Project this motor's position, velocity and torque from the owner's last accepted
    #   feedback.
    # @return Result of `SimpleNamespace(pos=float(state[0][self._index]),
    #   vel=float(state[1][self._index]), torq=float(state[2][self._index]))` as Any. Returns None on
    #   the no-value branch.
    def get_state(self) -> Any:
        state = self._owner._state
        if state is None:
            return None
        return SimpleNamespace(
            pos=float(state[0][self._index]),
            vel=float(state[1][self._index]),
            torq=float(state[2][self._index]),
        )


## @brief RARS motor group with the interface expected by the RARS01 pose controller.
class _RarsGroup:
    """RARS motor group with the interface expected by the RARS01 pose controller."""

    ## @brief Bind selected motor indices and initialize per-group control mode, gains and speed
    #   limits.
    # @param owner Owning RARS arm adapter that retains command and accepted measured-feedback
    #   arrays.
    # @param name Stable identifier used in configuration lookup or diagnostics.
    # @param indices Zero-based motor indices selected by this driver group.
    def __init__(self, owner: "RarsArmAdapter", name: str, indices: list[int]) -> None:
        self._owner = owner
        self.name = name
        self._indices = indices
        self._jcfgs = [SimpleNamespace(name=f"joint{i + 1}") for i in indices]
        self._mm = {
            cfg.name: _RarsMotor(owner, index)
            for cfg, index in zip(self._jcfgs, indices)
        }
        self._mit_kp = owner._kp[indices].copy()
        self._mit_kd = owner._kd[indices].copy()
        self._pv_vlim = np.full(len(indices), owner._velocity_limit, dtype=np.float64)
        self._mode = "mit"

    ## @brief Count the motor indices addressed by this command group.
    # @return Result of `len(self._indices)` as int.
    @property
    def num_joints(self) -> int:
        return len(self._indices)

    ## @brief Explicitly enable the adapter's controlled motors.
    def enable(self) -> None:
        self._owner._enable()

    ## @brief Explicitly disable the adapter's controlled motors.
    def disable(self) -> None:
        self._owner._disable()

    ## @brief Select MIT control and retain the configured per-group proportional and derivative
    #   gains.
    # @param kp Position gain used by MIT control.
    # @param kd Velocity gain used by MIT control.
    # @return True.
    # @details Updates stored `_mode`, `_mit_kp`, `_mit_kd`.
    def mode_mit(self, kp: Any = None, kd: Any = None) -> bool:
        self._mode = "mit"
        if kp is not None:
            self._mit_kp = np.asarray(kp, dtype=np.float64).reshape(-1)
        if kd is not None:
            self._mit_kd = np.asarray(kd, dtype=np.float64).reshape(-1)
        self._owner._set_group_mode(self._indices, "mit")
        return True

    ## @brief Select position/velocity control and retain the group's optional velocity limits.
    # @param vlim Positive per-motor position/velocity-mode speed limit in radians per second.
    # @return True.
    # @details Updates stored `_mode`, `_pv_vlim`.
    def mode_pos_vel(self, vlim: Any = None) -> bool:
        self._mode = "pos_vel"
        if vlim is not None:
            self._pv_vlim = np.asarray(vlim, dtype=np.float64).reshape(-1)
        self._owner._set_group_mode(self._indices, "pos_vel", self._pv_vlim)
        return True

    ## @brief Update group MIT targets and transmit immediately only for the arm group.
    # @param pos Requested motor/joint position in the selected control coordinates.
    # @param vel Requested motor/joint angular velocity in radians per second.
    # @param kp Position gain used by MIT control.
    # @param kd Velocity gain used by MIT control.
    # @param tau Feed-forward motor/joint torque in N m, using this driver coordinate convention.
    def send_mit(self, pos: Any, vel: Any = None, kp: Any = None,
                 kd: Any = None, tau: Any = None) -> None:
        n = self.num_joints
        self._owner._update_command(
            self._indices,
            pos=np.asarray(pos, dtype=np.float64).reshape(n),
            vel=np.zeros(n) if vel is None else np.asarray(vel, dtype=np.float64).reshape(n),
            kp=self._mit_kp if kp is None else np.asarray(kp, dtype=np.float64).reshape(n),
            kd=self._mit_kd if kd is None else np.asarray(kd, dtype=np.float64).reshape(n),
            tau=np.zeros(n) if tau is None else np.asarray(tau, dtype=np.float64).reshape(n),
            send=self.name == "arm",
        )

    ## @brief Update group position targets with zero velocity/torque and transmit for the arm
    #   group.
    # @param pos Requested motor/joint position in the selected control coordinates.
    # @param vlim Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    def send_pos_vel(self, pos: Any, vlim: Any = None) -> None:
        del vlim
        values = np.asarray(pos, dtype=np.float64).reshape(self.num_joints)
        self._owner._update_command(
            self._indices, values, np.zeros(self.num_joints),
            self._mit_kp, self._mit_kd, np.zeros(self.num_joints),
            send=self.name == "arm",
        )

    ## @brief Ask the owner to poll a new measured feedback frame.
    def _request_feedback(self) -> None:
        self._owner._poll_feedback()

    ## @brief Select this group's measured joint positions, optionally requesting feedback first.
    # @param request_feedback Whether to request/update driver feedback before returning the cached
    #   state; freshness is still checked separately.
    # @return `state[self._indices]` with declared type np.ndarray.
    def get_positions(self, request_feedback: bool = True) -> np.ndarray:
        state = self._owner.get_state(request_feedback=request_feedback)[0]
        return state[self._indices]


## @brief Adapt the explicit RARS SDK lifecycle and command stream to the existing arm interface.
class RarsArmAdapter:
    """Transport adapter: RARS01 transport and feedback adapter."""

    backend = "rars01"

    ## @brief Validate configured SDK/hardware settings and initialize explicit motor
    #   command/feedback ownership.
    # @param config Configuration mapping governing this component; values are validated by the
    #   owning loader.
    # @param project_root Project root used to resolve SDK, model and configuration resources.
    # @throws RuntimeError Raised with `f'rars_arm_py not found in {module_path}'`.
    # @throws ValueError Raised with `'robot.rars01.control_modes must contain seven pos_vel/mit
    #   values'`.
    # @throws ValueError Raised with `'robot.rars01.joint_directions values must be +1 or -1'`.
    # @throws FileNotFoundError Raised with `f'RARS01 URDF not found: {urdf_path}'`.
    # @throws ValueError Raised with `'robot.rars01.command_limit_epsilon_rad must be
    #   non-negative'`.
    def __init__(self, config: dict[str, Any], project_root: str | Path) -> None:
        hardware = config.get("rars01", config)
        module_path = Path(hardware.get("sdk_python_path", "../rars_arm_sdk/build-python"))
        if not module_path.is_absolute():
            module_path = (Path(project_root) / module_path).resolve()
        if str(module_path) not in sys.path:
            sys.path.insert(0, str(module_path))
        try:
            import rars_arm_py as sdk
        except ImportError as exc:
            raise RuntimeError(f"rars_arm_py not found in {module_path}") from exc
        self._sdk = sdk

        sdk_cfg = sdk.ArmConfiguration()
        sdk_cfg.port_name = str(hardware.get("port", "/dev/ttyACM0"))
        sdk_cfg.baud_rate = int(hardware.get("baud_rate", 921600))
        self._port_name = sdk_cfg.port_name
        self._port_wait_timeout_s = max(
            0.0, float(hardware.get("port_wait_timeout_s", 0.0))
        )
        self._port_retry_interval_s = max(
            0.1, float(hardware.get("port_retry_interval_s", 1.0))
        )
        sdk_cfg.feedback_watchdog_enabled = bool(hardware.get("feedback_watchdog_enabled", True))
        sdk_cfg.feedback_timeout_ms = int(hardware.get("feedback_watchdog_timeout_ms", 1000))
        sdk_cfg.initial_feedback_grace_ms = int(hardware.get("initial_feedback_grace_ms", 1500))
        self._kp = _motor_array(hardware.get("position_kp", [70, 120, 120, 50, 20, 20, 20]), "position_kp")
        self._kd = _motor_array(hardware.get("position_kd", [1, 1, 1, 1, 2, 1, 1]), "position_kd")
        sdk_cfg.default_kp = self._kp.tolist()
        sdk_cfg.default_kd = self._kd.tolist()
        self._rate = float(hardware.get("command_rate_hz", 100.0))
        self._velocity_limit = float(hardware.get("velocity_limit_rad_s", 0.5))
        sdk_cfg.command_rate_hz = self._rate
        mode_names = hardware.get("control_modes", ["pos_vel"] * 6 + ["mit"])
        if len(mode_names) != 7 or any(name not in ("pos_vel", "mit") for name in mode_names):
            raise ValueError("robot.rars01.control_modes must contain seven pos_vel/mit values")
        sdk_cfg.control_modes = [
            sdk.ArmControlMode.POSITION_VELOCITY
            if name == "pos_vel" else sdk.ArmControlMode.MIT
            for name in mode_names
        ]
        pv_limits = hardware.get(
            "position_velocity_limits_rad_s", [self._velocity_limit] * 6 + [2.0]
        )
        pv_limits_array = _motor_array(pv_limits, "position_velocity_limits_rad_s")
        sdk_cfg.position_velocity_limits = pv_limits_array.tolist()
        # The sixth-axis pose controller uses these same hard limits when it
        # chooses a duration for a minimum-jerk calibration move.
        self.position_velocity_limits_rad_s = pv_limits_array[:6].copy()

        directions = _motor_array(
            hardware.get("joint_directions", [1, 1, 1, 1, 1, 1, 1]),
            "joint_directions",
        )
        if not np.all(np.isin(directions, (-1.0, 1.0))):
            raise ValueError("robot.rars01.joint_directions values must be +1 or -1")
        lower = np.empty(7, dtype=np.float64)
        upper = np.empty(7, dtype=np.float64)
        for index, requested_direction in enumerate(directions):
            motor = sdk_cfg.motor(index)
            old_direction = float(motor.direction)
            old_lower = float(motor.joint_position_min)
            old_upper = float(motor.joint_position_max)
            coordinate_sign = float(requested_direction) * old_direction
            transformed = (coordinate_sign * old_lower, coordinate_sign * old_upper)
            motor.direction = float(requested_direction)
            motor.joint_position_min = min(transformed)
            motor.joint_position_max = max(transformed)
            lower[index] = float(motor.joint_position_min)
            upper[index] = float(motor.joint_position_max)

        self._sdk_arm = sdk.RarsArm(sdk_cfg)
        urdf_path = Path(
            hardware.get(
                "urdf_path", "../rars01_description/urdf/rars01_control.urdf"
            )
        )
        if not urdf_path.is_absolute():
            urdf_path = (Path(project_root) / urdf_path).resolve()
        if not urdf_path.is_file():
            raise FileNotFoundError(f"RARS01 URDF not found: {urdf_path}")
        self._urdf_path = urdf_path
        self._end_effector_frame = str(hardware.get("end_effector_frame", "End_link"))
        self._feedback_timeout = float(hardware.get("feedback_timeout_s", 2.0))
        self.max_grasp_width_m = float(hardware.get("max_grasp_width_m", 0.100))
        self._joint_lower = lower
        self._joint_upper = upper
        self._limit_epsilon = float(hardware.get("command_limit_epsilon_rad", 0.01))
        if self._limit_epsilon < 0.0:
            raise ValueError("robot.rars01.command_limit_epsilon_rad must be non-negative")
        self._home = np.asarray(hardware.get("home_joints_rad", [0] * 6), dtype=np.float64)
        self._start_tolerance = float(hardware.get("start_tolerance_rad", 0.15))
        self._state: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._raw_position: Optional[np.ndarray] = None
        self._feedback_sequence = 0
        self._feedback_monotonic: Optional[float] = None
        self._last_feedback_poll_monotonic: Optional[float] = None
        self._last_feedback_valid = False
        self._motor_enabled_seen = np.zeros(7, dtype=bool)
        self._pos = np.zeros(7, dtype=np.float64)
        self._vel = np.zeros(7, dtype=np.float64)
        self._cmd_kp = self._kp.copy()
        self._cmd_kd = self._kd.copy()
        self._tau = np.zeros(7, dtype=np.float64)
        self._lock = threading.RLock()
        self._connected = False
        self._enabled = False
        self._running = False
        self._ctrl_thread: Optional[threading.Thread] = None
        self._failure: Optional[Exception] = None
        self._start_validated = False
        self.groups = {
            "arm": _RarsGroup(self, "arm", list(range(6))),
            "gripper": _RarsGroup(self, "gripper", [6]),
        }
        self._motor_map = {
            name: motor
            for group in self.groups.values()
            for name, motor in group._mm.items()
        }

    ## @brief Declare that this arm adapter exposes a gripper channel.
    # @return True.
    @property
    def has_gripper(self) -> bool:
        return True

    ## @brief Read the configured motor-command stream rate in hertz.
    # @return The stored `_rate` value.
    @property
    def rate(self) -> float:
        return self._rate

    ## @brief Forward supported adapter attributes while preserving missing-name errors.
    # @param name Stable identifier used in configuration lookup or diagnostics.
    # @return `self.groups[name]` with declared type Any.
    # @throws AttributeError Raised with `name`.
    def __getattr__(self, name: str) -> Any:
        if name in ("arm", "gripper") and "groups" in self.__dict__:
            return self.groups[name]
        raise AttributeError(name)

    ## @brief Explicitly enable all controlled arm and gripper motors.
    def enable_all(self) -> None:
        self._enable()

    ## @brief Explicitly disable all controlled arm and gripper motors.
    def disable_all(self) -> None:
        self._disable()

    ## @brief Intersect the RARS01 URDF limits with RARS hardware limits.
    # @param model Pinocchio model whose joint-position limits are intersected with driver hardware
    #   bounds.
    # @throws ValueError Raised with `'RARS01 URDF and RARS01 hardware joint limits do not
    #   overlap'`.
    def constrain_model(self, model: Any) -> None:
        """Intersect the RARS01 URDF limits with RARS hardware limits."""
        n = min(6, int(model.nq))
        model.lowerPositionLimit[:n] = np.maximum(
            model.lowerPositionLimit[:n], self._joint_lower[:n]
        )
        model.upperPositionLimit[:n] = np.minimum(
            model.upperPositionLimit[:n], self._joint_upper[:n]
        )
        if np.any(model.lowerPositionLimit[:n] >= model.upperPositionLimit[:n]):
            raise ValueError("RARS01 URDF and RARS01 hardware joint limits do not overlap")

    ## @brief Load the unchanged RARS URDF while retaining the baseline algorithms.
    # @return `model` with declared type Any.
    # @throws ValueError Raised with `f'RARS01 end-effector frame not found:
    #   {self._end_effector_frame}'`.
    def load_kinematic_model(self) -> Any:
        """Load the unchanged RARS URDF while retaining the baseline algorithms."""
        import pinocchio as pin

        model = pin.buildModelFromUrdf(str(self._urdf_path))
        frame_id = model.getFrameId(self._end_effector_frame)
        if frame_id >= model.nframes:
            raise ValueError(
                f"RARS01 end-effector frame not found: {self._end_effector_frame}"
            )
        # TCP helper functions request the configured name `end_link`.
        # Add a Pinocchio-only alias; the URDF file itself remains unchanged.
        if model.getFrameId("end_link") >= model.nframes:
            source = model.frames[frame_id]
            alias = pin.Frame(
                "end_link",
                source.parentJoint,
                source.parentFrame,
                source.placement,
                pin.FrameType.OP_FRAME,
            )
            model.addFrame(alias, False)
        self.constrain_model(model)
        return model

    ## @brief Attach the configured kinematic model, model data and end-link frame to a controller.
    # @param controller Pose controller receiving the adapter's configured model, data and End-link
    #   frame index.
    def configure_controller_kinematics(self, controller: Any) -> None:
        model = self.load_kinematic_model()
        controller._model = model
        controller._data = model.createData()
        controller._end_frame_id = model.getFrameId("end_link")

    ## @brief Load/configure the SDK transport and begin feedback reception explicitly.
    # @details Updates stored `_connected`.
    # @details Invokes `self._sdk_arm.connect` on the owned/configured resources.
    # @throws RuntimeError Raised with `f'RARS01 port {self._port_name} did not become available
    #   within {self._port_wait_timeout_s:.1f}s: {last_error}'`.
    def connect(self) -> None:
        if self._connected:
            return
        deadline = time.monotonic() + self._port_wait_timeout_s
        last_error = ""
        while True:
            if self._sdk_arm.connect():
                self._connected = True
                return
            last_error = str(self._sdk_arm.last_error)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"RARS01 port {self._port_name} did not become available "
                    f"within {self._port_wait_timeout_s:.1f}s: {last_error}"
                )
            time.sleep(self._port_retry_interval_s)

    ## @brief Send explicit enable actions only after the configured connection checks.
    # @details Updates stored `_enabled`.
    # @details Invokes `self._sdk_arm.enable` on the owned/configured resources.
    # @throws RuntimeError Raised with `f'RARS01 enable failed: {self._sdk_arm.last_error}'`.
    def _enable(self) -> None:
        if not self._enabled:
            if not self._sdk_arm.enable():
                raise RuntimeError(f"RARS01 enable failed: {self._sdk_arm.last_error}")
            self._enabled = True

    ## @brief Configure modes and positive velocity limits before active streaming.
    # @param indices Zero-based motor indices selected by this driver group.
    # @param mode Explicit control/calibration mode selected before the relevant operation.
    # @param velocity_limits Unused compatibility argument accepted to match the existing callback,
    #   adapter or regression-fixture signature.
    # @throws RuntimeError Raised with `'Control modes can only be changed while motors are
    #   disabled'`.
    # @throws RuntimeError Raised with `f'RARS01 mode change failed: {self._sdk_arm.last_error}'`.
    def _set_group_mode(self, indices: list[int], mode: str,
                        velocity_limits: Optional[np.ndarray] = None) -> None:
        del velocity_limits
        modes = list(self._sdk_arm.control_modes)
        selected = (self._sdk.ArmControlMode.POSITION_VELOCITY
                    if mode == "pos_vel" else self._sdk.ArmControlMode.MIT)
        if all(modes[index] == selected for index in indices):
            return
        if self._enabled:
            raise RuntimeError("Control modes can only be changed while motors are disabled")
        for index in indices:
            modes[index] = selected
        if not self._sdk_arm.set_control_modes(modes):
            raise RuntimeError(f"RARS01 mode change failed: {self._sdk_arm.last_error}")

    ## @brief Request disable through the owned SDK transport and update local loop state.
    # @details Updates stored `_enabled`.
    # @details Invokes `self._sdk_arm.disable` on the owned/configured resources.
    # @throws RuntimeError Raised with `f'RARS01 disable failed: {self._sdk_arm.last_error}'`.
    def _disable(self) -> None:
        if self._enabled:
            if not self._sdk_arm.disable():
                raise RuntimeError(f"RARS01 disable failed: {self._sdk_arm.last_error}")
            self._enabled = False

    ## @brief Consume new SDK feedback and preserve its update sequence and receipt age.
    # @return True if qualification succeeds; False if an explicit rejection branch is reached.
    # @details Updates stored `_last_feedback_poll_monotonic`, `_last_feedback_valid`,
    #   `_motor_enabled_seen`, `_raw_position`, `_state`, `_feedback_sequence`.
    # @throws RuntimeError Raised with `f'RARS01 motor fault: {details}'`.
    # @throws RuntimeError Raised with `f'RARS01 motors disabled unexpectedly: {motors}'`.
    # @throws RuntimeError Raised with `'RARS01 SDK feedback watchdog tripped'`.
    # @throws RuntimeError Raised with `'RARS01 STM32 command watchdog tripped'`.
    def _poll_feedback(self) -> bool:
        now = time.monotonic()
        raw = self._sdk_arm.try_read_joint_state()
        # The non-blocking SDK API returns None simply when the serial buffer
        # has no *new* complete frame.  It does not invalidate the last good
        # measured state; freshness is checked from its timestamp separately.
        if raw is None:
            return False
        if not all(raw.valid):
            with self._lock:
                self._last_feedback_poll_monotonic = now
                self._last_feedback_valid = False
            return False
        motor_status = np.asarray(raw.error, dtype=np.uint8)
        fault_indices = np.flatnonzero((motor_status >= 8) & (motor_status <= 14))
        if fault_indices.size:
            details = ", ".join(
                f"motor {index + 1}=status {int(motor_status[index])}"
                for index in fault_indices
            )
            raise RuntimeError(f"RARS01 motor fault: {details}")
        enabled_now = motor_status == 1
        unexpectedly_disabled = np.flatnonzero(
            self._motor_enabled_seen & (motor_status == 0) & self._enabled
        )
        if unexpectedly_disabled.size:
            motors = ", ".join(str(index + 1) for index in unexpectedly_disabled)
            raise RuntimeError(f"RARS01 motors disabled unexpectedly: {motors}")
        self._motor_enabled_seen |= enabled_now

        communication = self._sdk_arm.communication_status()
        if communication.watchdog_tripped:
            raise RuntimeError("RARS01 SDK feedback watchdog tripped")
        if communication.stm32_watchdog_tripped:
            raise RuntimeError("RARS01 STM32 command watchdog tripped")
        measured_position = np.asarray(raw.position, dtype=np.float64)
        control_position = measured_position.copy()
        near_lower = (
            (control_position < self._joint_lower)
            & ((self._joint_lower - control_position) <= self._limit_epsilon)
        )
        near_upper = (
            (control_position > self._joint_upper)
            & ((control_position - self._joint_upper) <= self._limit_epsilon)
        )
        control_position[near_lower] = self._joint_lower[near_lower]
        control_position[near_upper] = self._joint_upper[near_upper]
        state = (
            control_position,
            np.asarray(raw.velocity, dtype=np.float64),
            np.asarray(raw.torque, dtype=np.float64),
        )
        with self._lock:
            self._raw_position = measured_position
            self._state = state
            self._feedback_sequence += 1
            self._feedback_monotonic = now
            self._last_feedback_poll_monotonic = now
            self._last_feedback_valid = True
        return True

    ## @brief Return raw arm feedback with an update sequence and sample age.
    # @param refresh Whether to poll/update measured feedback before reading the cached snapshot.
    # @return Tuple containing `self._raw_position[:6].copy()`, `self._state[1][:6].copy()`,
    #   `int(self._feedback_sequence)`, `max(0.0, time.monotonic() - self._feedback_monotonic)`,
    #   `bool(self._last_feedback_valid)`.
    # @throws RuntimeError Raised with `f'RARS01 control loop failed: {self._failure}'`.
    # @throws RuntimeError Raised with `'RARS01 feedback is not ready'`.
    def arm_feedback_snapshot(
        self, refresh: bool = False
    ) -> tuple[np.ndarray, np.ndarray, int, float, bool]:
        """Return raw arm feedback with an update sequence and sample age."""
        if self._failure is not None:
            raise RuntimeError(f"RARS01 control loop failed: {self._failure}") from self._failure
        if refresh:
            self._poll_feedback()
        with self._lock:
            if (
                self._raw_position is None
                or self._state is None
                or self._feedback_monotonic is None
            ):
                raise RuntimeError("RARS01 feedback is not ready")
            return (
                self._raw_position[:6].copy(),
                self._state[1][:6].copy(),
                int(self._feedback_sequence),
                max(0.0, time.monotonic() - self._feedback_monotonic),
                bool(self._last_feedback_valid),
            )

    ## @brief Expose the measured arm state, optionally polling new feedback first.
    # @param request_feedback Whether to request/update driver feedback before returning the cached
    #   state; freshness is still checked separately.
    # @return Result of `tuple((values.copy() for values in self._state))` as tuple[np.ndarray,
    #   np.ndarray, np.ndarray].
    # @throws RuntimeError Raised with `f'RARS01 control loop failed: {self._failure}'`.
    # @throws RuntimeError Raised with `'No valid feedback from all seven RARS01 motors'`.
    def get_state(self, request_feedback: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._failure is not None:
            raise RuntimeError(f"RARS01 control loop failed: {self._failure}") from self._failure
        deadline = time.monotonic() + self._feedback_timeout
        while self._state is None and time.monotonic() < deadline:
            self._poll_feedback()
            if self._state is None:
                time.sleep(0.01)
        if request_feedback and self._state is not None and not self._running:
            self._poll_feedback()
        if self._state is None:
            raise RuntimeError("No valid feedback from all seven RARS01 motors")
        with self._lock:
            return tuple(values.copy() for values in self._state)  # type: ignore[return-value]

    ## @brief Update selected motor targets under the command lock and optionally transmit.
    # @param indices Zero-based motor indices selected by this driver group.
    # @param pos Requested motor/joint position in the selected control coordinates.
    # @param vel Requested motor/joint angular velocity in radians per second.
    # @param kp Position gain used by MIT control.
    # @param kd Velocity gain used by MIT control.
    # @param tau Feed-forward motor/joint torque in N m, using this driver coordinate convention.
    # @param send Whether this update immediately transmits the buffered seven-motor command.
    # @throws RuntimeError Raised with `f'RARS01 command failed: {self._sdk_arm.last_error}'`.
    def _update_command(self, indices: list[int], pos: np.ndarray, vel: np.ndarray,
                        kp: np.ndarray, kd: np.ndarray, tau: np.ndarray, send: bool) -> None:
        with self._lock:
            self._pos[indices] = pos
            self._vel[indices] = vel
            self._cmd_kp[indices] = kp
            self._cmd_kd[indices] = kd
            self._tau[indices] = tau
            if not send:
                return
            self._pos[:] = self._positions_for_command(self._pos)
            ok = self._sdk_arm.send_configured(
                self._pos.tolist(), self._vel.tolist(), self._cmd_kp.tolist(),
                self._cmd_kd.tolist(), self._tau.tolist(),
            )
        if not ok:
            raise RuntimeError(f"RARS01 command failed: {self._sdk_arm.last_error}")
        self._poll_feedback()

    ## @brief Validate and clamp joint targets using the declared SDK/URDF limit contract.
    # @param positions Motor/joint position targets in the configured driver order.
    # @return Result of `np.clip(values, self._joint_lower, self._joint_upper)` as np.ndarray.
    # @throws RuntimeError Raised with `f'RARS01 logical joint {index + 1} target
    #   {values[index]:.6f} rad is outside [{self._joint_lower[index]:.6f},
    #   {self._joint_upper[index]:.6f}]'`.
    def _positions_for_command(self, positions: np.ndarray) -> np.ndarray:
        values = np.asarray(positions, dtype=np.float64).reshape(7)
        below = self._joint_lower - values
        above = values - self._joint_upper
        violation = np.maximum(below, above)
        if float(np.max(violation)) > self._limit_epsilon:
            index = int(np.argmax(violation))
            raise RuntimeError(
                f"RARS01 logical joint {index + 1} target {values[index]:.6f} rad "
                f"is outside [{self._joint_lower[index]:.6f}, "
                f"{self._joint_upper[index]:.6f}]"
            )
        return np.clip(values, self._joint_lower, self._joint_upper)

    ## @brief Start the explicitly requested cyclic sender and preserve callback failures.
    # @param control_fn Cyclic motor-control callback invoked by the owned transport loop.
    # @param rate Optional cyclic update frequency in hertz.
    # @details Updates stored `_start_validated`, `_running`, `_failure`, `_ctrl_thread`.
    # @details Invokes `self._ctrl_thread.start` on the owned/configured resources.
    # @throws RuntimeError Raised with `f'RARS01 must start in home; max error={error:.3f} rad,
    #   limit={self._start_tolerance:.3f} rad'`.
    def start_control_loop(self, control_fn: Any, rate: Optional[float] = None) -> None:
        initial = self.get_state()
        if not self._start_validated:
            error = float(np.max(np.abs(initial[0][:6] - self._home)))
            if error > self._start_tolerance:
                raise RuntimeError(
                    f"RARS01 must start in home; max error={error:.3f} rad, "
                    f"limit={self._start_tolerance:.3f} rad"
                )
            self._start_validated = True
        with self._lock:
            initial_command = self._positions_for_command(initial[0])
            self._pos[:] = initial_command
        measured = self._raw_position if self._raw_position is not None else initial[0]
        print(f"[RARS01] initial feedback [rad]: {np.round(measured, 6).tolist()}")
        if not np.array_equal(measured, initial_command):
            print(
                "[RARS01] boundary-corrected first command [rad]: "
                f"{np.round(initial_command, 6).tolist()}"
            )
        self._running = True
        self._failure = None
        loop_rate = float(rate or self._rate)

        ## @brief Stream the current controlled targets at the configured monotonic schedule.
        # @details Updates stored `_failure`, `_running`.
        def loop() -> None:
            dt = 1.0 / loop_rate
            while self._running:
                started = time.perf_counter()
                try:
                    control_fn(self, dt)
                except Exception as exc:
                    self._failure = exc
                    self._running = False
                    print(f"[RARS01] control loop fault: {exc}", flush=True)
                    return
                time.sleep(max(0.0, dt - (time.perf_counter() - started)))

        self._ctrl_thread = threading.Thread(target=loop, name="rars-control", daemon=True)
        self._ctrl_thread.start()

    ## @brief Raise immediately when the background loop or motor hardware failed.
    # @throws RuntimeError Raised with `f'RARS01 control loop failed: {self._failure}'`.
    # @throws RuntimeError Raised with `'RARS01 control loop stopped unexpectedly'`.
    # @throws RuntimeError Raised with `'RARS01 SDK feedback watchdog tripped'`.
    # @throws RuntimeError Raised with `'RARS01 STM32 command watchdog tripped'`.
    def check_health(self) -> None:
        """Raise immediately when the background loop or motor hardware failed."""
        if self._failure is not None:
            raise RuntimeError(f"RARS01 control loop failed: {self._failure}") from self._failure
        if self._start_validated and not self._running:
            raise RuntimeError("RARS01 control loop stopped unexpectedly")
        communication = self._sdk_arm.communication_status()
        if communication.watchdog_tripped:
            raise RuntimeError("RARS01 SDK feedback watchdog tripped")
        if communication.stm32_watchdog_tripped:
            raise RuntimeError("RARS01 STM32 command watchdog tripped")

    ## @brief Stop and join the owned command sender before another motion can take ownership.
    # @details Updates stored `_running`, `_ctrl_thread`.
    def stop_control_loop(self) -> None:
        self._running = False
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=2.0)
            self._ctrl_thread = None

    ## @brief Release the command loop and SDK connection through the explicit shutdown path.
    # @details Updates stored `_connected`.
    # @details Invokes `self._sdk_arm.disconnect` on the owned/configured resources.
    def disconnect(self) -> None:
        self.stop_control_loop()
        try:
            self._disable()
        finally:
            if self._connected:
                self._sdk_arm.disconnect()
                self._connected = False


## @brief Own measured gripper control while coordinating explicitly requested arm trajectories.
class GraspDriver:
    MAX_DISTANCE_M = GRIPPER_MAX_DISTANCE_M
    _STATE_IDLE = "idle"
    _STATE_POSITION = "position"
    _STATE_CLOSING = "closing"
    _STATE_HOLDING = "holding"

    ## @brief Bind arm/controller kinematics and initialize configured gripper geometry and motion
    #   interfaces.
    # @param arm Existing arm adapter, or original arm thermal snapshot in the thermal-recording
    #   helper.
    # @param controller Existing pose controller whose arm loop and trajectory state this driver
    #   coordinates.
    # @param gripper_config Configured gripper backend, linkage geometry and motor-command limits.
    # @throws ValueError Raised with `'Hardware config missing groups.arm'`.
    # @throws ValueError Raised with `'Hardware config missing groups.gripper'`.
    # @throws ValueError Raised with `'groups.gripper has no joints'`.
    # @throws ValueError Raised with `'GraspDriver requires RARS01'`.
    def __init__(
        self,
        arm: Any,
        controller: Any,
        gripper_config: Optional[dict] = None,
    ) -> None:
        self._arm = arm
        self._controller = controller
        self._arm_group = arm.groups.get("arm")
        self._gripper_group = arm.groups.get("gripper")
        if self._arm_group is None:
            raise ValueError("Hardware config missing groups.arm")
        if self._gripper_group is None or not arm.has_gripper:
            raise ValueError("Hardware config missing groups.gripper")
        gripper_jcfgs = getattr(self._gripper_group, "_jcfgs", [])
        if not gripper_jcfgs:
            raise ValueError("groups.gripper has no joints")
        self._gripper_name = gripper_jcfgs[0].name
        self._gripper_motor: Any = None

        from rars01_graspnet.pinocchio_math import compute_fk, pad_q_for_model

        self._compute_fk = compute_fk
        self._pad_q_for_model = pad_q_for_model
        self._model = arm.load_kinematic_model()
        self._n = self._arm_group.num_joints
        configure_controller = getattr(arm, "configure_controller_kinematics", None)
        if configure_controller is not None:
            configure_controller(self._controller)
        self._end_frame_name = self._model.frames[self._controller._end_frame_id].name

        backend = str(getattr(arm, "backend", "rars01"))
        if backend != "rars01":
            raise ValueError("GraspDriver requires RARS01")
        defaults = {
            "rars01": {"angle_open": 1.0, "counterclockwise": False, "tau_max": 1.5, "close_torque": 1.0, "default_force": 0.30},
        }[backend]
        gcfg = {**defaults, **((gripper_config or {}).get(backend) or {})}
        self.MAX_DISTANCE_M = float(getattr(arm, "max_grasp_width_m", GRIPPER_MAX_DISTANCE_M))
        motion_sign = 1.0 if bool(gcfg.get("counterclockwise")) else -1.0
        self._angle_open = -motion_sign * abs(float(gcfg["angle_open"]))
        self._tau_max = abs(float(gcfg["tau_max"]))
        self._open_sign = 1.0 if self._angle_open >= 0.0 else -1.0
        self._close_sign = motion_sign
        self._close_torque = self._close_sign * abs(float(gcfg["close_torque"]))
        self._default_force = self._close_sign * abs(float(gcfg["default_force"]))
        self._closed_position = float(gcfg.get("closed_position_rad", 0.0))
        self._open_soft_limit = self._closed_position + 0.98 * self._angle_open
        self._open_lo = min(self._open_soft_limit, self._closed_position)
        self._open_hi = max(self._open_soft_limit, self._closed_position)
        self._hard_stop_offset = abs(float(gcfg.get("hard_stop_angle_rad", 0.05)))
        self._arrive_tol = abs(float(gcfg.get("arrive_tolerance_rad", 0.12)))
        self._kp_move = float(gcfg.get("move_kp", 5.0))
        self._kd_move = float(gcfg.get("move_kd", 1.0))
        self._kp_hold = float(gcfg.get("hold_kp", self._kp_move))
        self._kd_hold = float(gcfg.get("hold_kd", self._kd_move))
        self._kd_close = float(gcfg.get("close_kd", 0.5))
        # Blend torque contact into position holding to avoid a wrist impulse.
        self._hold_ramp_s = max(0.0, float(gcfg.get("hold_ramp_s", 0.30)))
        self._hold_ramp_elapsed = 0.0
        self._stall_vel = abs(float(gcfg.get("stall_velocity_rad_s", 0.05)))
        self._startup_dist = abs(float(gcfg.get("startup_distance_rad", 0.30)))
        self._state_lock = threading.Lock()
        self._state = self._STATE_IDLE
        self._target_pos = self._closed_position
        self._start_pos = self._closed_position
        self._contact_pos = self._closed_position
        self._hold_torque = self._default_force
        self._position_reached = True
        self._grasp_result: Optional[bool] = None
        self._last_gripper_state: Optional[tuple[float, float, float]] = None
        self._backend = backend
        if backend == "rars01":
            self._gripper_geometry = RarsGripperGeometry(
                linkage_radius_m=gcfg.get("linkage_radius_m", 0.0375),
                connecting_rod_length_m=gcfg.get("connecting_rod_length_m", 0.040),
                carriage_width_m=gcfg.get("carriage_width_m", 0.030),
                maximum_width_m=self.MAX_DISTANCE_M,
                jaw_center_End_link_m=gcfg.get("jaw_center_End_link_m", [-0.040, 0.0, 0.0]),
                jaw_depth_m=gcfg.get("jaw_depth_m", 0.080),
                jaw_height_m=gcfg.get("jaw_height_m", 0.046),
                R_grasp_End_link=gcfg.get("R_grasp_End_link", np.eye(3)),
                motor_angle_limit_rad=abs(self._angle_open),
            )
            self.MAX_DISTANCE_M = self._gripper_geometry.maximum_width_m

    ## @brief Start the SDK arm controller and let this driver own the gripper.
    # @param passive_gripper Whether initial driver startup should leave gripper command ownership
    #   passive.
    # @details Updates stored `_gripper_motor`.
    # @details Invokes `self._arm.connect`, `self._arm_group.enable`, `self._gripper_group.enable`
    #   on the owned/configured resources.
    def start(self, passive_gripper: bool = False) -> None:
        """Start the SDK arm controller and let this driver own the gripper.

        ``passive_gripper`` is only for a calibration session: motor 7 receives
        zero gains until an explicit opening command is requested.
        """
        if getattr(self._controller, "_running", False):
            return

        self._controller._has_gripper = False
        self._arm.connect()
        self._gripper_motor = self._gripper_group._mm[self._gripper_name]
        if self._arm_group:
            if self._controller._arm_control_mode == "mit":
                self._arm_group.mode_mit(
                    kp=self._arm_group._mit_kp,
                    kd=self._arm_group._mit_kd,
                )
            else:
                self._arm_group.mode_pos_vel()
            self._arm_group.enable()

        self._gripper_group.mode_mit()
        self._gripper_group.enable()
        self._prime_arm_target()
        self._prime_gripper_state()
        if passive_gripper:
            state = self._wait_gripper_state()
            self._gripper_group.send_mit(
                np.array([state[0]], dtype=np.float64),
                kp=np.zeros(1, dtype=np.float64),
                kd=np.zeros(1, dtype=np.float64),
                tau=np.zeros(1, dtype=np.float64),
            )
        self._arm.start_control_loop(self._loop_cb)
        self._controller._running = True

    ## @brief Update only the driver-owned gripper during the SDK arm control callback.
    # @param r Arm/transport object forwarded unchanged to the controller's cyclic callback.
    # @param dt Control/update interval in seconds.
    def _loop_cb(self, r: Any, dt: float) -> None:
        self._controller._loop_cb(r, dt)
        self.gripper_tick(dt)

    ## @brief Require the explicit controller start and current healthy sender state.
    # @throws RuntimeError Raised with `'GraspDriver is not started; call grasp_driver.start()
    #   first'`.
    def _ensure_running(self) -> None:
        if not getattr(self._controller, "_running", False):
            raise RuntimeError("GraspDriver is not started; call grasp_driver.start() first")

    ## @brief Propagate background controller and measured motor-health failures.
    def check_health(self) -> None:
        checker = getattr(self._arm, "check_health", None)
        if checker is not None:
            checker()

    ## @brief Move RARS01 safely to a Cartesian calibration pose.
    # @param x X coordinate in the function declared geometric frame.
    # @param y Y coordinate in the function declared geometric frame.
    # @param z Z coordinate in the function declared geometric frame.
    # @param roll Roll angle in radians for the requested Cartesian orientation.
    # @param pitch Pitch angle in radians for the requested Cartesian orientation.
    # @param yaw Heading angle in radians in the associated map/vehicle frame.
    # @param minimum_duration_s Lower bound on generated motion duration in seconds.
    # @return Result of `self._start_rars_joint_motion(q_start, q_end, minimum_duration_s)` as
    #   Optional[float]. Returns None on the no-value branch.
    # @throws RuntimeError Raised with `'move_rars_calibration_pose is only available for RARS01'`.
    # @throws RuntimeError Raised with `'RARS01 calibration requires POS_VEL arm control'`.
    # @throws ValueError Raised with `'minimum_duration_s must be positive'`.
    def move_rars_calibration_pose(
        self,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
        minimum_duration_s: float,
    ) -> Optional[float]:
        """Move RARS01 safely to a Cartesian calibration pose.

        The target is solved as a Cartesian pose, but the executed path is a
        bounded joint-space minimum-jerk trajectory.  This avoids accepting
        unconverged intermediate CLIK points from the Cartesian tracker.
        Returns the actual trajectory duration, or ``None`` when no safe IK
        target exists.  Only the RARS01 calibration script uses this method.
        """
        if self._backend != "rars01":
            raise RuntimeError("move_rars_calibration_pose is only available for RARS01")
        self._ensure_running()
        if self._controller._arm_control_mode != "posvel":
            raise RuntimeError("RARS01 calibration requires POS_VEL arm control")
        if minimum_duration_s <= 0.0:
            raise ValueError("minimum_duration_s must be positive")

        from rars01_graspnet.pinocchio_math import (
            pos_rot_to_se3,
            solve_ik,
        )

        q_all, _, _ = self._arm.get_state()
        q_start = np.asarray(q_all[:self._n], dtype=np.float64)
        q_start_model = self._pad_q_for_model(self._model, q_start, self._n)
        target = pos_rot_to_se3(
            np.array([x, y, z], dtype=np.float64),
            roll=roll, pitch=pitch, yaw=yaw,
        )
        ik_result = solve_ik(
            self._model, self._model.createData(), self._controller._end_frame_id,
            target, q_start_model, self._controller._ik_solver_params,
            controlled_joints=self._n,
        )
        if not ik_result.success:
            print(f"[RARS01/Calib] IK unavailable, err={ik_result.error:.4f}")
            return None

        q_end = np.asarray(ik_result.q[:self._n], dtype=np.float64)
        lower = self._model.lowerPositionLimit[:self._n]
        upper = self._model.upperPositionLimit[:self._n]
        if (not np.all(np.isfinite(q_end)) or np.any(q_end < lower) or np.any(q_end > upper)):
            print("[RARS01/Calib] IK target is outside joint limits, skipping")
            return None

        return self._start_rars_joint_motion(q_start, q_end, minimum_duration_s)

    ## @brief Execute a previously validated RARS01 IK result without solving IK again.
    # @param target_joints Target arm joint angles in radians in the configured six-joint order.
    # @param minimum_duration_s Lower bound on generated motion duration in seconds.
    # @return Result of `self._start_rars_joint_motion(q_start, q_end, minimum_duration_s)` as
    #   float.
    # @throws RuntimeError Raised with `'move_rars_joint_target is only available for RARS01'`.
    # @throws RuntimeError Raised with `'RARS01 joint motion requires POS_VEL arm control'`.
    def move_rars_joint_target(
        self,
        target_joints: np.ndarray,
        minimum_duration_s: float,
    ) -> float:
        """Execute a previously validated RARS01 IK result without solving IK again."""
        if self._backend != "rars01":
            raise RuntimeError("move_rars_joint_target is only available for RARS01")
        self._ensure_running()
        if self._controller._arm_control_mode != "posvel":
            raise RuntimeError("RARS01 joint motion requires POS_VEL arm control")
        q_start = np.asarray(self._arm.get_state()[0][:self._n], dtype=np.float64)
        q_end = np.asarray(target_joints, dtype=np.float64).reshape(self._n)
        return self._start_rars_joint_motion(q_start, q_end, minimum_duration_s)

    ## @brief Stream prevalidated Cartesian-IK waypoints as one RARS01 trajectory.
    # @param waypoints Ordered prevalidated joint-angle waypoints in radians.
    # @param minimum_duration_s Lower bound on generated motion duration in seconds.
    # @return Result of `self._queue_rars_joint_trajectory(points, duration)` as float.
    # @throws RuntimeError Raised with `'move_rars_joint_waypoints is only available for RARS01'`.
    # @throws RuntimeError Raised with `'RARS01 Cartesian waypoint motion requires POS_VEL arm
    #   control'`.
    # @throws ValueError Raised with `'minimum_duration_s must be positive'`.
    # @throws ValueError Raised with `'at least one RARS01 waypoint is required'`.
    # @throws ValueError Raised with `'RARS01 Cartesian waypoint is outside joint limits'`.
    def move_rars_joint_waypoints(
        self,
        waypoints: tuple[np.ndarray, ...],
        minimum_duration_s: float,
    ) -> float:
        """Stream prevalidated Cartesian-IK waypoints as one RARS01 trajectory."""
        if self._backend != "rars01":
            raise RuntimeError("move_rars_joint_waypoints is only available for RARS01")
        self._ensure_running()
        if self._controller._arm_control_mode != "posvel":
            raise RuntimeError("RARS01 Cartesian waypoint motion requires POS_VEL arm control")
        if minimum_duration_s <= 0.0:
            raise ValueError("minimum_duration_s must be positive")
        if not waypoints:
            raise ValueError("at least one RARS01 waypoint is required")

        q_start = np.asarray(self._arm.get_state()[0][:self._n], dtype=np.float64)
        q_targets = [np.asarray(point, dtype=np.float64).reshape(self._n) for point in waypoints]
        lower = self._model.lowerPositionLimit[:self._n]
        upper = self._model.upperPositionLimit[:self._n]
        if any(
            not np.all(np.isfinite(point)) or np.any(point < lower) or np.any(point > upper)
            for point in q_targets
        ):
            raise ValueError("RARS01 Cartesian waypoint is outside joint limits")

        velocity_limits = np.asarray(
            self._arm.position_velocity_limits_rad_s, dtype=np.float64
        )[:self._n]
        points, duration = waypoint_motion_samples(
            q_start, q_targets, minimum_duration_s, self._controller._dt, velocity_limits)

        return self._queue_rars_joint_trajectory(points, duration)

    ## @brief Return RARS01 to configured zero/home before motors are disabled.
    # @param minimum_duration_s Lower bound on generated motion duration in seconds.
    # @param timeout_s Maximum wait/age in seconds for this explicit operation.
    # @return True if qualification succeeds; False if an explicit rejection branch is reached.
    # @throws RuntimeError Raised with `'home_rars is only available for RARS01'`.
    # @throws ValueError Raised with `'timeout_s must be positive'`.
    def home_rars(self, minimum_duration_s: float, timeout_s: float) -> bool:
        """Return RARS01 to configured zero/home before motors are disabled."""
        if self._backend != "rars01":
            raise RuntimeError("home_rars is only available for RARS01")
        self._ensure_running()
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be positive")

        q_start = np.asarray(self._arm.get_state()[0][:self._n], dtype=np.float64)
        q_home = np.zeros(self._n, dtype=np.float64)
        duration = self._start_rars_joint_motion(q_start, q_home, minimum_duration_s)
        deadline = time.monotonic() + duration + timeout_s
        while time.monotonic() < deadline:
            q_now = self._arm.get_state()[0][:self._n]
            if np.max(np.abs(q_now - q_home)) <= 0.02:
                return True
            time.sleep(0.05)
        return False

    ## @brief Queue a limit-checked minimum-jerk RARS01 joint trajectory.
    # @param q_start Starting joint-angle configuration in radians.
    # @param q_end Ending joint-angle configuration in radians.
    # @param minimum_duration_s Lower bound on generated motion duration in seconds.
    # @return Result of `self._queue_rars_joint_trajectory(points, duration)` as float.
    # @throws ValueError Raised with `'minimum_duration_s must be positive'`.
    # @throws ValueError Raised with `'RARS01 joint target is outside joint limits'`.
    def _start_rars_joint_motion(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        minimum_duration_s: float,
    ) -> float:
        """Queue a limit-checked minimum-jerk RARS01 joint trajectory."""
        q_start = np.asarray(q_start, dtype=np.float64).reshape(self._n)
        q_end = np.asarray(q_end, dtype=np.float64).reshape(self._n)
        if minimum_duration_s <= 0.0:
            raise ValueError("minimum_duration_s must be positive")
        lower = self._model.lowerPositionLimit[:self._n]
        upper = self._model.upperPositionLimit[:self._n]
        if (not np.all(np.isfinite(q_end)) or np.any(q_end < lower) or np.any(q_end > upper)):
            raise ValueError("RARS01 joint target is outside joint limits")

        velocity_limits = np.asarray(
            self._arm.position_velocity_limits_rad_s, dtype=np.float64
        )[:self._n]
        points, duration = joint_motion_samples(
            q_start, q_end, minimum_duration_s, self._controller._dt, velocity_limits)

        return self._queue_rars_joint_trajectory(points, duration)

    ## @brief Atomically replace the controller's command stream with validated points.
    # @param points Ordered prevalidated arm joint-angle samples in radians to queue for streaming.
    # @param duration Requested motion duration in seconds.
    # @return `duration` with declared type float.
    # @details Invokes `self._controller._stop_send.clear`, `self._controller._send_thread.start`
    #   on the owned/configured resources.
    # @throws ValueError Raised with `'RARS01 trajectory cannot be empty'`.
    def _queue_rars_joint_trajectory(
        self, points: list[np.ndarray], duration: float
    ) -> float:
        """Atomically replace the controller's command stream with validated points."""
        if not points:
            raise ValueError("RARS01 trajectory cannot be empty")
        # The generic controller owns command streaming; replace only its
        # precomputed point list after every point has passed our limit check.
        self._controller._stop_send.set()
        if self._controller._send_thread is not None:
            self._controller._send_thread.join(timeout=5.0)
        self._controller._traj = points
        self._controller._moving = True
        self._controller._stop_send.clear()
        self._controller._send_thread = threading.Thread(
            target=self._controller._send_loop, args=(duration,), daemon=True,
        )
        self._controller._send_thread.start()
        return duration

    ## @brief Stream one motor-7 MIT target while retaining arm command ownership.
    # @param pos Requested motor/joint position in the selected control coordinates.
    # @param vel Requested motor/joint angular velocity in radians per second.
    # @param kp Position gain used by MIT control.
    # @param kd Velocity gain used by MIT control.
    # @param tau Feed-forward motor/joint torque in N m, using this driver coordinate convention.
    def _send_gripper_mit(
        self,
        pos: float,
        vel: float = 0.0,
        kp: float = 0.0,
        kd: float = 0.0,
        tau: float = 0.0,
    ) -> None:
        pos_cmd = float(np.clip(pos, self._open_lo, self._open_hi))
        tau_cmd = float(np.clip(tau, -self._tau_max, self._tau_max))
        self._gripper_group.send_mit(
            np.array([pos_cmd], dtype=np.float64),
            vel=np.array([vel], dtype=np.float64),
            kp=np.array([kp], dtype=np.float64),
            kd=np.array([kd], dtype=np.float64),
            tau=np.array([tau_cmd], dtype=np.float64),
        )

    ## @brief Initialize hold targets from current measured arm positions.
    def _prime_arm_target(self) -> None:
        q_now = self._arm.get_state()[0][: self._n]
        self._controller._q_target[:] = q_now
        self._controller._qd_target[:] = 0.0

    ## @brief Require a usable measured gripper state before commanding a new target.
    # @param timeout Maximum wait for this operation in seconds.
    # @details Updates stored `_target_pos`, `_contact_pos`, `_state`, `_position_reached`,
    #   `_grasp_result`.
    def _prime_gripper_state(self, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._gripper_group._request_feedback()
            state = self._read_gripper_state_cached()
            if state is not None:
                with self._state_lock:
                    self._target_pos = state[0]
                    self._contact_pos = state[0]
                    self._state = self._STATE_IDLE
                    self._position_reached = True
                    self._grasp_result = None
                return
            time.sleep(0.02)

    ## @brief Read cached motor-7 measurements without claiming a new sample.
    # @return Depending on the accepted/rejected branch: `self._last_gripper_state`.
    # @details Updates stored `_last_gripper_state`.
    def _read_gripper_state_cached(self) -> Optional[tuple[float, float, float]]:
        if self._gripper_motor is None:
            return self._last_gripper_state
        st = self._gripper_motor.get_state()
        if st is None:
            return self._last_gripper_state
        self._last_gripper_state = (float(st.pos), float(st.vel), float(st.torq))
        return self._last_gripper_state

    ## @brief Wait within the explicit deadline for a usable gripper feedback sample.
    # @param timeout Maximum wait for this operation in seconds.
    # @return `state` with declared type tuple[float, float, float].
    # @throws RuntimeError Raised with `'Gripper feedback is not ready'`.
    def _wait_gripper_state(self, timeout: float = 1.0) -> tuple[float, float, float]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self._read_gripper_state_cached()
            if state is not None:
                return state
            time.sleep(0.02)
        raise RuntimeError("Gripper feedback is not ready")

    ## @brief Expose the current measured motor-7 state and health information.
    # @return `state` with declared type tuple[float, float, float].
    # @throws RuntimeError Raised with `'Gripper feedback is not ready'`.
    def get_gripper_state(self) -> tuple[float, float, float]:
        state = self._read_gripper_state_cached()
        if state is None:
            raise RuntimeError("Gripper feedback is not ready")
        return state

    ## @brief Return the absolute motor target for an inner-jaw width.
    # @param distance_m Requested geometric separation in metres.
    # @return Depending on the accepted/rejected branch: `target`, `self._closed_position + d /
    #   self.MAX_DISTANCE_M * self._angle_open`.
    # @throws RuntimeError Raised with `f'Gripper target {target:+.4f} rad is outside motor 7
    #   limits [{float(lower[6]):+.4f}, {float(upper[6]):+.4f}]. Check closed_position_rad and
    #   counterclockwise.'`.
    def motor_position_for_width(self, distance_m: float) -> float:
        """Return the absolute motor target for an inner-jaw width."""
        d = float(np.clip(distance_m, 0.0, self.MAX_DISTANCE_M))
        if self._backend == "rars01":
            relative_angle = self._gripper_geometry.motor_angle_for_width(d)
            target = self._closed_position + self._open_sign * relative_angle
            lower = getattr(self._arm, "_joint_lower", None)
            upper = getattr(self._arm, "_joint_upper", None)
            if lower is not None and upper is not None:
                if target < float(lower[6]) or target > float(upper[6]):
                    raise RuntimeError(
                        f"Gripper target {target:+.4f} rad is outside motor 7 limits "
                        f"[{float(lower[6]):+.4f}, {float(upper[6]):+.4f}]. "
                        "Check closed_position_rad and counterclockwise."
                    )
            return target
        return self._closed_position + (d / self.MAX_DISTANCE_M) * self._angle_open

    ## @brief Return grasp-center -> TCP transform for the current gripper.
    # @param width_m Requested/modelled inner-jaw opening in metres.
    # @return Depending on the accepted/rejected branch: `T`,
    #   `self._gripper_geometry.solve_opening(width_m).T_grasp_End_link`.
    def grasp_tcp_transform(self, width_m: float) -> np.ndarray:
        """Return grasp-center -> TCP transform for the current gripper."""
        T = np.eye(4, dtype=np.float64)
        if self._backend != "rars01":
            return T
        return self._gripper_geometry.solve_opening(width_m).T_grasp_End_link

    ## @brief Lowest modeled inner jaw point in base coordinates.
    # @param tcp_pose Base-frame TCP pose as XYZ metres followed by RPY radians.
    # @param width_m Requested/modelled inner-jaw opening in metres.
    # @param include_max_open Whether collision geometry must also cover the gripper's maximum
    #   configured opening.
    # @return Depending on the accepted/rejected branch: `float(...)`, `min(...)`.
    def minimum_jaw_height(self, tcp_pose: tuple[float, ...], width_m: float,
                           include_max_open: bool = True) -> float:
        """Lowest modeled inner jaw point in base coordinates."""
        if self._backend != "rars01":
            return float(tcp_pose[2])
        from utils.transforms import pose6d_to_mat4

        points = self._gripper_geometry.jaw_collision_points(width_m, include_max_open)
        T = pose6d_to_mat4(*tcp_pose)
        return min(float((T @ np.r_[point, 1.0])[2]) for point in points)

    ## @brief Set the guarded gripper target consumed by the owned cyclic sender.
    # @param target Target value/pose in the frame and model order declared by this operation.
    # @details Updates stored `_target_pos`, `_state`, `_position_reached`, `_grasp_result`.
    def _set_position_target(self, target: float) -> None:
        with self._state_lock:
            self._target_pos = float(target)
            self._state = self._STATE_POSITION
            self._position_reached = False
            self._grasp_result = None

    ## @brief Wait for the requested feedback predicate while preserving health checks and timeout.
    # @param predicate Completion predicate evaluated while the existing health/deadline guards
    #   remain active.
    # @param timeout Maximum wait for this operation in seconds.
    # @return Depending on the accepted/rejected branch: `True`, `predicate(...)`.
    def _wait_until(self, predicate, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    ## @brief Evaluate measured gripper position completion against the current target.
    # @return The stored `_position_reached` value.
    def _position_done(self) -> bool:
        with self._state_lock:
            return self._position_reached

    ## @brief Evaluate measured torque/position evidence for the current gripper action.
    # @return Boolean result of `self._grasp_result is not None`.
    def _grasp_done(self) -> bool:
        with self._state_lock:
            return self._grasp_result is not None

    ## @brief Advance one measured gripper-control update without taking arm-loop ownership.
    # @param dt Control/update interval in seconds.
    # @details Updates stored `_position_reached`, `_contact_pos`, `_target_pos`, `_state`,
    #   `_grasp_result`, `_hold_ramp_elapsed`.
    def gripper_tick(self, dt: float = 0.0) -> None:
        pos_vel_torq = self._read_gripper_state_cached()
        with self._state_lock:
            state = self._state
            target = self._target_pos
            command: Optional[tuple[float, float, float, float, float]] = None

            if state == self._STATE_POSITION:
                command = (target, 0.0, self._kp_move, self._kd_move, 0.0)
                if pos_vel_torq is not None and abs(pos_vel_torq[0] - target) < self._arrive_tol:
                    self._position_reached = True

            elif state == self._STATE_CLOSING:
                command = (self._closed_position, 0.0, 0.0, self._kd_close, self._close_torque)
                if pos_vel_torq is not None:
                    pos, vel, _ = pos_vel_torq
                    self._contact_pos = pos
                    moved = abs(pos - self._start_pos) >= self._startup_dist
                    at_hard_stop = (
                        self._open_sign * (pos - self._closed_position) < self._hard_stop_offset
                    )
                    if moved and at_hard_stop:
                        self._target_pos = self._closed_position
                        self._state = self._STATE_POSITION
                        self._position_reached = False
                        self._grasp_result = False
                        command = (
                            self._closed_position, 0.0, self._kp_move, self._kd_move, 0.0
                        )
                    elif moved and abs(vel) < self._stall_vel:
                        self._target_pos = pos
                        self._state = self._STATE_HOLDING
                        self._hold_ramp_elapsed = 0.0
                        self._grasp_result = True
                        if self._hold_ramp_s <= 0.0:
                            # Same contact-to-hold transition as the original driver.
                            command = (pos, 0.0, self._kp_hold, self._kd_hold, self._hold_torque)
                        else:
                            command = (pos, 0.0, 0.0, self._kd_close, self._close_torque)

            elif state == self._STATE_HOLDING:
                self._hold_ramp_elapsed += max(0.0, float(dt))
                alpha = (
                    1.0
                    if self._hold_ramp_s <= 0.0
                    else min(1.0, self._hold_ramp_elapsed / self._hold_ramp_s)
                )
                kp = alpha * self._kp_hold
                kd = self._kd_close + alpha * (self._kd_hold - self._kd_close)
                tau = self._close_torque + alpha * (self._hold_torque - self._close_torque)
                command = (self._target_pos, 0.0, kp, kd, tau)

        if command is not None:
            pos, vel, kp, kd, tau = command
            self._send_gripper_mit(pos, vel=vel, kp=kp, kd=kd, tau=tau)

    ## @brief Request an explicit jaw opening and wait for guarded measured completion.
    # @param distance_m Requested geometric separation in metres.
    # @param timeout Maximum wait for this operation in seconds.
    def open_gripper(self, distance_m: Optional[float] = None, timeout: float = 3.0) -> None:
        self._ensure_running()
        if distance_m is None:
            distance_m = self.MAX_DISTANCE_M
        raw_target = self.motor_position_for_width(distance_m)
        target = float(np.clip(raw_target, self._open_lo, self._open_hi))

        self._set_position_target(target)
        self._wait_until(self._position_done, timeout)

    ## @brief Close the gripper under configured force/torque and feedback deadline guards.
    # @param force Requested gripper effort according to the configured driver effort/torque
    #   contract.
    # @param timeout Maximum wait for this operation in seconds.
    # @return Result of `bool(self._grasp_result)` as bool.
    # @details Updates stored `_start_pos`, `_contact_pos`, `_target_pos`, `_hold_torque`,
    #   `_state`, `_position_reached`.
    def grasp(self, force: Optional[float] = None, timeout: float = 5.0) -> bool:
        self._ensure_running()
        start_pos, _, _ = self._wait_gripper_state()
        hold_torque = self._close_sign * float(
            np.clip(abs(force if force is not None else self._default_force), 0.05, self._tau_max)
        )
        with self._state_lock:
            self._start_pos = start_pos
            self._contact_pos = start_pos
            self._target_pos = self._closed_position
            self._hold_torque = hold_torque
            self._state = self._STATE_CLOSING
            self._position_reached = False
            self._grasp_result = None

        if not self._wait_until(self._grasp_done, timeout):
            with self._state_lock:
                if self._grasp_result is None:
                    self._target_pos = self._contact_pos
                    self._state = self._STATE_POSITION
                    self._position_reached = False
                    self._grasp_result = False

        with self._state_lock:
            return bool(self._grasp_result)

    ## @brief Open the held gripper through the bounded explicit release operation.
    # @param timeout Maximum wait for this operation in seconds.
    def release_gripper(self, timeout: float = 4.0) -> None:
        self._ensure_running()
        self.open_gripper(timeout=min(2.0, timeout))
        self._set_position_target(self._closed_position)
        self._wait_until(self._position_done, timeout)

    ## @brief Compute the current TCP pose from measured arm joints.
    # @return `T` with declared type np.ndarray.
    def get_tcp_pose(self) -> np.ndarray:
        q_arm = self._arm.get_state(request_feedback=False)[0][: self._n]
        q = self._pad_q_for_model(self._model, q_arm, self._n)
        pos, rot, _ = self._compute_fk(self._model, q, frame_name=self._end_frame_name)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = rot
        T[:3, 3] = pos
        return T

    ## @brief FK of fresh measured RARS01 arm joints; never includes the gripper.
    # @param refresh Whether to poll/update measured feedback before reading the cached snapshot.
    # @return Result of `EndLinkFeedback(joints, velocity, pose, sequence, age_s, valid)` as
    #   EndLinkFeedback.
    # @throws RuntimeError Raised with `'End_link feedback is only available for RARS01'`.
    # @throws RuntimeError Raised with `'RARS01 adapter does not expose feedback sequence'`.
    def get_end_link_feedback(self, refresh: bool = False) -> EndLinkFeedback:
        """FK of fresh measured RARS01 arm joints; never includes the gripper."""
        if self._backend != "rars01":
            raise RuntimeError("End_link feedback is only available for RARS01")
        snapshot = getattr(self._arm, "arm_feedback_snapshot", None)
        if snapshot is None:
            raise RuntimeError("RARS01 adapter does not expose feedback sequence")
        joints, velocity, sequence, age_s, valid = snapshot(refresh=refresh)
        if not np.all(np.isfinite(joints)) or not np.all(np.isfinite(velocity)):
            valid = False
        q = self._pad_q_for_model(self._model, joints, self._n)
        pos, rot, _ = self._compute_fk(self._model, q, frame_name=self._end_frame_name)
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rot
        pose[:3, 3] = pos
        return EndLinkFeedback(joints, velocity, pose, sequence, age_s, valid)
