## @file robot.py
# @brief Expose explicit SDK motor lifecycle, measured feedback and bounded motion streams.
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time

import numpy as np

from .contracts import Header, RobotState
from .config import resolve_path
from .trajectory import minimum_jerk_samples


## @brief Report the gripper's commanded/measured angles, measured torque and closing elapsed time.
@dataclass(frozen=True)
class GripperCloseResult:
    commanded_angle_rad: float
    measured_angle_rad: float
    measured_torque_nm: float
    elapsed_s: float


## @brief Own explicit SDK connection/commands and bounded feedback-qualified arm/gripper motions.
class RarsRobot:
    """Thin wrapper around the existing rars_arm_py hardware SDK."""

    ## @brief Load SDK configuration and prepare explicit serial, watchdog and measured-motion
    #   completion settings.
    # @param port Serial device path selected for the explicit SDK connection.
    # @param baud_rate Configured serial bit rate in baud.
    # @param feedback_timeout_s Feedback timeout s in seconds.
    # @param position_kp Seven per-motor proportional gains for configured position control.
    # @param position_kd Seven per-motor derivative gains for configured position control.
    # @param feedback_watchdog_enabled Whether the SDK enforces its configured feedback-staleness
    #   watchdog.
    # @param feedback_watchdog_timeout_ms Feedback watchdog timeout ms in milliseconds.
    # @param initial_feedback_grace_ms Initial feedback grace ms in milliseconds.
    # @param target_tolerance_rad Target tolerance rad in radians.
    # @param target_settle_timeout_s Target settle timeout s in seconds.
    # @param target_stable_samples Number of consecutive measured joint samples required inside
    #   target tolerance.
    # @throws RuntimeError Raised with `'rars_arm_py is not importable. Build ../rars_arm_sdk with
    #   -DRARS_ARM_BUILD_PYTHON=ON and add its build directory to PYTHONPATH.'`.
    # @throws ValueError Raised with `'SDK feedback watchdog timeouts must be positive'`.
    # @throws ValueError Raised with `'Motion completion tolerance, timeout and stable samples must
    #   be positive'`.
    def __init__(self, port: str, baud_rate: int, feedback_timeout_s: float = 2.0,
                 position_kp=None, position_kd=None, *,
                 feedback_watchdog_enabled: bool = True,
                 feedback_watchdog_timeout_ms: int = 1000,
                 initial_feedback_grace_ms: int = 1500,
                 target_tolerance_rad: float = 0.08,
                 target_settle_timeout_s: float = 1.5,
                 target_stable_samples: int = 3):
        try:
            import rars_arm_py as sdk
        except ImportError as exc:
            raise RuntimeError(
                "rars_arm_py is not importable. Build ../rars_arm_sdk with "
                "-DRARS_ARM_BUILD_PYTHON=ON and add its build directory to PYTHONPATH."
            ) from exc
        config = sdk.ArmConfiguration()
        config.port_name = port
        config.baud_rate = int(baud_rate)
        config.feedback_watchdog_enabled = bool(feedback_watchdog_enabled)
        config.feedback_timeout_ms = int(feedback_watchdog_timeout_ms)
        config.initial_feedback_grace_ms = int(initial_feedback_grace_ms)
        if config.feedback_timeout_ms <= 0 or config.initial_feedback_grace_ms <= 0:
            raise ValueError("SDK feedback watchdog timeouts must be positive")
        if position_kp is not None:
            config.default_kp = _motor_values(position_kp, "robot.control.position_kp")
        if position_kd is not None:
            config.default_kd = _motor_values(position_kd, "robot.control.position_kd")
        self.sdk = sdk
        self.arm = sdk.RarsArm(config)
        self.feedback_timeout_s = float(feedback_timeout_s)
        self.target_tolerance_rad = float(target_tolerance_rad)
        self.target_settle_timeout_s = float(target_settle_timeout_s)
        self.target_stable_samples = int(target_stable_samples)
        if (self.target_tolerance_rad <= 0 or self.target_settle_timeout_s <= 0
                or self.target_stable_samples < 1):
            raise ValueError("Motion completion tolerance, timeout and stable samples must be positive")
        self._cleanup_return = None
        self._last_command = None

    ## @brief Create the configured SDK instance and start feedback reception explicitly.
    # @details Invokes `self.arm.connect` on the owned/configured resources.
    # @throws RuntimeError Raised with `self.arm.last_error`.
    def connect(self) -> None:
        if not self.arm.connect():
            raise RuntimeError(self.arm.last_error)

    ## @brief Explicitly enable every motor. Never called implicitly.
    # @details Invokes `self.arm.enable` on the owned/configured resources.
    # @throws RuntimeError Raised with `self.arm.last_error`.
    def enable(self) -> None:
        """Explicitly enable every motor. Never called implicitly."""
        if not self.arm.enable():
            raise RuntimeError(self.arm.last_error)

    ## @brief Request motor disable through the current SDK connection.
    # @details Invokes `self.arm.disable` on the owned/configured resources.
    # @throws RuntimeError Raised with `self.arm.last_error`.
    def disable(self) -> None:
        if self.arm.is_enabled() and not self.arm.disable():
            raise RuntimeError(self.arm.last_error)

    ## @brief Read six measured arm joints separately from the gripper motor.
    # @return Result of `self.read_state(request_position=self._last_command).position.copy()` as
    #   np.ndarray.
    def current_joints(self) -> np.ndarray:
        return self.read_state(request_position=self._last_command).position.copy()

    ## @brief Read the six-arm-joint mechanical bounds selected by this driver.
    # @return Tuple containing `np.asarray(lower)`, `np.asarray(upper)`.
    def arm_joint_limits(self) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = [], []
        configuration = self.arm.configuration
        for index in range(6):
            motor = configuration.motor(index)
            lower.append(float(motor.joint_position_min))
            upper.append(float(motor.joint_position_max))
        return np.asarray(lower), np.asarray(upper)

    ## @brief Read configured arm position/velocity hold gains.
    # @return Tuple containing `np.asarray(configuration.default_kp, dtype=np.float64)`,
    #   `np.asarray(configuration.default_kd, dtype=np.float64)`.
    def position_gains(self) -> tuple[np.ndarray, np.ndarray]:
        configuration = self.arm.configuration
        return (
            np.asarray(configuration.default_kp, dtype=np.float64),
            np.asarray(configuration.default_kd, dtype=np.float64),
        )

    ## @brief Stream a smooth six-joint target while preserving gripper position.
    # @param target Target value/pose in the frame and model order declared by this operation.
    # @param duration_s Requested trajectory or measurement duration in seconds.
    # @param rate_hz Requested update frequency in hertz.
    # @param max_joint_step_rad Maximum admitted change between adjacent joint samples in radians.
    # @return Result of `self._settle_joint_target(target_all, target_arm,
    #   rate_hz).position.copy()` as np.ndarray.
    # @details Updates stored `_last_command`.
    # @throws RuntimeError Raised with `'Cannot move while motors are disabled'`.
    # @throws ValueError Raised with `'Expected six arm joint targets'`.
    def move_joints(self, target, *, duration_s: float, rate_hz: float = 50.0,
                    max_joint_step_rad: float = 0.025) -> np.ndarray:
        """Stream a smooth six-joint target while preserving gripper position."""
        if not self.arm.is_enabled():
            raise RuntimeError("Cannot move while motors are disabled")
        state = self.read_state(request_position=self._last_command)
        start = state.position.copy()
        # When an object prevents the gripper from reaching its force-producing
        # target, preserve that commanded target instead of the measured angle.
        if self._last_command is not None:
            start[6] = self._last_command[6]
        target_arm = np.asarray(target, dtype=np.float64).reshape(-1)
        if target_arm.size != 6:
            raise ValueError("Expected six arm joint targets")
        target_all = start.copy()
        target_all[:6] = target_arm
        samples = minimum_jerk_samples(
            start, target_all, duration_s, rate_hz, max_joint_step_rad
        )
        period = 1.0 / float(rate_hz)
        next_tick = time.monotonic()
        for sample in samples:
            if not self.arm.send_position_targets(sample.tolist()):
                raise self._command_error("Arm trajectory command failed")
            self._last_command = sample.copy()
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        return self._settle_joint_target(target_all, target_arm, rate_hz).position.copy()

    ## @brief Execute an already planned continuous six-joint trajectory.
    # @param arm_points Prevalidated arm joint-angle samples in radians streamed in their original
    #   order.
    # @param duration_s Requested trajectory or measurement duration in seconds.
    # @param max_joint_step_rad Maximum admitted change between adjacent joint samples in radians.
    # @return Result of `self._settle_joint_target(target_all, points[-1],
    #   rate_hz).position.copy()` as np.ndarray.
    # @details Updates stored `_last_command`.
    # @throws RuntimeError Raised with `'Cannot move while motors are disabled'`.
    # @throws ValueError Raised with `'Expected at least two six-joint trajectory points'`.
    # @throws ValueError Raised with `'Trajectory duration and maximum joint step must be
    #   positive'`.
    # @throws RuntimeError Raised with `f'Precomputed trajectory step {largest_step:.4f} rad
    #   exceeds {max_joint_step_rad:.4f} rad'`.
    def follow_joint_trajectory(self, arm_points, *, duration_s: float,
                                max_joint_step_rad: float = 0.02) -> np.ndarray:
        """Execute an already planned continuous six-joint trajectory."""
        if not self.arm.is_enabled():
            raise RuntimeError("Cannot move while motors are disabled")
        points = np.asarray(arm_points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 6 or len(points) < 2:
            raise ValueError("Expected at least two six-joint trajectory points")
        if duration_s <= 0 or max_joint_step_rad <= 0:
            raise ValueError("Trajectory duration and maximum joint step must be positive")
        state = self.read_state(request_position=self._last_command)
        gripper = (float(self._last_command[6]) if self._last_command is not None
                   else float(state.position[6]))
        # Validate continuity against the last commanded endpoint, not against
        # lagging feedback. The latter may legally be inside the wider settling
        # tolerance and would otherwise create a false branch-jump failure
        # between two geometrically continuous Cartesian segments.
        command_start = (self._last_command[:6] if self._last_command is not None
                         else state.position[:6])
        all_arm = np.vstack((command_start, points))
        largest_step = float(np.max(np.abs(np.diff(all_arm, axis=0))))
        if largest_step > float(max_joint_step_rad) + 1e-9:
            raise RuntimeError(
                f"Precomputed trajectory step {largest_step:.4f} rad exceeds "
                f"{max_joint_step_rad:.4f} rad"
            )
        period = float(duration_s) / len(points)
        next_tick = time.monotonic()
        target_all = np.empty(7, dtype=np.float64)
        target_all[6] = gripper
        for point in points:
            target_all[:6] = point
            if not self.arm.send_position_targets(target_all.tolist()):
                raise self._command_error("Cartesian trajectory command failed")
            self._last_command = target_all.copy()
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        rate_hz = len(points) / float(duration_s)
        return self._settle_joint_target(target_all, points[-1], rate_hz).position.copy()

    ## @brief Hold the endpoint until several fresh feedback samples are in tolerance.
    # @param target_all Full seven-motor target positions in radians used for measured completion
    #   checks.
    # @param target_arm Six-arm-joint target positions in radians, excluding independent gripper
    #   ownership.
    # @param rate_hz Requested update frequency in hertz.
    # @return `last_state` with declared type RobotState.
    # @details Updates stored `_last_command`.
    # @throws RuntimeError Raised with `f'Joint target settling received no complete feedback for
    #   {self.target_settle_timeout_s:.2f}s'`.
    # @throws RuntimeError Raised with `f'Joint target did not settle within
    #   {self.target_settle_timeout_s:.2f}s; joint{worst + 1} error={errors[worst]:+.3f} rad
    #   ({np.rad2deg(errors[worst]):+.2f} deg), per_joint_rad={np.round(errors, 4).tolist()},
    #   tolerance={self.target_tolerance_rad:.3f} rad'`.
    def _settle_joint_target(self, target_all: np.ndarray, target_arm: np.ndarray,
                             rate_hz: float) -> RobotState:
        """Hold the endpoint until several fresh feedback samples are in tolerance."""
        deadline = time.monotonic() + self.target_settle_timeout_s
        period = 1.0 / float(rate_hz)
        stable = 0
        last_state = None
        while time.monotonic() < deadline:
            if not self.arm.send_position_targets(target_all.tolist()):
                raise self._command_error("Final joint hold command failed")
            self._last_command = target_all.copy()
            raw = self.arm.try_read_joint_state()
            if raw is not None and all(raw.valid[:6]):
                last_state = _robot_state(raw)
                error = np.abs(last_state.position[:6] - target_arm)
                stable = stable + 1 if float(np.max(error)) <= self.target_tolerance_rad else 0
                if stable >= self.target_stable_samples:
                    return last_state
            time.sleep(period)
        if last_state is None:
            raise RuntimeError(
                f"Joint target settling received no complete feedback for "
                f"{self.target_settle_timeout_s:.2f}s"
            )
        errors = last_state.position[:6] - target_arm
        worst = int(np.argmax(np.abs(errors)))
        raise RuntimeError(
            f"Joint target did not settle within {self.target_settle_timeout_s:.2f}s; "
            f"joint{worst + 1} error={errors[worst]:+.3f} rad "
            f"({np.rad2deg(errors[worst]):+.2f} deg), per_joint_rad="
            f"{np.round(errors, 4).tolist()}, tolerance={self.target_tolerance_rad:.3f} rad"
        )

    ## @brief Close motor 7 slowly and stop at an absolute feedback torque limit.
    # @param torque_limit_nm Absolute measured motor-torque threshold in N m.
    # @param kp Position gain used by MIT control.
    # @param kd Velocity gain used by MIT control.
    # @param close_rate_rad_s Positive angular closing-command rate in radians per second.
    # @param minimum_angle_rad Minimum angle rad in radians.
    # @param timeout_s Maximum wait/age in seconds for this explicit operation.
    # @param stable_samples Number of consecutive qualified measured samples required for
    #   contact/completion.
    # @param rate_hz Requested update frequency in hertz.
    # @return Result of `GripperCloseResult(commanded_angle_rad=float(command[6]),
    #   measured_angle_rad=float(state.position[6]), measured_torque_nm=torque,
    #   elapsed_s=time.monotonic() - started)` as GripperCloseResult.
    # @details Updates stored `_last_command`.
    # @details Invokes `send` on the owned/configured resources.
    # @throws RuntimeError Raised with `'Cannot close gripper while motors are disabled'`.
    # @throws ValueError Raised with `'Gripper torque, rate, timeout and command rate must be
    #   positive'`.
    # @throws ValueError Raised with `'stable_samples must be at least one'`.
    # @throws ValueError Raised with `'Gripper minimum angle is outside SDK joint limits'`.
    # @throws ValueError Raised with `'Gripper torque limit exceeds the SDK joint torque limit'`.
    # @throws RuntimeError Raised with `'No feedback while closing gripper'`.
    # @throws RuntimeError Raised with `f'Gripper reached minimum angle {minimum:.4f} rad without
    #   reaching {torque_limit_nm:.3f} Nm (last={torque:.3f} Nm)'`.
    # @throws RuntimeError Raised with `f'Gripper close timeout after {timeout_s:.1f}s before
    #   reaching {torque_limit_nm:.3f} Nm'`.
    def close_gripper_until_torque(
        self, *, torque_limit_nm: float, kp: float, kd: float,
        close_rate_rad_s: float, minimum_angle_rad: float,
        timeout_s: float, stable_samples: int = 2, rate_hz: float = 50.0,
    ) -> GripperCloseResult:
        """Close motor 7 slowly and stop at an absolute feedback torque limit."""
        if not self.arm.is_enabled():
            raise RuntimeError("Cannot close gripper while motors are disabled")
        if torque_limit_nm <= 0 or close_rate_rad_s <= 0 or timeout_s <= 0 or rate_hz <= 0:
            raise ValueError("Gripper torque, rate, timeout and command rate must be positive")
        if stable_samples < 1:
            raise ValueError("stable_samples must be at least one")
        motor = self.arm.configuration.motor(6)
        minimum = float(minimum_angle_rad)
        if minimum < float(motor.joint_position_min) or minimum > float(motor.joint_position_max):
            raise ValueError("Gripper minimum angle is outside SDK joint limits")
        if torque_limit_nm > float(motor.joint_torque_max):
            raise ValueError("Gripper torque limit exceeds the SDK joint torque limit")

        initial = self.read_state(request_position=self._last_command)
        command = initial.position.copy()
        if self._last_command is not None:
            command[:6] = self._last_command[:6]
            command[6] = self._last_command[6]
        gains_kp, gains_kd = self.position_gains()
        gains_kp[6], gains_kd[6] = float(kp), float(kd)
        zeros = np.zeros(7, dtype=np.float64)
        period = 1.0 / float(rate_hz)
        started = time.monotonic()
        last_feedback = started
        consecutive = 0

        while time.monotonic() - started < float(timeout_s):
            command[6] = max(minimum, command[6] - float(close_rate_rad_s) * period)
            send = getattr(self.arm, "send_configured", self.arm.send_mit)
            if not send(command.tolist(), zeros.tolist(), gains_kp.tolist(),
                        gains_kd.tolist(), zeros.tolist()):
                raise self._command_error("Gripper MIT command failed")
            self._last_command = command.copy()
            time.sleep(period)
            raw = self.arm.try_read_joint_state()
            if raw is None:
                if time.monotonic() - last_feedback > self.feedback_timeout_s:
                    raise RuntimeError("No feedback while closing gripper")
                continue
            if not all(raw.valid):
                continue
            last_feedback = time.monotonic()
            state = _robot_state(raw)
            torque = abs(float(state.effort[6]))
            consecutive = consecutive + 1 if torque >= float(torque_limit_nm) else 0
            if consecutive >= int(stable_samples):
                return GripperCloseResult(
                    commanded_angle_rad=float(command[6]),
                    measured_angle_rad=float(state.position[6]),
                    measured_torque_nm=torque,
                    elapsed_s=time.monotonic() - started,
                )
            if command[6] <= minimum + 1e-9:
                raise RuntimeError(
                    f"Gripper reached minimum angle {minimum:.4f} rad without reaching "
                    f"{torque_limit_nm:.3f} Nm (last={torque:.3f} Nm)"
                )
        raise RuntimeError(
            f"Gripper close timeout after {timeout_s:.1f}s before reaching {torque_limit_nm:.3f} Nm"
        )

    ## @brief Move only motor 7 while holding the six measured arm joints.
    # @param target_angle_rad Target angle rad in radians.
    # @param duration_s Requested trajectory or measurement duration in seconds.
    # @param rate_hz Requested update frequency in hertz.
    # @param max_step_rad Max step rad in radians.
    # @return Result of `final_state.position.copy()` as np.ndarray.
    # @details Updates stored `_last_command`.
    # @throws RuntimeError Raised with `'Cannot move gripper while motors are disabled'`.
    # @throws ValueError Raised with `'Gripper target is outside SDK joint limits'`.
    # @throws RuntimeError Raised with `f'Gripper target was not reached; error={error:.3f} rad'`.
    def move_gripper(self, target_angle_rad: float, *, duration_s: float,
                     rate_hz: float = 50.0, max_step_rad: float = 0.01) -> np.ndarray:
        """Move only motor 7 while holding the six measured arm joints."""
        if not self.arm.is_enabled():
            raise RuntimeError("Cannot move gripper while motors are disabled")
        motor = self.arm.configuration.motor(6)
        target = float(target_angle_rad)
        if target < float(motor.joint_position_min) or target > float(motor.joint_position_max):
            raise ValueError("Gripper target is outside SDK joint limits")
        state = self.read_state(request_position=self._last_command)
        start = state.position.copy()
        if self._last_command is not None:
            start[:6] = self._last_command[:6]
        target_all = start.copy()
        target_all[6] = target
        samples = minimum_jerk_samples(start, target_all, duration_s, rate_hz, max_step_rad)
        period = 1.0 / float(rate_hz)
        next_tick = time.monotonic()
        for sample in samples:
            if not self.arm.send_position_targets(sample.tolist()):
                raise self._command_error("Gripper position command failed")
            self._last_command = sample.copy()
            next_tick += period
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        final_state = self.read_state(request_position=target_all)
        error = abs(float(final_state.position[6]) - target)
        if error > 0.08:
            raise RuntimeError(f"Gripper target was not reached; error={error:.3f} rad")
        return final_state.position.copy()

    ## @brief Send the explicit seven-motor hold target through the guarded SDK path.
    # @param positions Motor/joint position targets in the configured driver order.
    # @details Updates stored `_last_command`.
    # @throws ValueError Raised with `'Expected all seven motor positions for hold'`.
    def hold_positions(self, positions) -> None:
        values = np.asarray(positions, dtype=np.float64).reshape(-1)
        if values.size != 7:
            raise ValueError("Expected all seven motor positions for hold")
        if not self.arm.send_position_targets(values.tolist()):
            raise self._command_error("Position hold command failed")
        self._last_command = values.copy()

    ## @brief Attach SDK communication counters to a failed command.
    # @param context ROS launch context used to resolve declared launch substitutions.
    # @return Result of `RuntimeError(message)` as RuntimeError.
    def _command_error(self, context: str) -> RuntimeError:
        """Attach SDK communication counters to a failed command."""
        message = f"{context}: {self.arm.last_error}"
        try:
            status = self.arm.communication_status()
            message += (
                f" (connected={status.connected}, enabled={status.enabled}, "
                f"watchdog_tripped={status.watchdog_tripped}, "
                f"feedback_age_ms={status.feedback_age_ms}, "
                f"valid_frames={status.valid_frames}, invalid_frames={status.invalid_frames}, "
                f"read_timeouts={status.read_timeouts}, read_errors={status.read_errors})"
            )
        except Exception:
            pass
        return RuntimeError(message)

    ## @brief Keep a stationary arm commanded while camera/CUDA work blocks.
    # @param positions Motor/joint position targets in the configured driver order.
    # @param rate_hz Requested update frequency in hertz.
    # @return Generator yielding `check`.
    # @details Invokes `thread.start` on the owned/configured resources.
    # @throws ValueError Raised with `'Expected all seven motor positions for continuous hold'`.
    # @throws ValueError Raised with `'Continuous hold rate must be positive'`.
    @contextmanager
    def continuous_hold(self, positions, *, rate_hz: float = 50.0):
        """Keep a stationary arm commanded while camera/CUDA work blocks."""
        values = np.asarray(positions, dtype=np.float64).reshape(-1)
        if values.size != 7:
            raise ValueError("Expected all seven motor positions for continuous hold")
        if rate_hz <= 0:
            raise ValueError("Continuous hold rate must be positive")
        stop = threading.Event()
        failure: list[Exception] = []

        ## @brief Execute the explicitly configured worker/tool loop.
        def run() -> None:
            period = 1.0 / float(rate_hz)
            while not stop.is_set():
                started = time.monotonic()
                try:
                    self.hold_positions(values)
                    # During CUDA inference this is the only thread touching the
                    # robot. Consume the latest feedback as part of the same
                    # command cycle, matching the SDK's intended write/read use.
                    self.arm.try_read_joint_state()
                except Exception as exc:
                    failure.append(exc)
                    stop.set()
                    return
                stop.wait(max(0.0, period - (time.monotonic() - started)))

        thread = threading.Thread(target=run, name="rars01-position-hold", daemon=True)
        thread.start()

        ## @brief Propagate the original exception raised by the background continuous position-hold
        #   loop.
        # @throws RuntimeError Raised with `f'Continuous position hold failed: {failure[0]}'`.
        def check() -> None:
            if failure:
                raise RuntimeError(f"Continuous position hold failed: {failure[0]}") from failure[0]

        try:
            yield check
            check()
        finally:
            stop.set()
            thread.join(timeout=max(1.0, 2.0 / float(rate_hz)))

    ## @brief Register a best-effort via->home return executed before disable().
    # @param home Configured arm HOME joint target in radians.
    # @param via Validated intermediate arm joint target in radians before HOME.
    # @param via_duration_s Via duration s in seconds.
    # @param home_duration_s Home duration s in seconds.
    # @param rate_hz Requested update frequency in hertz.
    # @param max_joint_step_rad Maximum admitted change between adjacent joint samples in radians.
    def set_cleanup_return(self, *, home, via, via_duration_s: float,
                           home_duration_s: float, rate_hz: float,
                           max_joint_step_rad: float) -> None:
        """Register a best-effort via->home return executed before disable()."""
        self.set_cleanup_route(
            waypoints=(via, home),
            durations_s=(via_duration_s, home_duration_s),
            rate_hz=rate_hz,
            max_joint_step_rad=max_joint_step_rad,
        )

    ## @brief Replace the best-effort route followed before the motors are disabled.
    # @param waypoints Ordered prevalidated joint-angle waypoints in radians.
    # @param durations_s Per-segment trajectory durations in seconds.
    # @param rate_hz Requested update frequency in hertz.
    # @param max_joint_step_rad Maximum admitted change between adjacent joint samples in radians.
    # @details Updates stored `_cleanup_return`.
    # @throws ValueError Raised with `'Cleanup waypoints and durations must have equal length'`.
    # @throws ValueError Raised with `'Cleanup durations must be positive'`.
    def set_cleanup_route(self, *, waypoints, durations_s, rate_hz: float,
                          max_joint_step_rad: float) -> None:
        """Replace the best-effort route followed before the motors are disabled."""
        route = tuple(np.asarray(point, dtype=np.float64).reshape(6) for point in waypoints)
        durations = tuple(float(value) for value in durations_s)
        if len(route) != len(durations):
            raise ValueError("Cleanup waypoints and durations must have equal length")
        if any(value <= 0 for value in durations):
            raise ValueError("Cleanup durations must be positive")
        self._cleanup_return = {
            "waypoints": route,
            "durations_s": durations,
            "rate_hz": float(rate_hz),
            "max_joint_step_rad": float(max_joint_step_rad),
        }

    ## @brief Clear cleanup only after an explicit successful home motion.
    # @details Updates stored `_cleanup_return`.
    def clear_cleanup_route(self) -> None:
        """Clear cleanup only after an explicit successful home motion."""
        self._cleanup_return = None

    ## @brief Read measured joint state while enforcing configured feedback and motor-health checks.
    # @param request_position Whether to request measured position feedback before returning robot
    #   state.
    # @return Result of `_robot_state(state)` as RobotState.
    # @details Updates stored `_last_command`.
    # @throws RuntimeError Raised with `'Motor feedback is unavailable while RARS01 motors are
    #   disabled. Call enable() explicitly only after making the robot safe.'`.
    # @throws ValueError Raised with `'Feedback request position must contain seven values'`.
    # @throws RuntimeError Raised with `f'Failed while requesting joint feedback:
    #   {self.arm.last_error}'`.
    # @throws RuntimeError Raised with `f'No valid feedback from all six arm joints ({details})'`.
    def read_state(self, request_position=None) -> RobotState:
        if not self.arm.is_enabled():
            raise RuntimeError(
                "Motor feedback is unavailable while RARS01 motors are disabled. "
                "Call enable() explicitly only after making the robot safe."
            )
        request = None
        if request_position is not None:
            request = np.asarray(request_position, dtype=np.float64).reshape(-1)
            if request.size != 7:
                raise ValueError("Feedback request position must contain seven values")
        deadline = time.monotonic() + self.feedback_timeout_s
        next_request = 0.0
        last_invalid = None
        while time.monotonic() < deadline:
            now = time.monotonic()
            if request is not None and now >= next_request:
                if not self.arm.send_position_targets(request.tolist()):
                    raise RuntimeError(
                        f"Failed while requesting joint feedback: {self.arm.last_error}"
                    )
                self._last_command = request.copy()
                next_request = now + 0.02
            state = self.arm.try_read_joint_state()
            if state is not None and all(state.valid[:6]):
                return _robot_state(state)
            if state is not None:
                last_invalid = state
            time.sleep(0.01)
        status = self.arm.communication_status()
        details = (
            f"connected={status.connected}, enabled={status.enabled}, "
            f"watchdog_tripped={status.watchdog_tripped}, "
            f"feedback_age_ms={status.feedback_age_ms}, valid_frames={status.valid_frames}, "
            f"invalid_frames={status.invalid_frames}, read_timeouts={status.read_timeouts}, "
            f"read_errors={status.read_errors}"
        )
        if last_invalid is not None:
            details += (
                f", motor_ids={list(last_invalid.motor_id)}, "
                f"valid={list(last_invalid.valid)}, errors={list(last_invalid.error)}"
            )
        raise RuntimeError(f"No valid feedback from all six arm joints ({details})")

    ## @brief Run the explicitly registered best-effort cleanup route, disable and disconnect.
    # @details Updates stored `_cleanup_return`.
    # @details Invokes `self.disable`, `self.arm.disconnect` on the owned/configured resources.
    def close(self) -> None:
        cleanup = self._cleanup_return
        self._cleanup_return = None
        if cleanup is not None and self.arm.is_enabled():
            try:
                for waypoint, duration_s in zip(
                    cleanup["waypoints"], cleanup["durations_s"], strict=True
                ):
                    self.move_joints(
                        waypoint, duration_s=duration_s,
                        rate_hz=cleanup["rate_hz"],
                        max_joint_step_rad=cleanup["max_joint_step_rad"],
                    )
                print(f"Cleanup return route completed ({len(cleanup['waypoints'])} waypoints)")
            except Exception as exc:
                print(f"[warn] cleanup return to home failed: {exc}")
        try:
            self.disable()
        except Exception:
            # Best-effort shutdown must still close the serial transport.
            pass
        self.arm.disconnect()

    ## @brief Connect the configured robot serial transport for this context without implicitly
    #   enabling motors.
    # @return This component instance for context-managed use.
    # @details Invokes `self.connect` on the owned/configured resources.
    def __enter__(self):
        self.connect()
        return self

    ## @brief Close the robot through its configured cleanup sequence when its context exits.
    # @param _ Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    def __exit__(self, *_):
        self.close()


## @brief Build the robot adapter from current or legacy hardware schema without connecting it.
# @param config Current or legacy robot hardware, gains, watchdog and completion configuration.
# @return Result of `RarsRobot(hardware['port'], hardware['baud_rate'],
#   hardware.get('feedback_timeout_s', 2.0), position_kp=hardware.get('position_kp',
#   control.get('position_kp')), position_kd=hardware.get('position_kd', control.get('position_kd')),
#   feedback_watchdog_enabled=hardware.get('feedback_watchdog_enabled', True),
#   feedback_watchdog_timeout_ms=hardware.get('feedback_watchdog_timeout_ms', 1000),
#   initial_feedback_grace_ms=hardware.get('initial_feedback_grace_ms', 1500),
#   target_tolerance_rad=completion.get('target_tolerance_rad', 0.08),
#   target_settle_timeout_s=completion.get('settle_timeout_s', 1.5),
#   target_stable_samples=completion.get('stable_samples', 3))` as RarsRobot.
# @throws ValueError Raised with `'robot.rars01 must be a mapping'`.
# @throws FileNotFoundError Raised with `f'RARS SDK Python directory does not exist:
#   {sdk_directory}. Build rars_arm_sdk with -DRARS_ARM_BUILD_PYTHON=ON.'`.
def robot_from_config(config: dict) -> RarsRobot:
    robot = config["robot"]
    # Current RARS01 configs keep all hardware parameters under robot.rars01.
    # Keep the former flat layout usable for older local configs.
    hardware = robot.get("rars01") if isinstance(robot.get("rars01"), dict) else robot
    if not isinstance(hardware, dict):
        raise ValueError("robot.rars01 must be a mapping")
    sdk_python_path = hardware.get("sdk_python_path")
    if sdk_python_path:
        sdk_directory = resolve_path(config, sdk_python_path)
        if not sdk_directory.is_dir():
            raise FileNotFoundError(
                f"RARS SDK Python directory does not exist: {sdk_directory}. "
                "Build rars_arm_sdk with -DRARS_ARM_BUILD_PYTHON=ON."
            )
        sdk_directory_text = str(sdk_directory)
        if sdk_directory_text not in sys.path:
            sys.path.insert(0, sdk_directory_text)
    control = robot.get("control", {})
    completion = control.get("motion_completion", {})
    return RarsRobot(
        hardware["port"], hardware["baud_rate"], hardware.get("feedback_timeout_s", 2.0),
        position_kp=hardware.get("position_kp", control.get("position_kp")),
        position_kd=hardware.get("position_kd", control.get("position_kd")),
        feedback_watchdog_enabled=hardware.get("feedback_watchdog_enabled", True),
        feedback_watchdog_timeout_ms=hardware.get("feedback_watchdog_timeout_ms", 1000),
        initial_feedback_grace_ms=hardware.get("initial_feedback_grace_ms", 1500),
        target_tolerance_rad=completion.get("target_tolerance_rad", 0.08),
        target_settle_timeout_s=completion.get("settle_timeout_s", 1.5),
        target_stable_samples=completion.get("stable_samples", 3),
    )


## @brief Validate seven finite nonnegative motor gain/configuration values.
# @param values Seven finite nonnegative motor gain/configuration values in driver order.
# @param name Stable identifier used in configuration lookup or diagnostics.
# @return Result of `result.tolist()` as list[float].
# @throws ValueError Raised with `f'{name} must contain seven values, got {result.size}'`.
# @throws ValueError Raised with `f'{name} must contain finite non-negative values'`.
def _motor_values(values, name: str) -> list[float]:
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if result.size != 7:
        raise ValueError(f"{name} must contain seven values, got {result.size}")
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f"{name} must contain finite non-negative values")
    return result.tolist()


## @brief Convert SDK motor arrays to the named robot-state record with a wall-clock observation
#   header.
# @param state Current measured/status snapshot supplied by the owning component.
# @return Result of `RobotState(header=Header(time.time_ns(), 'base_link'), names=('joint1',
#   'joint2', 'joint3', 'joint4', 'joint5', 'joint6', 'gripper'), position=np.asarray(state.position,
#   dtype=np.float64), velocity=np.asarray(state.velocity, dtype=np.float64),
#   effort=np.asarray(state.torque, dtype=np.float64), valid=np.asarray(state.valid, dtype=bool),
#   error=np.asarray(state.error, dtype=np.uint8), mos_temperature=np.asarray(state.mos_temperature,
#   dtype=np.float64), rotor_temperature=np.asarray(state.rotor_temperature, dtype=np.float64))` as
#   RobotState.
def _robot_state(state) -> RobotState:
    return RobotState(
        header=Header(time.time_ns(), "base_link"),
        names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper"),
        position=np.asarray(state.position, dtype=np.float64),
        velocity=np.asarray(state.velocity, dtype=np.float64),
        effort=np.asarray(state.torque, dtype=np.float64),
        valid=np.asarray(state.valid, dtype=bool),
        error=np.asarray(state.error, dtype=np.uint8),
        mos_temperature=np.asarray(state.mos_temperature, dtype=np.float64),
        rotor_temperature=np.asarray(state.rotor_temperature, dtype=np.float64),
    )
