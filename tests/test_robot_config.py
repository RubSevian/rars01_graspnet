## @file test_robot_config.py
# @brief Exercise offline regressions for robot config.
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from rars01_graspnet.robot import RarsRobot


## @brief Provide the synthetic `__init__` interface for robot config regressions.
class _ArmConfiguration:
    ## @brief Initialize Arm Configuration with stored `port_name`, `baud_rate`, `default_kp`,
    #   `default_kd`.
    def __init__(self):
        self.port_name = ""
        self.baud_rate = 0
        self.default_kp = [60.0] * 7
        self.default_kd = [1.0] * 7
        self.feedback_watchdog_enabled = True
        self.feedback_timeout_ms = 200
        self.initial_feedback_grace_ms = 1000


## @brief Provide the synthetic `__init__` interface for robot config regressions.
class _Arm:
    ## @brief Initialize Arm with stored `configuration`.
    # @param configuration Explicit SDK/model configuration passed into the component constructor.
    def __init__(self, configuration):
        self.configuration = configuration


## @brief Expose the synthetic SDK module's configuration and arm classes.
# @return Result of `SimpleNamespace(ArmConfiguration=_ArmConfiguration, RarsArm=_Arm)`.
def _sdk():
    return SimpleNamespace(ArmConfiguration=_ArmConfiguration, RarsArm=_Arm)


## @brief Verify robot uses explicit seven motor gains.
# @param monkeypatch Object exposing `setitem` used by this operation.
def test_robot_uses_explicit_seven_motor_gains(monkeypatch):
    monkeypatch.setitem(sys.modules, "rars_arm_py", _sdk())
    robot = RarsRobot("/dev/test", 123, position_kp=[1, 2, 3, 4, 5, 6, 7],
                      position_kd=[0.1] * 7)
    kp, kd = robot.position_gains()
    np.testing.assert_allclose(kp, [1, 2, 3, 4, 5, 6, 7])
    np.testing.assert_allclose(kd, [0.1] * 7)


## @brief Verify robot uses configured feedback watchdog.
# @param monkeypatch Object exposing `setitem` used by this operation.
def test_robot_uses_configured_feedback_watchdog(monkeypatch):
    monkeypatch.setitem(sys.modules, "rars_arm_py", _sdk())
    robot = RarsRobot(
        "/dev/test", 123, feedback_watchdog_enabled=True,
        feedback_watchdog_timeout_ms=1000, initial_feedback_grace_ms=1500,
    )
    configuration = robot.arm.configuration
    assert configuration.feedback_watchdog_enabled is True
    assert configuration.feedback_timeout_ms == 1000
    assert configuration.initial_feedback_grace_ms == 1500


## @brief Verify robot rejects wrong gain count.
# @param monkeypatch Object exposing `setitem` used by this operation.
def test_robot_rejects_wrong_gain_count(monkeypatch):
    monkeypatch.setitem(sys.modules, "rars_arm_py", _sdk())
    with pytest.raises(ValueError, match="seven values"):
        RarsRobot("/dev/test", 123, position_kp=[1, 2, 3])
