## @file test_config.py
# @brief Exercise offline regressions for config.
from pathlib import Path

from rars01_graspnet.camera import camera_from_config
from rars01_graspnet.config import load_config, robot_kinematics_config
from rars01_graspnet.robot import robot_from_config
from utils.camera_utils import load_config as load_script_config


## @brief Verify jetson config inherits robot and overrides memory profile.
def test_jetson_config_inherits_robot_and_overrides_memory_profile():
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config" / "jetson_orin_nano.yaml")

    assert config["robot"]["rars01"]["command_rate_hz"] == 100.0
    assert config["robot"]["rars01"]["max_grasp_width_m"] == 0.100
    assert config["robot"]["rars01"]["max_grasp_depth_m"] == 0.080
    assert config["robot"]["gripper"]["rars01"]["linkage_radius_m"] == 0.0375
    assert config["robot"]["gripper"]["rars01"]["connecting_rod_length_m"] == 0.040
    assert config["robot"]["gripper"]["rars01"]["default_force"] == 2.20
    assert config["robot"]["gripper"]["rars01"]["move_kp"] == 20.0
    assert config["robot"]["gripper"]["rars01"]["closed_position_rad"] == 0.0
    assert config["grasp_pipeline"]["grasp"]["insertion_depth_m"] == 0.0
    assert config["grasp_pipeline"]["grasp"]["position_compensation_base_m"] == {
        "x": 0.0, "y": 0.0, "z": 0.0,
    }
    assert config["grasp_pipeline"]["grasp"]["ik_retry_count"] == 3
    cartesian_ik = config["grasp_pipeline"]["grasp"]["cartesian_ik"]
    assert cartesian_ik["waypoint_count"] == 20
    assert cartesian_ik["joint_step_warn_deg"] == 10.0
    assert cartesian_ik["max_joint_step_deg"] == 15.0
    assert cartesian_ik["ik_position_tolerance_m"] == 0.004
    # Default updated in 5e4e231 (2026-10-25); Jetson inherits it.
    assert cartesian_ik["ik_orientation_tolerance_deg"] == 7.5
    assert config["robot"]["motion"]["motion_feedback"] == {
        "grasp_position_tolerance_m": 0.005,
        "grasp_orientation_tolerance_deg": 3.0,
        "velocity_tolerance_deg_s": 2.0,
        "settle_time_s": 0.2,
        "timeout_margin_s": 5.0,
        "max_feedback_age_s": 0.10,
    }
    selection = config["grasp_pipeline"]["grasp"]["candidate_selection"]
    # Ranking evolved in fd04a0b; this test verifies Jetson inheritance.
    default = load_config(root / "config" / "default.yaml")
    assert selection == default["grasp_pipeline"]["grasp"]["candidate_selection"]
    # Fine-tuned target model selected in 5474542.
    assert config["yolo"]["model_name"] == "yoloe-26s-seg_new.pt"
    assert config["graspnet"]["num_point"] == 20000
    assert config["graspnet"]["top_k"] == 20


## @brief Verify grasp script config loader follows jetson extends.
def test_grasp_script_config_loader_follows_jetson_extends():
    root = Path(__file__).resolve().parents[1]
    config = load_script_config(root / "config" / "jetson_orin_nano.yaml")
    assert config["camera"]["type"] == "orbbec_gemini2"


## @brief Verify camera adapter accepts project color dimension names.
def test_camera_adapter_accepts_project_color_dimension_names():
    root = Path(__file__).resolve().parents[1]
    camera = camera_from_config(load_config(root / "config" / "jetson_orin_nano.yaml"))

    assert (camera.width, camera.height, camera.fps) == (1280, 720, 30)


## @brief Verify jetson robot kinematics uses nested rars01 settings.
def test_jetson_robot_kinematics_uses_nested_rars01_settings():
    root = Path(__file__).resolve().parents[1]
    urdf, base_frame, tcp_frame = robot_kinematics_config(
        load_config(root / "config" / "jetson_orin_nano.yaml")
    )

    assert urdf.name == "rars01_control.urdf"
    assert base_frame == "base_link"
    assert tcp_frame == "End_link"


## @brief Verify jetson robot config is accepted by hardware adapter.
# @param monkeypatch Object exposing `setattr` used by this operation.
def test_jetson_robot_config_is_accepted_by_hardware_adapter(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config" / "jetson_orin_nano.yaml")
    captured = {}

    ## @brief Provide the synthetic `__init__` interface for config regressions.
    class FakeRobot:
        ## @brief Initialize test jetson robot config is accepted by hardware adapter.Fake Robot for
        #   the declared component contract.
        # @param args Captured positional robot-constructor arguments for later schema assertions.
        # @param kwargs Captured keyword robot-constructor arguments for later schema assertions.
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    monkeypatch.setattr("rars01_graspnet.robot.RarsRobot", FakeRobot)
    robot_from_config(config)

    assert captured["args"][:2] == ("/dev/ttyACM0", 921600)
    assert captured["kwargs"]["position_kp"] == [70.0, 120.0, 120.0, 50.0, 20.0, 20.0, 20.0]


## @brief Verify robot adapter adds configured sdk path.
# @param monkeypatch Object exposing `setattr` used by this operation.
def test_robot_adapter_adds_configured_sdk_path(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "config" / "jetson_orin_nano.yaml")
    added = []

    ## @brief Provide the synthetic `insert` interface for config regressions.
    class FakePath(list):
        ## @brief Record synthetic module-path insertions for configured SDK-directory assertions.
        # @param index Zero-based index into the configured sequence/model slots.
        # @param value SDK import-directory string inserted into the synthetic Python module path.
        def insert(self, index, value):
            added.append((index, value))

    ## @brief Provide the synthetic `__init__` interface for config regressions.
    class FakeRobot:
        ## @brief Initialize test robot adapter adds configured sdk path.Fake Robot for the declared
        #   component contract.
        # @param _args Unused compatibility argument accepted to match the existing callback,
        #   adapter or regression-fixture signature.
        # @param _kwargs Unused compatibility argument accepted to match the existing callback,
        #   adapter or regression-fixture signature.
        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr("rars01_graspnet.robot.sys.path", FakePath())
    monkeypatch.setattr("rars01_graspnet.robot.RarsRobot", FakeRobot)
    robot_from_config(config)

    assert added == [(0, str(root.parent / "rars_arm_sdk" / "build-python"))]
