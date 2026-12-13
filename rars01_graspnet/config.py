## @file config.py
# @brief Load validated platform configuration and resolve project-relative paths.
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


## @brief Recursively merge nested configuration overrides without mutating the base mapping.
# @param base Base configuration mapping copied before nested overrides are merged.
# @param override Nested configuration mapping whose values override the corresponding base keys.
# @return New nested configuration mapping combining base values with recursively applied
#   overrides.
def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge a small platform override without mutating its base."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


## @brief Recursively merge YAML inheritance while rejecting cycles and non-mapping configuration
#   roots.
# @param config_path YAML file path; relative inheritance references resolve beside this file.
# @param seen Resolved ancestor YAML paths used to reject circular configuration inheritance.
# @return Configuration mapping from the resolved YAML file after recursive parent inheritance;
#   malformed roots/cycles raise ValueError.
# @throws ValueError Raised with `f'Circular config inheritance: {chain}'`.
# @throws ValueError Raised with `f'Config root must be a mapping: {config_path}'`.
def _load_yaml(config_path: Path, seen: set[Path]) -> dict[str, Any]:
    config_path = config_path.expanduser().resolve()
    if config_path in seen:
        chain = " -> ".join(str(path) for path in (*seen, config_path))
        raise ValueError(f"Circular config inheritance: {chain}")
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Config root must be a mapping: {config_path}")
    parent = config.pop("extends", None)
    if parent is None:
        return config
    parent_path = Path(parent).expanduser()
    if not parent_path.is_absolute():
        parent_path = config_path.parent / parent_path
    return _merge(_load_yaml(parent_path, seen | {config_path}), config)


## @brief Load inherited configuration and validate ROI and gripper/cloud-collision consistency.
# @param path Input/output filesystem path used by the operation.
# @return Inherited and validated project configuration, including its resolved _config_dir and
#   normalized optional ROI/collision settings.
# @throws ValueError Raised with `'Cloud box opening exceeds robot maximum width'`.
# @throws ValueError Raised with `'Cloud sweep shorter than pregrasp offset'`.
# @throws ValueError Raised with `'Cloud approach opening differs from robot maximum width'`.
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path else PROJECT_ROOT / "config" / "default.yaml"
    config_path = config_path.expanduser().resolve()
    config = _load_yaml(config_path, set())
    if 'target_roi' in config.get('graspnet', {}):
        from .graspnet_roi import validate_roi
        config['graspnet']['target_roi'] = validate_roi(config['graspnet']['target_roi'])
    collision = config.get('graspnet', {}).get('cloud_collision')
    if collision is not None:
        from .cloud_gripper_collision import validate_options
        collision = validate_options(collision)
        if collision.get('model') == 'graspnet_boxes':
            if collision['opening_width_m'] > config['robot']['rars01']['max_grasp_width_m'] + 1e-9:
                raise ValueError('Cloud box opening exceeds robot maximum width')
        if collision.get('model') == 'rars01_convex':
            for key in ('urdf_path', 'mesh_root'):
                collision[key] = str((PROJECT_ROOT / collision[key]).resolve())
            if collision['approach_distance_m'] + 1e-9 < config['grasp_pipeline']['grasp']['pregrasp_offset_m']:
                raise ValueError('Cloud sweep shorter than pregrasp offset')
            if abs(collision['opening_width_m'] - config['robot']['rars01']['max_grasp_width_m']) > 1e-9:
                raise ValueError('Cloud approach opening differs from robot maximum width')
        config['graspnet']['cloud_collision'] = collision
    config["_config_dir"] = str(config_path.parent)
    return config


## @brief Expand an absolute path or resolve a relative path against the project root.
# @param config Unused compatibility argument accepted to match the existing callback, adapter or
#   regression-fixture signature.
# @param value Absolute or project-relative resource path string to expand and resolve.
# @return Expanded absolute Path, or a resolved project-root-relative Path for a relative input.
def resolve_path(config: dict[str, Any], value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    # Paths in default.yaml are relative to the project root.
    return (PROJECT_ROOT / path).resolve()


## @brief Return URDF, base frame and TCP frame for both supported config layouts.
# @param config Current or legacy robot configuration containing URDF, base and tool-frame
#   settings.
# @return Tuple of URDF Path, base-frame name and TCP-frame name for the current or legacy robot
#   schema.
def robot_kinematics_config(config: dict[str, Any]) -> tuple[Path, str, str]:
    """Return URDF, base frame and TCP frame for both supported config layouts."""
    robot = config["robot"]
    rars01 = robot.get("rars01")
    if isinstance(rars01, dict):
        return (
            resolve_path(config, rars01["urdf_path"]),
            "base_link",
            rars01.get("end_effector_frame", "End_link"),
        )
    return (
        resolve_path(config, robot["urdf"]),
        robot["base_frame"],
        robot["tcp_frame"],
    )
