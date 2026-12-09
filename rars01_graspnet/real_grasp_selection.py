## @file real_grasp_selection.py
# @brief Executable candidate selection shared with the real GUI; no SDK ownership.
"""Executable candidate selection shared with the real GUI; no SDK ownership.

Soft geometry/accuracy/timing ranking; transforms and hard IK/collision admission remain unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np
from utils import grasp_geometry
from graspnetAPI import Grasp, GraspGroup
from rars01_graspnet.real_grasp_ik import IkChecker, IkSolution, _plan_cartesian_segment, reverse_approach_retreat
from rars01_graspnet.grasp_selection import normalized_grasp_costs, joint_limit_cost, motion_cost, best_validated_candidate, candidate_cost_terms
_PARALLEL_FLIP_X = np.diag([1., -1., -1.])

## @brief Retain an executable grasp with admitted poses, joint routes, orientation branch and
#   ranking costs.
@dataclass(frozen=True)
class ExecutableGrasp:
    grasp: Grasp
    grasp6d: tuple[float, ...]
    pregrasp6d: tuple[float, ...]
    retreat6d: tuple[float, ...]
    pregrasp_joints: np.ndarray
    grasp_joints: np.ndarray
    retreat_joints: np.ndarray
    approach_joint_waypoints: tuple[np.ndarray, ...] = ()
    retreat_joint_waypoints: tuple[np.ndarray, ...] = ()
    flip: bool = False
    raw_score: float = 0.0
    normalized_score: float = 0.0
    cost: float = float("inf")


## @brief Copy candidates, optionally apply geometric NMS and sort by network score.
# @param grasps GraspGroup copied before optional NMS and descending score ranking.
# @param apply_nms Whether to suppress geometrically redundant grasp candidates before score
#   ranking.
# @return `ranked` with declared type GraspGroup.
def _rank_grasps(grasps: GraspGroup, apply_nms: bool = True) -> GraspGroup:
    ranked = GraspGroup(grasps.grasp_group_array.copy())
    if apply_nms and len(ranked) > 1:
        ranked = grasp_geometry.nms_grasp_group(ranked)
    ranked.sort_by_score()
    return ranked


## @brief Return the same parallel-jaw grasp with the transverse axes reversed.
# @param grasp Network grasp whose equivalent parallel-jaw orientation is constructed.
# @return Result of `Grasp(float(grasp.score), float(grasp.width), float(grasp.height),
#   float(grasp.depth), rotation, np.asarray(grasp.translation, dtype=np.float64),
#   int(grasp.object_id))` as Grasp.
def _parallel_flip_grasp(grasp: Grasp) -> Grasp:
    """Return the same parallel-jaw grasp with the transverse axes reversed."""
    rotation = np.asarray(grasp.rotation_matrix, dtype=np.float64) @ _PARALLEL_FLIP_X
    return Grasp(
        float(grasp.score),
        float(grasp.width),
        float(grasp.height),
        float(grasp.depth),
        rotation,
        np.asarray(grasp.translation, dtype=np.float64),
        int(grasp.object_id),
    )


## @brief Require the pose translation to meet the configured base-frame Z floor.
# @param pose6d Base-frame pose as XYZ metres followed by RPY radians.
# @param min_z Minimum permitted base-frame pose height in metres.
# @return Boolean result of `float(pose6d[2]) >= float(min_z)`.
def _pose_z_ok(pose6d: tuple[float, ...], min_z: float) -> bool:
    return float(pose6d[2]) >= float(min_z)


## @brief Apply a base-frame translation offset while preserving the pose orientation.
# @param pose6d Base-frame pose as XYZ metres followed by RPY radians; its orientation is
#   preserved.
# @param offset_base_m Offset base m in metres in the operation declared coordinate frame.
# @return Result of `tuple((float(value) for value in pose))` as tuple[float, ...].
def _translate_pose(
    pose6d: tuple[float, ...], offset_base_m: np.ndarray
) -> tuple[float, ...]:
    pose = np.asarray(pose6d, dtype=np.float64).copy()
    pose[:3] += np.asarray(offset_base_m, dtype=np.float64).reshape(3)
    return tuple(float(value) for value in pose)


## @brief Select an admitted grasp after orientation, height, IK, route and collision qualification.
# @param ik_checker Prepared checker supplying measured joints, effective bounds and admitted route
#   solves.
# @param grasp_driver Existing robot/gripper adapter supplying measured state and configured
#   TCP/jaw geometry.
# @param grasps Ranked network GraspGroup candidates in the capture camera frame.
# @param T_cam2base Homogeneous transform mapping cam coordinates into base coordinates;
#   translation is in metres.
# @param pregrasp_offset_m Pregrasp offset m in metres in the operation declared coordinate frame.
# @param retreat_offset_m Retreat offset m in metres in the operation declared coordinate frame.
# @param insertion_depth_m Insertion depth m in metres in the operation declared coordinate frame.
# @param max_grasp_depth_m Max grasp depth m in metres in the operation declared coordinate frame.
# @param min_base_z_m Min base z m in metres in the operation declared coordinate frame.
# @param min_jaw_z_m Min jaw z m in metres in the operation declared coordinate frame.
# @param robot_backend Selected robot convention used for TCP conversion and backend-specific
#   admission.
# @param allow_parallel_flip Whether the equivalent 180-degree parallel-jaw orientation may be
#   considered.
# @param apply_nms Whether to suppress geometrically redundant grasp candidates before score
#   ranking.
# @param position_compensation_base_m Position compensation base m in metres in the operation
#   declared coordinate frame.
# @param candidate_limit Maximum number of ranked network candidates considered for executable
#   admission.
# @param cartesian_ik_cfg Cartesian approach/retreat sampling and IK continuity/error admission
#   configuration.
# @param candidate_selection_cfg Explicit normalized grasp, joint, motion and optional geometry
#   cost weights.
# @param path_validator Optional admission callback for the complete candidate trajectory.
# @param rejection_diagnostics Optional mutable record receiving explicit candidate rejection
#   reasons.
# @param local_height_filters_enabled Whether the existing local base/jaw minimum-height filters
#   are applied.
# @param cancel_check Cancellation predicate checked during the bounded planning/inference
#   operation.
# @param selection_metrics Optional mutable counters receiving input, NMS and candidate-limit
#   evidence.
# @param candidate_diagnostics Optional mutable audit mapping receiving ranked rows and both
#   orientation decisions.
# @param verbose Whether to emit the existing human-readable operation diagnostics.
# @param max_grasp_width_m Max grasp width m in metres in the operation declared coordinate frame.
# @param target_shape_camera Measured visible-target shape/PCA evidence in camera coordinates.
# @param ranking_robot Robot motion/rate/velocity configuration used only for route-time ranking
#   features.
# @param retreat_speed_scale Positive speed multiplier no greater than one for retreat/return
#   segments.
# @param target_center_base Qualified visible-target centroid/radius evidence in the arm base
#   frame.
# @return ExecutableGrasp carrying the best admitted branch and complete joint routes, or None if
#   no candidate passes every required admission stage.
# @throws ValueError Raised with `'local_height_filters_enabled must be boolean'`.
def _select_executable_grasp(
    ik_checker: IkChecker,
    grasp_driver: GraspDriver,
    grasps: GraspGroup,
    T_cam2base: np.ndarray,
    pregrasp_offset_m: float,
    retreat_offset_m: float,
    insertion_depth_m: float,
    max_grasp_depth_m: float,
    min_base_z_m: float,
    min_jaw_z_m: float,
    robot_backend: str,
    allow_parallel_flip: bool,
    apply_nms: bool,
    position_compensation_base_m: np.ndarray,
    candidate_limit: int,
    cartesian_ik_cfg: dict[str, Any],
    candidate_selection_cfg: dict[str, Any],
    path_validator=None,
    rejection_diagnostics=None,
    local_height_filters_enabled: bool = True,
    cancel_check=None,
    selection_metrics=None,
    candidate_diagnostics=None,
    verbose=True,
    max_grasp_width_m=0.100,
    target_shape_camera=None,
    ranking_robot=None,
    retreat_speed_scale=1.,
    target_center_base=None,
) -> Optional[ExecutableGrasp]:
    ## @brief Emit the current operation diagnostic message.
    # @param args Positional arguments forwarded to print.
    def report(*args):
        if verbose:print(*args)
    if type(local_height_filters_enabled) is not bool:
        raise ValueError("local_height_filters_enabled must be boolean")
    ## @brief Retain the explicit candidate rejection reason and associated diagnostics.
    # @param reason Explicit status/rejection reason retained in diagnostics.
    # @param parameters Additional candidate/orientation diagnostic fields attached to the explicit
    #   rejection reason.
    def reject(reason, **parameters):
        if rejection_diagnostics is not None:
            rejection_diagnostics.append(dict(reason=reason, **parameters))
        if candidate_diagnostics is not None:
            for item in candidate_diagnostics['orientations']:
                if item['candidate'] == parameters.get('candidate'):
                    item.update(status='rejected',reason=reason,**parameters)
                    break
    ranked = _rank_grasps(grasps, apply_nms=apply_nms)
    top_count = min(len(ranked), candidate_limit)
    if selection_metrics is not None:
        selection_metrics.update(input_count=len(grasps),after_nms=len(ranked),
            candidate_limit=int(candidate_limit),after_candidate_limit=top_count)
    if candidate_diagnostics is not None:
        candidate_diagnostics.update(input_count=len(grasps),after_nms=len(ranked),
            nms_enabled=bool(apply_nms),nms_translation_threshold_m=.03,
            nms_rotation_threshold_rad=float(np.deg2rad(30.)),
            candidate_limit=int(candidate_limit),after_candidate_limit=top_count,
            pregrasp_offset_m=float(pregrasp_offset_m),retreat_offset_m=float(retreat_offset_m),
            position_compensation_base_m=np.asarray(position_compensation_base_m).tolist(),
            ranked_grasps=ranked.grasp_group_array.tolist(),orientations=[])
    if top_count == 0:
        reject("NO_CANDIDATES")
        return None
    top_scores = np.asarray(ranked.scores[:top_count], dtype=np.float64)
    grasp_costs = normalized_grasp_costs(top_scores, candidate_selection_cfg)
    weight_grasp = float(candidate_selection_cfg["weight_grasp"])
    weight_joint = float(candidate_selection_cfg["weight_joint"])
    weight_motion = float(candidate_selection_cfg["weight_motion"])
    motion_normalization = float(candidate_selection_cfg["motion_normalization"])
    skipped_low = 0
    skipped_jaw = 0
    skipped_depth = 0
    skipped_ik = 0
    worst_err = 0.0

    pose_candidates = []
    for idx in range(top_count):
        grasp = ranked[idx]
        if float(grasp.depth) > max_grasp_depth_m:
            skipped_depth += 1
            reject("DEPTH_LIMIT", rank=idx+1, measured_m=float(grasp.depth), limit_m=max_grasp_depth_m)
            report(f"[Candidate] rank={idx + 1} reject=depth")
            continue
        orientation_candidates = (
            (grasp, _parallel_flip_grasp(grasp)) if allow_parallel_flip else (grasp,)
        )
        for branch_index, oriented_grasp in enumerate(orientation_candidates):
            T_grasp_tcp = grasp_driver.grasp_tcp_transform(float(oriented_grasp.width))
            grasp6d, pre6d, retreat6d = grasp_geometry.grasp_to_base_poses(
                oriented_grasp,
                T_cam2base,
                pregrasp_offset_m,
                retreat_offset_m,
                insertion_depth_m,
                tcp_convention=robot_backend,
                T_grasp_tcp=T_grasp_tcp,
                # Both equivalent parallel-gripper orientations are checked here.
                allow_parallel_flip=False,
            )
            report(
                "[G/transform] "
                f"translation={np.round(oriented_grasp.translation, 6).tolist()} "
                f"depth={float(oriented_grasp.depth):.6f} "
                f"approach_axis_cam={np.round(oriented_grasp.rotation_matrix[:, 0], 6).tolist()} "
                f"End_link_target_base={np.round(np.asarray(grasp6d[:3]), 6).tolist()}"
            )
            grasp6d = _translate_pose(grasp6d, position_compensation_base_m)
            pre6d = _translate_pose(pre6d, position_compensation_base_m)
            retreat6d = _translate_pose(retreat6d, position_compensation_base_m)
            if candidate_diagnostics is not None:
                candidate_diagnostics['orientations'].append(dict(
                    candidate=f'rank={idx + 1} flip={branch_index}',rank=idx+1,flip=bool(branch_index),
                    raw_score=float(grasp.score),width_m=float(grasp.width),depth_m=float(grasp.depth),
                    translation_camera_m=np.asarray(oriented_grasp.translation).tolist(),
                    rotation_camera=np.asarray(oriented_grasp.rotation_matrix).tolist(),
                    grasp_End_link_pose6d=list(grasp6d),pregrasp_End_link_pose6d=list(pre6d),
                    retreat_End_link_pose6d=list(retreat6d),status='awaiting_ik'))
            pose_candidates.append(
                (
                    idx,
                    branch_index,
                    oriented_grasp,
                    grasp6d,
                    pre6d,
                    retreat6d,
                    float(grasp.score),
                    float(1.0 - grasp_costs[idx]),
                    float(grasp_costs[idx]),
                )
            )

    current_joints = ik_checker.current_joints()
    lower, upper = ik_checker.joint_limits()
    executable: list[ExecutableGrasp] = []
    for candidate in pose_candidates:
        if cancel_check is not None:cancel_check()
        (
            original_idx,
            branch_index,
            grasp,
            grasp6d,
            pre6d,
            retreat6d,
            raw_score,
            normalized_score,
            grasp_cost,
        ) = candidate
        flip = bool(branch_index)
        candidate_label = f"rank={original_idx + 1} flip={int(flip)}"
        if local_height_filters_enabled and not all(
            _pose_z_ok(pose, min_base_z_m) for pose in (pre6d, grasp6d, retreat6d)
        ):
            skipped_low += 1
            reject("BASE_HEIGHT_LIMIT", candidate=candidate_label, minimum_m=min(float(p[2]) for p in (pre6d,grasp6d,retreat6d)), limit_m=min_base_z_m)
            report(f"[Candidate] {candidate_label} reject=base_z")
            continue
        if (
            local_height_filters_enabled
            and robot_backend == "rars01"
            and min(
                grasp_driver.minimum_jaw_height(pose, float(grasp.width))
                for pose in (pre6d, grasp6d, retreat6d)
            ) < min_jaw_z_m
        ):
            skipped_jaw += 1
            reject("JAW_HEIGHT_LIMIT", candidate=candidate_label, limit_m=min_jaw_z_m)
            report(f"[Candidate] {candidate_label} reject=jaw_z")
            continue

        if hasattr(ik_checker, "context"):
            ik_checker.context = dict(candidate=candidate_label, stage="pregrasp", waypoint=0)
        pre = ik_checker.solve(*pre6d, reference_joints=current_joints)
        approach_waypoints: tuple[np.ndarray, ...] = ()
        retreat_waypoints: tuple[np.ndarray, ...] = ()
        if robot_backend == "rars01" and pre.success:
            approach_waypoints = _plan_cartesian_segment(
                ik_checker, pre6d, grasp6d, pre.joints, cartesian_ik_cfg, "approach", verbose=verbose
            ) or ()
            if approach_waypoints:
                grasp_solution = IkSolution(True, 0.0, approach_waypoints[-1])
                retreat_waypoints = reverse_approach_retreat(
                    ik_checker, pre6d, grasp6d, retreat6d, pre.joints,
                    approach_waypoints, cartesian_ik_cfg,
                )
                if retreat_waypoints is not None:
                    if candidate_diagnostics is not None:
                        for item in candidate_diagnostics['orientations']:
                            if item['candidate'] == candidate_label:
                                item['retreat_method'] = 'reversed_approach'
                    report(f"[Cartesian/retreat] {candidate_label}: reversed validated approach")
                else:
                    retreat_waypoints = _plan_cartesian_segment(
                        ik_checker,
                        grasp6d,
                        retreat6d,
                        grasp_solution.joints,
                        cartesian_ik_cfg,
                        "retreat", verbose=verbose,
                    )
                retreat_waypoints = retreat_waypoints or ()
                retreat = (
                    IkSolution(True, 0.0, retreat_waypoints[-1])
                    if retreat_waypoints
                    else IkSolution(False, float("inf"), grasp_solution.joints)
                )
            else:
                grasp_solution = IkSolution(False, float("inf"), pre.joints)
                retreat = IkSolution(False, float("inf"), pre.joints)
        else:
            grasp_solution = (
                ik_checker.solve(*grasp6d, reference_joints=pre.joints)
                if pre.success else IkSolution(False, pre.error, pre.joints)
            )
            retreat = (
                ik_checker.solve(*retreat6d, reference_joints=grasp_solution.joints)
                if grasp_solution.success
                else IkSolution(False, grasp_solution.error, grasp_solution.joints)
            )
        worst_err = max(worst_err, pre.error, grasp_solution.error, retreat.error)
        if not (pre.success and grasp_solution.success and retreat.success):
            skipped_ik += 1
            reject("IK_OR_CARTESIAN_PATH", candidate=candidate_label,
                   failed_stage="pregrasp" if not pre.success else "approach" if not grasp_solution.success else "retreat")
            report(f"[Candidate] {candidate_label} reject=IK_or_cartesian_path")
            continue

        # This is the exact chain that will be streamed to the arm.
        chain = np.vstack(
            (
                current_joints,
                pre.joints,
                *(approach_waypoints or (grasp_solution.joints,)),
                *(retreat_waypoints or (retreat.joints,)),
                current_joints,  # Checked return to the saved scan pose.
            )
        )
        from rars01_graspnet.grasp_ranking import route_time, route_ik_errors
        approach_points=approach_waypoints or (grasp_solution.joints,)
        retreat_points=retreat_waypoints or (retreat.joints,)
        errors=(route_ik_errors(ik_checker,pre6d,grasp6d,retreat6d,pre.joints,approach_points,retreat_points)
                if candidate_selection_cfg.get('weight_ik',0)>0 else None)
        duration=(route_time(current_joints,pre.joints,approach_points,retreat_points,ranking_robot,retreat_speed_scale)
                  if candidate_selection_cfg.get('weight_time',0)>0 else None)
        cost_cfg=dict(candidate_selection_cfg,
            ik_position_scale_m=cartesian_ik_cfg.get('ik_position_tolerance_m',.004),
            ik_orientation_scale_deg=cartesian_ik_cfg.get('ik_orientation_tolerance_deg',7.5))
        from rars01_graspnet.target_center import center_feature
        center = center_feature(target_center_base,grasp.translation,grasp.rotation_matrix,float(grasp.depth),T_cam2base,
            finger_length_m=float(candidate_selection_cfg.get('center_finger_length_m',.08)),
            offset_base=position_compensation_base_m)
        terms = candidate_cost_terms(chain, lower, upper, grasp_cost,
            float(grasp.width), max_grasp_width_m,
            np.asarray(grasp6d[:3])-np.asarray(pre6d[:3]), cost_cfg,
            shape=target_shape_camera,closing_axis=grasp.rotation_matrix[:,1],ik_errors=errors,duration_s=duration,center=center)
        limit_cost, path_cost, total_cost = terms['joint'], terms['motion'], terms['total']
        if candidate_diagnostics is not None:
            for item in candidate_diagnostics['orientations']:
                if item['candidate'] == candidate_label:
                    item['cost_terms'] = terms
                    item['ranking_features']=dict(route_time_s=duration,shape=target_shape_camera,center=center,
                        max_ik_errors=None if errors is None else np.max(errors,axis=0).tolist())
                    item['width_reserve_m'] = max_grasp_width_m-float(grasp.width)
        report(
            f"[Candidate] {candidate_label} raw_score={raw_score:.6f} "
            f"normalized_score={normalized_score:.6f} J_grasp={grasp_cost:.6f} "
            f"J_joint={limit_cost:.6f} J_motion={path_cost:.6f} J_total={total_cost:.6f}"
        )
        executable.append(
            ExecutableGrasp(
                grasp=grasp,
                grasp6d=grasp6d,
                pregrasp6d=pre6d,
                retreat6d=retreat6d,
                pregrasp_joints=pre.joints,
                grasp_joints=grasp_solution.joints,
                retreat_joints=retreat.joints,
                approach_joint_waypoints=approach_waypoints,
                retreat_joint_waypoints=retreat_waypoints,
                flip=flip,
                raw_score=raw_score,
                normalized_score=normalized_score,
                cost=total_cost,
            )
        )

    if selection_metrics is not None:
        selection_metrics.update(ik_feasible=len(executable),orientations_generated=len(pose_candidates),
            rejected_depth=skipped_depth,rejected_base_height=skipped_low,
            rejected_jaw_height=skipped_jaw,rejected_ik=skipped_ik)
    selected = best_validated_candidate(executable, path_validator, cancel_check=cancel_check, metrics=selection_metrics)
    if selection_metrics is not None:
        selection_metrics['selected_candidate']=next((f'rank={c[0]+1} flip={c[1]}'
            for c in pose_candidates if selected is not None and c[2] is selected.grasp),None)
    if candidate_diagnostics is not None:
        candidate_diagnostics.update(ik_feasible=len(executable),
            rejected_depth=skipped_depth,rejected_base_height=skipped_low,
            rejected_jaw_height=skipped_jaw,rejected_ik=skipped_ik)
        for item in candidate_diagnostics['orientations']:
            if item['status']=='awaiting_ik':item['status']='ik_feasible'
        candidate_diagnostics['selected']=None
        if selected is not None:
            for candidate in pose_candidates:
                if candidate[2] is selected.grasp:
                    candidate_diagnostics['selected']=f'rank={candidate[0]+1} flip={candidate[1]}'
                    break
    if selected is not None:
        report(
            f"[G] Selected rank cost={selected.cost:.6f} raw_score={selected.raw_score:.6f} "
            f"depth={float(selected.grasp.depth):.6f}m flip={int(selected.flip)}"
        )
        if robot_backend == "rars01":
            selected_tcp = grasp_driver.grasp_tcp_transform(float(selected.grasp.width))
            report(
                "[G] jaw center in End_link [m]: "
                f"{np.round(selected_tcp[:3, 3], 5).tolist()}"
            )
        return selected

    report(
        f"[G] No executable grasp: depth={skipped_depth} low_z={skipped_low} jaw_z={skipped_jaw} "
        f"ik_fail={skipped_ik} max_err={worst_err:.4f}"
    )
    return None

