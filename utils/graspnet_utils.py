## @file graspnet_utils.py
# @brief GraspNet helpers that sit above camera frames and YOLO detections.
"""GraspNet helpers that sit above camera frames and YOLO detections."""

from __future__ import annotations

import os
from pathlib import Path
import time
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np
try:
    import open3d as o3d
except ImportError:
    # Open3D does not publish a Linux ARM64 CPython 3.12 wheel.  It is only
    # used for the optional visualizer, never for GraspNet inference.
    o3d = None
import torch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype")

from utils.graspnet_paths import PROJECT_ROOT, GRASPNET_ROOT, prepare_graspnet_imports
# Compatibility exports for existing inference/GUI callers.
from utils.grasp_geometry import (
    nms_grasp_group, grasp_to_base_poses,
    graspnet_rotation_to_rars_tcp_rotation, graspnet_rotation_to_tcp_rotation,
    transform_graspnet_grasp_to_end_link_base_with_retreat,
    transform_grasp_pose_to_base_with_retreat,
)
DEFAULT_NUM_VIEW = 300
DEFAULT_VOXEL_SIZE = 0.01
DEFAULT_WARMUP_FRAMES = 20
DISPLAY_FLIP_X = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)


prepare_graspnet_imports()

try:
    from .yolo_utils import YoloDetection
except ImportError:  
    from yolo_utils import YoloDetection

from collision_detector import ModelFreeCollisionDetector  # noqa: E402
from data_utils import CameraInfo, create_point_cloud_from_depth_image  # noqa: E402
from graspnet import GraspNet, pred_decode  # noqa: E402
from graspnetAPI import Grasp, GraspGroup  # noqa: E402


## @brief Collect full-scene/target grasp results and observed cloud/diagnostics for one inference
#   frame.
@dataclass
class GraspNetFrameResult:
    grasps: GraspGroup
    pre_bbox_grasps: GraspGroup
    bbox_grasps: GraspGroup
    best: Optional[Grasp]
    status: str
    target_status: str
    detections: list[YoloDetection]
    selected_target: Optional[YoloDetection]
    o3d_cloud: Any | None
    raw_cloud: np.ndarray


## @brief Own the live cloud/grasp visualizer with a display-only frame transform.
class Open3DGraspWindow:
    ## @brief Create the observed-cloud/top-grasp visualizer and initialize its display geometry
    #   ownership.
    # @param title Window/status title used only by the visualization.
    # @param top_k Maximum number of ranked grasps retained or displayed by this component.
    # @throws RuntimeError Raised with `'Open3D is unavailable; start with --no-open3d'`.
    # @throws RuntimeError Raised with `'Open3D visualizer window could not be created'`.
    def __init__(self, title: str, top_k: int) -> None:
        if o3d is None:
            raise RuntimeError("Open3D is unavailable; start with --no-open3d")
        self._top_k = top_k
        self._vis = o3d.visualization.Visualizer()
        if not self._vis.create_window(title, width=1280, height=720):
            self._vis.destroy_window()
            raise RuntimeError("Open3D visualizer window could not be created")
        self._geometries = []
        self._initialized = False

    ## @brief Replace displayed scene and NMS-filtered top grasps after applying the
    #   visualization-only frame flip.
    # @param cloud Observed Open3D scene point cloud copied before the visualization-only frame
    #   flip.
    # @param grasps Network GraspGroup copied before NMS, top-K selection and the display-only
    #   frame transform.
    # @details Updates stored `_geometries`, `_initialized`.
    def update(self, cloud: o3d.geometry.PointCloud, grasps: GraspGroup) -> None:
        for geom in self._geometries:
            self._vis.remove_geometry(geom, reset_bounding_box=False)
        self._geometries = []

        cloud_vis = o3d.geometry.PointCloud(cloud)
        cloud_vis.transform(DISPLAY_FLIP_X)
        geometries = [cloud_vis]

        if len(grasps) > 0:
            grasps_vis = GraspGroup(grasps.grasp_group_array.copy())
            grasps_vis = nms_grasp_group(grasps_vis)
            grasps_vis.sort_by_score()
            grasps_vis = grasps_vis[: self._top_k]
            grasps_vis.transform(DISPLAY_FLIP_X)
            geometries.extend(grasps_vis.to_open3d_geometry_list())

        for geom in geometries:
            self._vis.add_geometry(geom, reset_bounding_box=not self._initialized)
        self._geometries = geometries
        self._initialized = True
        self.poll()

    ## @brief Service Open3D events and redraw the grasp visualization.
    # @return `alive` with declared type bool.
    def poll(self) -> bool:
        alive = self._vis.poll_events()
        self._vis.update_renderer()
        return alive

    ## @brief Release the resources owned by this component.
    def close(self) -> None:
        self._vis.destroy_window()


## @brief Copy the underlying grasp array into an independent GraspGroup.
# @param grasps Network GraspGroup whose underlying candidate array is copied.
# @return Result of `GraspGroup(grasps.grasp_group_array.copy())` as GraspGroup.
def copy_grasp_group(grasps: GraspGroup) -> GraspGroup:
    return GraspGroup(grasps.grasp_group_array.copy())


## @brief Return the grasp set used for Open3D diagnostics.
# @param result Frame inference result supplying the retained visualization grasp groups.
# @param mode Explicit control/calibration mode selected before the relevant operation.
# @return Depending on the accepted/rejected branch: `result.pre_bbox_grasps`,
#   `result.bbox_grasps`, `result.grasps`.
def visualization_grasps(result: GraspNetFrameResult, mode: str) -> GraspGroup:
    """Return the grasp set used for Open3D diagnostics."""
    if mode == "pre-bbox":
        return result.pre_bbox_grasps
    if mode == "bbox":
        return result.bbox_grasps
    return result.grasps


## @brief Resolve a checkpoint as absolute, project-relative or a named GraspNet checkpoint.
# @param checkpoint GraspNet checkpoint path or checkpoint name resolved against the model/project
#   roots.
# @param project_root Project root used to resolve SDK, model and configuration resources.
# @param graspnet_root Root directory of the configured GraspNet source tree and native packages.
# @return Depending on the accepted/rejected branch: `checkpoint_path`, `project_root /
#   checkpoint_path`, `graspnet_root / 'checkpoints' / checkpoint_path`.
def resolve_checkpoint_path(
    checkpoint: str,
    *,
    project_root: Path = PROJECT_ROOT,
    graspnet_root: Path = GRASPNET_ROOT,
) -> Path:
    checkpoint_path = Path(str(checkpoint)).expanduser()
    if checkpoint_path.is_absolute():
        return checkpoint_path
    if len(checkpoint_path.parts) > 1:
        return project_root / checkpoint_path
    return graspnet_root / "checkpoints" / checkpoint_path


## @brief Require CUDA, construct GraspNet and load its trained checkpoint in evaluation mode.
# @param checkpoint_path Trained GraspNet checkpoint file resolved before model construction.
# @param num_view Number of GraspNet approach-direction views used to construct the trained
#   network.
# @return `net` with declared type GraspNet.
# @throws RuntimeError Raised with `'GraspNet pointnet2 operators require CUDA, but torch.cuda is
#   unavailable.'`.
def build_net(checkpoint_path: str | Path, num_view: int = DEFAULT_NUM_VIEW) -> GraspNet:
    checkpoint_path = resolve_checkpoint_path(str(checkpoint_path))
    if not torch.cuda.is_available():
        raise RuntimeError("GraspNet pointnet2 operators require CUDA, but torch.cuda is unavailable.")

    net = GraspNet(
        input_feature_dim=0,
        num_view=num_view,
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.05,
        hmin=-0.02,
        hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False,
    )
    device = torch.device("cuda:0")
    net.to(device)

    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    print(f"Loaded checkpoint {checkpoint_path} (epoch: {checkpoint['epoch']})")
    return net


## @brief Back-project observed depth and build sampled CUDA network input with optional ROI
#   balancing.
# @param color_bgr Color image in BGR pixel order.
# @param depth_mm Measured depth image expressed in millimetres.
# @param K Camera intrinsic matrix, with focal lengths/principal point expressed in pixels.
# @param num_point Number of observed points sampled into each GraspNet inference input.
# @param min_depth_m Min depth m in metres in the operation declared coordinate frame.
# @param max_depth_m Max depth m in metres in the operation declared coordinate frame.
# @param visualize Whether to allocate the optional Open3D scene representation in addition to
#   model input.
# @param target_mask Observed target segmentation mask in the original image grid.
# @param mask_source Evidence label distinguishing measured segmentation from fallback mask
#   geometry.
# @param target_roi Measured target region and inference-input selection metadata.
# @param sampling_diagnostics Optional mutable ROI/target-balanced sampling counts and
#   observed-cloud bounds.
# @return Tuple containing `end_points`, `o3d_cloud`, `cloud_masked`.
# @throws RuntimeError Raised with `'No valid depth pixels in the configured depth range.'`.
# @throws ValueError Raised with `'TARGET_SAMPLING_REQUIRES_SEGMENTATION'`.
def build_end_points(
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    num_point: int,
    min_depth_m: float,
    max_depth_m: float,
    *, visualize: bool = True, target_mask=None, mask_source='unknown',
    target_roi=None, sampling_diagnostics=None,
) -> tuple[dict, Any | None, np.ndarray]:
    if color_bgr.shape[:2] != depth_mm.shape[:2]:
        depth_mm = cv2.resize(depth_mm, (color_bgr.shape[1], color_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

    min_mm = int(max(0.0, min_depth_m) * 1000.0)
    max_mm = int(max_depth_m * 1000.0)
    depth = depth_mm.astype(np.uint16, copy=False)
    mask = (depth > min_mm) & (depth < max_mm)
    if int(mask.sum()) == 0:
        raise RuntimeError("No valid depth pixels in the configured depth range.")

    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = depth.shape
    camera = CameraInfo(w, h, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), 1000.0)
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    cloud_masked = cloud[mask]
    color_masked = color_rgb[mask]

    pool = np.arange(len(cloud_masked))
    if target_roi is not None:
        from rars01_graspnet.graspnet_roi import inference_region
        pool, detail = inference_region(cloud_masked, mask, target_mask, mask_source, target_roi)
        if sampling_diagnostics is not None:
            sampling_diagnostics.update(detail)

    fraction = float((target_roi or {}).get('target_fraction', 0.))
    if fraction > 0:
        from rars01_graspnet.graspnet_roi import sample_target_balanced
        if mask_source != 'segmentation' or target_mask is None or np.asarray(target_mask).shape != mask.shape:
            raise ValueError('TARGET_SAMPLING_REQUIRES_SEGMENTATION')
        idxs, detail = sample_target_balanced(pool, np.asarray(target_mask, dtype=bool)[mask], num_point, fraction)
        if sampling_diagnostics is not None:
            sampling_diagnostics.update(detail)
    elif len(pool) >= num_point:
        idxs = np.random.choice(pool, num_point, replace=False)
    else:
        idxs = np.concatenate(
            [
                pool,
                np.random.choice(pool, num_point - len(pool), replace=True),
            ],
            axis=0,
        )

    end_points = {
        "point_clouds": torch.from_numpy(cloud_masked[idxs].astype(np.float32)[np.newaxis]).cuda(non_blocking=True),
        "cloud_colors": color_masked[idxs],
    }

    o3d_cloud = None
    if visualize and o3d is not None:
        o3d_cloud = o3d.geometry.PointCloud()
        o3d_cloud.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
        o3d_cloud.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
    return end_points, o3d_cloud, cloud_masked


## @brief Decode GraspNet output, apply depth/width adjustments and reject observed-cloud
#   collisions.
# @param net Loaded CUDA GraspNet model evaluated under Torch inference/no-gradient mode.
# @param end_points Prepared CUDA point-cloud tensor and associated colors passed to GraspNet
#   inference.
# @param raw_cloud Full observed metric XYZ cloud used for collision admission independently of
#   network sampling.
# @param collision_thresh Model-free occupied-volume collision threshold; nonpositive values
#   disable that filter.
# @param voxel_size Point-cloud voxel size in metres.
# @param diagnostics Mutable diagnostic record receiving rejection/solver evidence.
# @param minimum_grasp_depth_m Minimum grasp depth m in metres in the operation declared coordinate
#   frame.
# @param max_grasp_depth_m Max grasp depth m in metres in the operation declared coordinate frame.
# @param cloud_collision Optional configured native box or URDF convex-gripper collision model and
#   dimensions.
# @return Tuple containing `gg`, `{'decoded': decoded_count, 'pre_collision': decoded_count,
#   'depth_adjusted_count': changed, 'width_adjusted_count': width_changed, 'collision_removed':
#   collision_removed, 'final': len(gg)}`.
def infer_grasps(
    net: GraspNet,
    end_points: dict,
    raw_cloud: np.ndarray,
    collision_thresh: float,
    voxel_size: float = DEFAULT_VOXEL_SIZE,
    *, diagnostics: Optional[dict] = None,
    minimum_grasp_depth_m: float = 0.0, max_grasp_depth_m: Optional[float] = None,
    cloud_collision: Optional[dict] = None,
) -> tuple[GraspGroup, dict[str, int]]:
    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)

    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())
    if diagnostics is not None:diagnostics["decoded_grasps"] = gg.grasp_group_array.copy()
    from rars01_graspnet.grasp_depth import apply_depth_floor
    adjusted, changed = apply_depth_floor(gg.grasp_group_array,minimum_grasp_depth_m,max_grasp_depth_m)
    if diagnostics is not None:diagnostics["depth_adjusted_grasps"] = adjusted.copy()
    width_changed = 0
    if cloud_collision and cloud_collision.get('model') == 'graspnet_boxes':
        from rars01_graspnet.cloud_gripper_collision import validate_options
        from rars01_graspnet.graspnet_box_filter import apply_opening_inplace
        cloud_collision = validate_options(cloud_collision)
        # Depth adjustment already allocated and validated a private float64 array.
        width_changed = apply_opening_inplace(adjusted, gg.grasp_group_array[:, 1], cloud_collision)
        if diagnostics is not None:
            diagnostics['width_adjusted_grasps'] = adjusted.copy()
    gg = GraspGroup(adjusted)
    decoded_count = len(gg)
    collision_removed = 0
    if len(gg) > 0 and collision_thresh > 0:
        if cloud_collision and cloud_collision.get('model') == 'rars01_convex':
            from rars01_graspnet.cloud_gripper_collision import RarsCloudCollision
            detector = RarsCloudCollision(raw_cloud, voxel_size, cloud_collision)
            collision_mask, details = detector.evaluate(gg.grasp_group_array)
            if diagnostics is not None: diagnostics['cloud_collision_details'] = details
        else:
            detector = ModelFreeCollisionDetector(raw_cloud, voxel_size=voxel_size)
            if cloud_collision and cloud_collision.get('model') == 'graspnet_boxes':
                from rars01_graspnet.graspnet_box_filter import detect_boxes
                collision_mask = detect_boxes(detector, GraspGroup, gg.grasp_group_array, cloud_collision, collision_thresh)
            else:
                collision_mask = detector.detect(gg, approach_dist=0.05, collision_thresh=collision_thresh)
        collision_removed = int(np.count_nonzero(collision_mask))
        gg = gg[~collision_mask]

    return gg, {
        "decoded": decoded_count,
        "pre_collision": decoded_count,
        "depth_adjusted_count": changed,
        "width_adjusted_count": width_changed,
        "collision_removed": collision_removed,
        "final": len(gg),
    }


## @brief Keep positive-depth grasp centers projected inside the expanded image bounding box.
# @param grasps Network grasp candidates whose center translations are projected into the target
#   image box.
# @param bbox_xyxy Target XYXY bounding box in original-image pixels.
# @param K Camera intrinsic matrix, with focal lengths/principal point expressed in pixels.
# @param margin_px Margin px in image pixels.
# @param expand_ratio Bounding-box size multiplier, clamped to at least one before adding pixel
#   margin.
# @param image_shape Output image-grid dimensions used for clipping/restoring geometry.
# @return Depending on the accepted/rejected branch: `grasps`, `grasps[keep]`.
def filter_grasps_by_bbox(
    grasps: GraspGroup,
    bbox_xyxy: tuple[int, int, int, int],
    K: np.ndarray,
    *,
    margin_px: int = 0,
    expand_ratio: float = 1.0,
    image_shape: Optional[tuple[int, int]] = None,
) -> GraspGroup:
    if len(grasps) == 0:
        return grasps

    translations = np.asarray(grasps.translations, dtype=np.float64)
    z = translations[:, 2]
    valid_z = z > 1e-6
    u = np.full(len(grasps), np.nan, dtype=np.float64)
    v = np.full(len(grasps), np.nan, dtype=np.float64)
    u[valid_z] = float(K[0, 0]) * translations[valid_z, 0] / z[valid_z] + float(K[0, 2])
    v[valid_z] = float(K[1, 1]) * translations[valid_z, 1] / z[valid_z] + float(K[1, 2])

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    expand_ratio = max(1.0, float(expand_ratio))
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_w = 0.5 * max(1.0, x2 - x1) * expand_ratio
    half_h = 0.5 * max(1.0, y2 - y1) * expand_ratio
    x1 = int(round(cx - half_w)) - int(margin_px)
    y1 = int(round(cy - half_h)) - int(margin_px)
    x2 = int(round(cx + half_w)) + int(margin_px)
    y2 = int(round(cy + half_h)) + int(margin_px)
    if image_shape is not None:
        h, w = image_shape
        x1 = int(np.clip(x1, 0, max(0, w - 1)))
        x2 = int(np.clip(x2, 0, max(0, w - 1)))
        y1 = int(np.clip(y1, 0, max(0, h - 1)))
        y2 = int(np.clip(y2, 0, max(0, h - 1)))

    keep = valid_z & (u >= x1) & (u <= x2) & (v >= y1) & (v <= y2)
    return grasps[keep]


## @brief Reject physically oversized jaw widths while admitting and clamping one float32 boundary
#   spacing.
# @param grasps Network grasp candidates filtered by finite nonnegative physical jaw opening.
# @param max_width_m Max width m in metres in the operation declared coordinate frame.
# @return Depending on the accepted/rejected branch: `grasps`, `selected`.
def filter_grasps_by_width(grasps: GraspGroup, max_width_m: Optional[float]) -> GraspGroup:
    if max_width_m is None or len(grasps) == 0:
        return grasps
    # GraspNet emits float32: 0.1 becomes 0.10000000149. Admit only one
    # float32 spacing at the boundary, then clamp to the physical maximum.
    limit=float(max_width_m)
    widths=np.asarray(grasps.widths,dtype=np.float64)
    epsilon=abs(float(np.spacing(np.float32(limit))))
    selected=grasps[np.isfinite(widths) & (widths>=0.) & (widths<=limit+epsilon)]
    selected.grasp_group_array=np.asarray(selected.grasp_group_array,dtype=np.float64).copy()
    selected.widths=np.minimum(np.asarray(selected.widths,dtype=np.float64),limit)
    return selected


## @brief Keep grasps whose insertion depth does not exceed the optional metric limit.
# @param grasps Network grasp candidates filtered by their metric insertion depths.
# @param max_depth_m Max depth m in metres in the operation declared coordinate frame.
# @return Depending on the accepted/rejected branch: `grasps`, `grasps[np.asarray(grasps.depths,
#   dtype=np.float64) <= float(max_depth_m)]`.
def filter_grasps_by_depth(grasps: GraspGroup, max_depth_m: Optional[float]) -> GraspGroup:
    if max_depth_m is None or len(grasps) == 0:
        return grasps
    return grasps[np.asarray(grasps.depths, dtype=np.float64) <= float(max_depth_m)]




## @brief Apply geometric NMS and choose the remaining highest-score grasp.
# @param grasps Network grasp candidates ranked after geometric NMS.
# @return `ranked[0] if len(ranked) > 0 else None` with declared type Optional[Grasp]. Returns None
#   on the no-value branch.
def select_best_grasp(grasps: GraspGroup) -> Optional[Grasp]:
    if len(grasps) == 0:
        return None
    ranked = nms_grasp_group(grasps)
    ranked.sort_by_score()
    return ranked[0] if len(ranked) > 0 else None


## @brief Choose the highest-confidence exact or substring class match from YOLO detections.
# @param detections Normalized YOLO detection records considered for exact/substring target class
#   matching.
# @param target_class Requested target class, or None to use the available target-selection policy.
# @return Result of `max(candidates, key=lambda target: target.conf)` as Optional[YoloDetection].
#   Returns None on the no-value branch.
def select_target(detections: list[YoloDetection], target_class: Optional[str]) -> Optional[YoloDetection]:
    if not detections:
        return None
    candidates = detections
    if target_class:
        target_norm = target_class.casefold()
        exact = [target for target in detections if target.class_name.casefold() == target_norm]
        contains = [target for target in detections if target_norm in target.class_name.casefold()]
        candidates = exact or contains
    if not candidates:
        return None
    return max(candidates, key=lambda target: target.conf)


## @brief Format the selected target identity/confidence or a target-not-found message.
# @param selected Selected normalized YOLO target record, or None when no target matched.
# @param target_class Requested target class, or None to use the available target-selection policy.
# @return Depending on the accepted/rejected branch: `f'target={target_class or 'best'} not
#   found'`, `f'target={selected.class_name} {selected.conf:.2f}'`.
def selected_target_text(selected: Optional[YoloDetection], target_class: Optional[str]) -> str:
    if selected is None:
        return f"target={target_class or 'best'} not found"
    return f"target={selected.class_name} {selected.conf:.2f}"


## @brief Format target selection and total detection count for the live status display.
# @param selected Selected normalized YOLO target record, or None when no target matched.
# @param detections All normalized YOLO detections used to report the total detection count.
# @param target_class Requested target class, or None to use the available target-selection policy.
# @return Depending on the accepted/rejected branch: `f'target={selected.class_name}
#   {selected.conf:.2f} detections={len(detections)}'`, `f'target={target_class} not found
#   detections={len(detections)}'`, `f'target not found detections={len(detections)}'`.
def target_status_text(selected: Optional[YoloDetection], detections: list[YoloDetection], target_class: Optional[str]) -> str:
    if selected is not None:
        return f"target={selected.class_name} {selected.conf:.2f} detections={len(detections)}"
    if target_class:
        return f"target={target_class} not found detections={len(detections)}"
    return f"target not found detections={len(detections)}"


## @brief Draw all detection boxes and emphasize the selected target on an image copy.
# @param frame Original BGR image copied before detection boxes and labels are overlaid.
# @param detections Normalized YOLO detection records with original-grid boxes and confidence/class
#   labels.
# @param selected Selected YOLO target identity emphasized among the detection overlays, or None.
# @param target_class Requested target class, or None to use the available target-selection policy.
# @return `display` with declared type np.ndarray.
def draw_detections_overlay(
    frame: np.ndarray,
    detections: list[YoloDetection],
    selected: Optional[YoloDetection],
    target_class: Optional[str],
) -> np.ndarray:
    display = frame.copy()
    selected_key = None
    if selected is not None:
        selected_key = (selected.result_index, selected.detection_index)
    for target in detections:
        is_selected = selected_key == (target.result_index, target.detection_index)
        color = (0, 255, 80) if is_selected else (0, 185, 255)
        thickness = 3 if is_selected else 2
        x1, y1, x2, y2 = target.bbox_xyxy
        cv2.rectangle(display, (x1, y1), (x2, y2), color, thickness)
        label = f"{target.class_name} {target.conf:.2f}"
        if target_class and is_selected:
            label = f"TARGET {label}"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bg_y1 = max(0, y1 - label_size[1] - 8)
        cv2.rectangle(display, (x1, bg_y1), (x1 + label_size[0] + 8, y1), (0, 0, 0), -1)
        cv2.putText(display, label, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return display


## @brief Project a visible best grasp center and annotate its score and jaw opening.
# @param display Image receiving the projected best-grasp marker and annotation.
# @param grasp Optional highest-score network grasp whose camera center is projected on the image.
# @param K Camera intrinsic matrix, with focal lengths/principal point expressed in pixels.
def draw_best_grasp_projection(display: np.ndarray, grasp: Optional[Grasp], K: np.ndarray) -> None:
    if grasp is None:
        return
    x, y, z = [float(v) for v in grasp.translation]
    if z <= 1e-6:
        return
    u = int(round(float(K[0, 0]) * x / z + float(K[0, 2])))
    v = int(round(float(K[1, 1]) * y / z + float(K[1, 2])))
    if 0 <= u < display.shape[1] and 0 <= v < display.shape[0]:
        cv2.drawMarker(display, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
        label = f"best score={grasp.score:.2f} width={grasp.width * 100:.1f}cm"
        cv2.putText(display, label, (u + 10, max(24, v - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)




## @brief Draw operator controls, target state and optional frozen-frame state on an image copy.
# @param frame Original image copied before operator controls and status text are drawn.
# @param status Recorded status rows or mapping used to reconstruct mission evidence.
# @param target_status Prepared target identity/confidence or unavailable-target display text.
# @param frozen Whether the UI is showing an inference-frozen original capture.
# @param title Window/status title used only by the visualization.
# @return `display` with declared type np.ndarray.
def draw_status(
    frame: np.ndarray,
    status: str,
    target_status: str = "",
    frozen: bool = False,
    title: str = "GraspNet Full-Scene Demo",
) -> np.ndarray:
    display = frame.copy()
    lines = [
        title,
        "G/SPACE: infer   R: resume   Q/ESC: quit",
    ]
    if target_status:
        lines.append(target_status)
    lines.append(status)
    y = 28
    for line in lines:
        cv2.putText(display, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        y += 26
    if frozen:
        cv2.putText(display, "[FROZEN]", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
    return display


## @brief Infer one RGB-D scene and apply optional target, collision, width and depth filtering.
# @param net Loaded CUDA GraspNet inference model.
# @param color_bgr Color image in BGR pixel order.
# @param depth_mm Measured depth image expressed in millimetres.
# @param K Camera intrinsic matrix, with focal lengths/principal point expressed in pixels.
# @param num_point Number of observed points sampled into each GraspNet inference input.
# @param min_depth Minimum accepted observed camera-axis depth in metres.
# @param max_depth Maximum accepted observed camera-axis depth in metres.
# @param collision_thresh Model-free occupied-volume collision threshold; nonpositive values
#   disable that filter.
# @param voxel_size Point-cloud voxel size in metres.
# @param yolo_model Optional loaded YOLO detector; None requests full-scene grasp inference.
# @param yolo_opts Detector device, confidence, IoU and live-inference cadence settings.
# @param target_class Requested target class, or None to use the available target-selection policy.
# @param target_margin_px Target margin px in image pixels.
# @param target_expand_ratio Bounding-box size multiplier for associating grasp centers with the
#   selected target.
# @param max_grasp_width_m Max grasp width m in metres in the operation declared coordinate frame.
# @param max_grasp_depth_m Max grasp depth m in metres in the operation declared coordinate frame.
# @param minimum_grasp_depth_m Minimum grasp depth m in metres in the operation declared coordinate
#   frame.
# @param cloud_collision Optional configured native box or URDF convex-gripper collision model and
#   dimensions.
# @return Depending on the accepted/rejected branch: `GraspNetFrameResult(...)`.
def infer_frame(
    net: GraspNet,
    color_bgr: np.ndarray,
    depth_mm: np.ndarray,
    K: np.ndarray,
    *,
    num_point: int,
    min_depth: float,
    max_depth: float,
    collision_thresh: float,
    voxel_size: float = DEFAULT_VOXEL_SIZE,
    yolo_model: Optional[Any] = None,
    yolo_opts: Optional[dict[str, Any]] = None,
    target_class: Optional[str] = None,
    target_margin_px: int = 0,
    target_expand_ratio: float = 1.0,
    max_grasp_width_m: Optional[float] = None,
    max_grasp_depth_m: Optional[float] = None,
    minimum_grasp_depth_m: float = 0.0,
    cloud_collision: Optional[dict] = None,
) -> GraspNetFrameResult:
    try:
        from .yolo_utils import detect_objects
    except ImportError:
        from yolo_utils import detect_objects

    detections: list[YoloDetection] = []
    selected_target: Optional[YoloDetection] = None
    target_label = "full scene"

    if yolo_model is not None:
        _, detections = detect_objects(yolo_model, color_bgr, yolo_opts or {})
        selected_target = select_target(detections, target_class)
        if selected_target is None:
            target_status = target_status_text(selected_target, detections, target_class)
            empty = GraspGroup()
            return GraspNetFrameResult(
                grasps=empty,
                pre_bbox_grasps=empty,
                bbox_grasps=empty,
                best=None,
                status=f"inference skipped: {target_status}",
                target_status=target_status,
                detections=detections,
                selected_target=None,
                o3d_cloud=None,
                raw_cloud=np.empty((0, 3), dtype=np.float32),
            )
        target_label = f"{selected_target.class_name} {selected_target.conf:.2f}"

    tic = time.time()
    end_points, o3d_cloud, raw_cloud = build_end_points(color_bgr, depth_mm, K, num_point, min_depth, max_depth)
    grasps, counts = infer_grasps(net, end_points, raw_cloud, collision_thresh, voxel_size,
        minimum_grasp_depth_m=minimum_grasp_depth_m,max_grasp_depth_m=max_grasp_depth_m,cloud_collision=cloud_collision)
    pre_bbox_grasps = copy_grasp_group(grasps)
    if selected_target is not None:
        grasps = filter_grasps_by_bbox(
            grasps,
            selected_target.bbox_xyxy,
            K,
            margin_px=target_margin_px,
            expand_ratio=target_expand_ratio,
            image_shape=color_bgr.shape[:2],
        )
    bbox_grasps = copy_grasp_group(grasps)
    grasps = filter_grasps_by_width(grasps, max_grasp_width_m)
    grasps = filter_grasps_by_depth(grasps, max_grasp_depth_m)
    best = select_best_grasp(grasps)
    elapsed = time.time() - tic

    if yolo_model is None:
        status = f"grasps={len(grasps)} decoded={counts['decoded']} inference={elapsed:.2f}s"
        target_status = "YOLO disabled: full-scene GraspNet"
    else:
        status = (
            f"{target_label} grasps={len(grasps)}/{len(bbox_grasps)}/{len(pre_bbox_grasps)} decoded={counts['decoded']} "
            f"collide={counts['collision_removed']}/{counts['pre_collision']} inference={elapsed:.2f}s"
        )
        target_status = target_status_text(selected_target, detections, target_class)

    return GraspNetFrameResult(
        grasps=grasps,
        pre_bbox_grasps=pre_bbox_grasps,
        bbox_grasps=bbox_grasps,
        best=best,
        status=status,
        target_status=target_status,
        detections=detections,
        selected_target=selected_target,
        o3d_cloud=o3d_cloud,
        raw_cloud=raw_cloud,
    )
