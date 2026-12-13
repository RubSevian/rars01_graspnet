## @file graspnet_box_filter.py
# @brief Configured SDK box approximation, without changing its occupancy criterion.
"""Configured SDK box approximation, without changing its occupancy criterion."""
import numpy as np


def apply_opening_inplace(adjusted, decoded_widths, options):
    """Set the opening on a validated private buffer and count at decoder precision."""
    opening = float(options['opening_width_m'])
    changed = int(np.count_nonzero(decoded_widths != opening))
    adjusted[:, 1] = opening
    return changed


## @brief Force the experimental opening, preserving raw network output separately.
# @param grasps Decoded N-by-17 candidate rows adjusted to the configured native collision-box
#   geometry.
# @param options Validated native box dimensions and maximum approach opening in metres.
# @return Tuple containing `result`, `changed`.
# @throws ValueError Raised with `'Expected finite Nx17 grasps'`.
def prepare_candidates(grasps, options):
    """Force the experimental opening, preserving raw network output separately."""
    result = np.asarray(grasps).copy()
    if result.ndim != 2 or result.shape[1] != 17 or not np.isfinite(result).all():
        raise ValueError('Expected finite Nx17 grasps')
    changed = apply_opening_inplace(result, result[:, 1], options)
    return result, changed


## @brief Use the existing SDK detector in small batches; height is filter-only.
# @param detector Native model-free detector whose finger dimensions are set before bounded
#   collision batches.
# @param group_type Native grasp-group constructor used for the bounded detector batch.
# @param grasps Decoded N-by-17 candidate rows checked against observed points using the native
#   boxes.
# @param options Validated finger length/thickness/height and approach distance for native box
#   collision.
# @param threshold Configured collision/qualification threshold consumed by the existing detector.
# @return Result of `np.asarray(rejected, dtype=bool)`.
def detect_boxes(detector, group_type, grasps, options, threshold):
    """Use the existing SDK detector in small batches; height is filter-only.

    The SDK couples palm thickness to finger thickness. Its normalized volume
    score and strict comparisons are intentionally preserved.
    """
    detector.finger_length = options['finger_length_m']
    detector.finger_width = options['finger_thickness_m']
    model = np.asarray(grasps).copy()
    model[:, 2] = options['finger_height_m']
    rejected = []
    for start in range(0, len(model), 8):
        rejected.extend(detector.detect(
            group_type(model[start:start + 8]),
            approach_dist=options['approach_distance_m'],
            collision_thresh=threshold).tolist())
    return np.asarray(rejected, dtype=bool)
