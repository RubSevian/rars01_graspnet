## @file graspnet_roi.py
# @brief Local inference region in camera metres; never crops the collision cloud.
"""Local inference region in camera metres; never crops the collision cloud."""
import math
import numpy as np


## @brief Validate and normalize target-ROI enablement, spatial margin, quantiles and sampling
#   fraction.
# @param options Explicit algorithm/filter options for this operation.
# @return `cfg`.
# @throws ValueError Raised with `'graspnet.target_roi must be a mapping'`.
# @throws ValueError Raised with `'graspnet.target_roi.enabled must be boolean'`.
# @throws ValueError Raised with `'invalid graspnet.target_roi.' + key`.
# @throws ValueError Raised with `'invalid graspnet.target_roi bounds'`.
# @throws ValueError Raised with `'invalid graspnet.target_roi.target_fraction'`.
def validate_roi(options):
    if not isinstance(options, dict):
        raise ValueError('graspnet.target_roi must be a mapping')
    cfg = dict(enabled=False, margin_m=.12, lower_quantile=.01, upper_quantile=.99,
               target_fraction=0.)
    cfg.update(options)
    if type(cfg['enabled']) is not bool:
        raise ValueError('graspnet.target_roi.enabled must be boolean')
    for key in ('margin_m', 'lower_quantile', 'upper_quantile'):
        if type(cfg[key]) not in (int, float) or not math.isfinite(cfg[key]):
            raise ValueError('invalid graspnet.target_roi.' + key)
    if cfg['margin_m'] <= 0 or not 0 <= cfg['lower_quantile'] < cfg['upper_quantile'] <= 1:
        raise ValueError('invalid graspnet.target_roi bounds')
    fraction = cfg['target_fraction']
    if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError('invalid graspnet.target_roi.target_fraction')
    return cfg


## @brief Sample observed points; preserve unique coverage before padding small pools.
# @param pool Indices of observed points eligible for the bounded inference sample.
# @param target Target value/pose in the frame and model order declared by this operation.
# @param count Number of requested samples/items, subject to the function explicit bounds.
# @param fraction Required target-point fraction in the sampled network input, within (0, 1].
# @return Tuple containing `indices`, `dict(target_fraction_requested=float(fraction),
#   sampled_target_points=actual, sampled_context_points=count - actual,
#   sampled_target_fraction=actual / count, sampled_unique_points=unique_count,
#   target_quota_limited=bool(n_target != desired or unique_count < count))`.
# @throws ValueError Raised with `'INVALID_TARGET_SAMPLING'`.
# @throws ValueError Raised with `'TARGET_SAMPLING_NO_TARGET_POINTS'`.
def sample_target_balanced(pool, target, count, fraction):
    """Sample observed points; preserve unique coverage before padding small pools.

    A sparse object/context pool caps the quota; diagnostics expose the actual
    fraction. Only pools smaller than count repeat points, as in legacy sampling.
    """
    pool = np.asarray(pool)
    target = np.asarray(target, dtype=bool)
    if count <= 0 or not len(pool) or not 0 < fraction <= 1:
        raise ValueError('INVALID_TARGET_SAMPLING')
    foreground = pool[target[pool]]
    background = pool[~target[pool]]
    if not len(foreground):
        raise ValueError('TARGET_SAMPLING_NO_TARGET_POINTS')
    unique_count = min(count, len(pool))
    desired = int(round(count * fraction))
    n_target = min(max(desired, unique_count-len(background)), len(foreground), unique_count)
    indices = np.concatenate([
        np.random.choice(foreground, n_target, replace=False),
        np.random.choice(background, unique_count-n_target, replace=False),
    ])
    if unique_count < count:
        indices = np.concatenate([indices, np.random.choice(pool, count-unique_count, replace=True)])
    np.random.shuffle(indices)
    actual = int(target[indices].sum())
    return indices, dict(target_fraction_requested=float(fraction),
        sampled_target_points=actual, sampled_context_points=count-actual,
        sampled_target_fraction=actual/count, sampled_unique_points=unique_count,
        target_quota_limited=bool(n_target != desired or unique_count < count))


## @brief Select a quantile-bounded metric inference region from observed segmentation depth points.
# @param points Observed metric XYZ point rows indexed by the original-image depth-validity mask.
# @param valid_depth Original-image boolean depth-validity mask indexing rows in the observed point
#   cloud.
# @param target_mask Observed target segmentation mask in the original image grid.
# @param mask_source Evidence label distinguishing measured segmentation from fallback mask
#   geometry.
# @param options Explicit algorithm/filter options for this operation.
# @return Tuple of eligible observed-point indices and ROI diagnostics; when disabled all original
#   point indices are returned.
# @throws ValueError Raised with `'TARGET_ROI_REQUIRES_SEGMENTATION'`.
# @throws ValueError Raised with `'TARGET_ROI_INVALID_MASK'`.
# @throws ValueError Raised with `'TARGET_ROI_NO_VALID_DEPTH'`.
# @throws ValueError Raised with `'TARGET_ROI_EMPTY'`.
def inference_region(points, valid_depth, target_mask, mask_source, options):
    cfg = validate_roi(options)
    if not cfg['enabled']:
        return np.arange(len(points)), dict(enabled=False, full_cloud_points=len(points), pool_points=len(points))
    if mask_source != 'segmentation' or target_mask is None:
        raise ValueError('TARGET_ROI_REQUIRES_SEGMENTATION')
    mask = np.asarray(target_mask)
    if mask.shape != valid_depth.shape or not np.isfinite(mask).all():
        raise ValueError('TARGET_ROI_INVALID_MASK')
    target = mask.astype(bool)[valid_depth]
    target_points = points[target]
    if not len(target_points):
        raise ValueError('TARGET_ROI_NO_VALID_DEPTH')
    lo, hi = np.quantile(target_points, [cfg['lower_quantile'], cfg['upper_quantile']], axis=0)
    lo -= cfg['margin_m']
    hi += cfg['margin_m']
    ids = np.flatnonzero(((points >= lo) & (points <= hi)).all(axis=1))
    if not len(ids):
        raise ValueError('TARGET_ROI_EMPTY')
    return ids, dict(cfg, full_cloud_points=len(points), pool_points=len(ids),
                     target_points=int(target.sum()), bounds_camera_m=[lo.tolist(), hi.tolist()])
