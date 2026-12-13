## @file grasp_depth.py
# @brief Depth adjustment before any grasp collision or target-membership filtering.
"""Depth adjustment before any grasp collision or target-membership filtering."""
import numpy as np


## @brief Raise insertion depths and count subminimum rows at the decoder's precision.
# @param grasps Finite N-by-17 decoded grasp rows whose insertion-depth column is copied and
#   raised.
# @param minimum_m Minimum m in metres in the operation declared coordinate frame.
# @param maximum_m Maximum m in metres in the operation declared coordinate frame.
# @return Tuple of an independent float64 N-by-17 grasp array and the number of insertion-depth
#   values below the nominal minimum in the input dtype.
# @throws ValueError Raised with `'minimum_grasp_depth_m must be finite and non-negative'`.
# @throws ValueError Raised with `'minimum_grasp_depth_m exceeds valid max_grasp_depth_m'`.
# @throws ValueError Raised with `'invalid decoded grasp array'`.
def apply_depth_floor(grasps, minimum_m=0., maximum_m=None):
    minimum=float(minimum_m)
    if not np.isfinite(minimum) or minimum<0:
        raise ValueError('minimum_grasp_depth_m must be finite and non-negative')
    if maximum_m is not None:
        maximum=float(maximum_m)
        if not np.isfinite(maximum) or maximum<=0 or minimum>maximum:
            raise ValueError('minimum_grasp_depth_m exceeds valid max_grasp_depth_m')
    original=np.asarray(grasps)
    if original.ndim!=2 or original.shape[1]!=17 or not np.isfinite(original).all() or np.any(original[:,3]<0):
        raise ValueError('invalid decoded grasp array')
    # A decoded float32 40 mm is slightly below float64 0.04. Only the
    # diagnostic uses input precision. Keep the actual floor in float64.
    changed=int(np.count_nonzero(original[:,3] < minimum))
    result=original.astype(np.float64,copy=True)
    np.maximum(result[:,3],minimum,out=result[:,3])
    return result,changed
