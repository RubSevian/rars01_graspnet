## @file test_graspnet_box_filter.py
# @brief Configured boxes preserve SDK decisions and propagate opening through inference.
"""Configured boxes preserve SDK decisions and propagate opening through inference."""
from pathlib import Path
import numpy as np
import pytest
from rars01_graspnet.config import load_config
from rars01_graspnet.cloud_gripper_collision import validate_options
from rars01_graspnet.graspnet_box_filter import prepare_candidates, detect_boxes
ROOT=Path(__file__).resolve().parents[1]

## @brief Load the standard configured cloud-box filter options for regression checks.
# @return `load_config(ROOT / 'config/jetson_orin_nano.yaml')['graspnet']['cloud_collision']`.
def options():return load_config(ROOT/'config/jetson_orin_nano.yaml')['graspnet']['cloud_collision']
## @brief Construct a row of valid synthetic grasps spanning a bounded X interval.
# @param n Value supplied to `np.linspace`.
# @return `g`.
def grasps(n=19):
 g=np.zeros((n,17));g[:,1:4]=[.065,.02,.04];g[:,4:13]=np.eye(3).ravel();g[:,13]=np.linspace(-.1,.1,n);return g


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('capture', [True, False])
def test_counts_use_decoded_precision_without_changing_geometry(monkeypatch, dtype, capture):
    import torch
    from utils import graspnet_utils as gu

    raw = grasps(3).astype(dtype)
    for column, nominal in [(1, .10), (3, .04)]:
        x = dtype(nominal)
        raw[:, column] = [np.nextafter(x, dtype(0)), x, np.nextafter(x, dtype(1))]
    before = raw.copy()
    expected_depth = raw.astype(np.float64)
    expected_depth[:, 3] = np.maximum(expected_depth[:, 3], .04)
    expected_width = expected_depth.copy()
    expected_width[:, 1] = .10
    monkeypatch.setattr(gu, 'pred_decode', lambda _: [torch.from_numpy(raw)])
    diag = {} if capture else None
    out, counts = gu.infer_grasps(
        lambda x: x, {}, np.empty((0, 3)), 0., minimum_grasp_depth_m=.04,
        max_grasp_depth_m=.08, cloud_collision=options(), diagnostics=diag)
    assert counts['depth_adjusted_count'] == 1
    assert counts['width_adjusted_count'] == 2
    assert raw.tobytes() == before.tobytes()
    assert out.grasp_group_array.tobytes() == expected_width.tobytes()
    if capture:
        assert diag['decoded_grasps'].tobytes() == before.tobytes()
        assert diag['depth_adjusted_grasps'].tobytes() == expected_depth.tobytes()
        assert diag['width_adjusted_grasps'].tobytes() == expected_width.tobytes()


def test_empty_candidates_and_standalone_copy():
    from rars01_graspnet.grasp_depth import apply_depth_floor
    for size in (0, 2):
        raw = grasps(size).astype(np.float32)
        raw[:, 1] = .10
        depth, n_depth = apply_depth_floor(raw, .04, .08)
        width, n_width = prepare_candidates(raw, options())
        assert n_depth == n_width == 0
        assert not np.shares_memory(depth, raw) and not np.shares_memory(width, raw)
        assert depth.shape == width.shape == raw.shape


## @brief Verify batched boxes match original sdk exactly.
def test_batched_boxes_match_original_sdk_exactly():
 from utils import graspnet_utils as gu
 raw=grasps();backup=raw.copy();g,count=prepare_candidates(raw,options());assert count==len(raw)
 np.testing.assert_array_equal(raw,backup)
 points=np.random.default_rng(12).uniform([-.2,-.1,-.04],[.15,.1,.04],size=(2400,3))
 det=gu.ModelFreeCollisionDetector(points,voxel_size=.01)
 actual=detect_boxes(det,gu.GraspGroup,g,options(),.01)
 expected_g=g.copy();expected_g[:,2]=.03
 expected=det.detect(gu.GraspGroup(expected_g),approach_dist=.05,collision_thresh=.01)
 np.testing.assert_array_equal(actual,expected)
 np.testing.assert_array_equal(g[:,2],raw[:,2])
 assert not detect_boxes(det,gu.GraspGroup,g[:0],options(),.01).any()

## @brief Verify live infer preserves raw and forces opening even when filter disabled.
# @param monkeypatch Object exposing `setattr` used by this operation.
# @param threshold Configured collision/qualification threshold consumed by the existing detector.
@pytest.mark.parametrize('threshold',[.01,0.])
def test_live_infer_preserves_raw_and_forces_opening_even_when_filter_disabled(monkeypatch,threshold):
 import torch
 from utils import graspnet_utils as gu
 raw=grasps(2);monkeypatch.setattr(gu,'pred_decode',lambda _:[torch.from_numpy(raw)])
 diagnostics={}
 out,counts=gu.infer_grasps(lambda x:x,{},np.empty((0,3)),threshold,minimum_grasp_depth_m=.045,max_grasp_depth_m=.08,cloud_collision=options(),diagnostics=diagnostics)
 assert len(out)==2 and counts['width_adjusted_count']==2
 np.testing.assert_array_equal(diagnostics['decoded_grasps'],raw)
 np.testing.assert_array_equal(diagnostics['depth_adjusted_grasps'][:,1],raw[:,1])
 assert np.all(out.widths==.1) and np.all(out.depths==.045)
 assert np.all(out.heights==.02)

## @brief Verify bad dimensions rejected.
# @param key Parametrized cloud-box physical-dimension configuration key being invalidated.
# @param value Invalid physical-dimension value expected to trigger configuration rejection.
@pytest.mark.parametrize('key,value',[('finger_thickness_m',0),('finger_height_m',True),('finger_length_m',float('nan')),('opening_width_m',-.1),('approach_distance_m',None)])
def test_bad_dimensions_rejected(key,value):
 with pytest.raises(ValueError):validate_options(dict(options(),**{key:value}))
