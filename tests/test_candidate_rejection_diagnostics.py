## @file test_candidate_rejection_diagnostics.py
# @brief Candidate rejection reasons; synthetic candidates, no camera or motor IO.
"""Candidate rejection reasons; synthetic candidates, no camera or motor IO."""
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from rars01_graspnet.real_grasp_selection import _select_executable_grasp


## @brief Run candidate admission with synthetic joint bounds while retaining rejection diagnostics.
# @param ranked Candidate sequence in the explicit cost/rank order under test.
# @param diagnostics Mutable diagnostic record receiving rejection/solver evidence.
# @return Result of `_select_executable_grasp(SimpleNamespace(current_joints=lambda: np.zeros(6),
#   joint_limits=lambda: (np.full(6, -3.0), np.full(6, 3.0))), SimpleNamespace(current_joints=lambda:
#   np.zeros(6)), None, np.eye(4), 0.1, 0.1, 0.0, 0.1, 0.0, 0.0, 'rars01', False, False, np.zeros(3),
#   16, {}, dict(weight_grasp=1.0, weight_joint=1.0, weight_motion=1.0, motion_normalization=1.0),
#   rejection_diagnostics=diagnostics)`.
def select(ranked, diagnostics):
    with patch('rars01_graspnet.real_grasp_selection._rank_grasps', return_value=ranked):
        return _select_executable_grasp(
            SimpleNamespace(current_joints=lambda:np.zeros(6),joint_limits=lambda:(np.full(6,-3.),np.full(6,3.))),
            SimpleNamespace(current_joints=lambda:np.zeros(6)), None, np.eye(4),
            .1,.1,0.,.1,0.,0.,'rars01',False,False,np.zeros(3),16,{},
            dict(weight_grasp=1.,weight_joint=1.,weight_motion=1.,motion_normalization=1.),
            rejection_diagnostics=diagnostics)


## @brief Verify empty candidates are not reported as unreachable.
def test_empty_candidates_are_not_reported_as_unreachable():
    diagnostics=[]
    assert select([],diagnostics) is None
    assert diagnostics==[dict(reason='NO_CANDIDATES')]


## @brief Verify excessive depth is reported before ik.
def test_excessive_depth_is_reported_before_ik():
    ## @brief Define the Ranked sentinel/value used by candidate rejection diagnostics regressions.
    class Ranked(list):
        scores=np.array([.9])
    diagnostics=[]
    assert select(Ranked([SimpleNamespace(depth=.2)]),diagnostics) is None
    assert diagnostics==[dict(reason='DEPTH_LIMIT',rank=1,measured_m=.2,limit_m=.1)]


## @brief Verify go2 negative height reaches ik but default filters still reject.
def test_go2_negative_height_reaches_ik_but_default_filters_still_reject():
    import pytest
    ## @brief Define the Reached IK sentinel/value used by candidate rejection diagnostics
    #   regressions.
    class ReachedIK(Exception):pass
    ## @brief Raise a sentinel proving that height admission reached the IK stage.
    # @param a Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    # @param k Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    # @throws ReachedIK Raised with the explicit error branch.
    def solve(*a,**k):raise ReachedIK()
    ## @brief Define the Ranked sentinel/value used by candidate rejection diagnostics regressions.
    class Ranked(list):scores=np.array([.9])
    candidate=SimpleNamespace(depth=.02,width=.06,score=.9,translation=np.zeros(3),rotation_matrix=np.eye(3))
    driver=SimpleNamespace(grasp_tcp_transform=lambda width:np.eye(4),minimum_jaw_height=lambda *a:-.2)
    ik=SimpleNamespace(current_joints=lambda:np.zeros(6),joint_limits=lambda:(np.full(6,-3.),np.full(6,3.)),solve=solve)
    for z in (-.105,.1):
        pose=(0.,0.,z,0.,0.,0.)
        with patch('rars01_graspnet.real_grasp_selection._rank_grasps',return_value=Ranked([candidate])), patch('rars01_graspnet.real_grasp_selection.grasp_geometry.grasp_to_base_poses',return_value=(pose,pose,pose)):
            args=(ik,driver,None,np.eye(4),.1,.1,0.,.1,0.,.02,'rars01',False,False,np.zeros(3),16,{},dict(weight_grasp=1.,weight_joint=1.,weight_motion=1.,motion_normalization=1.))
            diagnostics=[]
            assert _select_executable_grasp(*args,rejection_diagnostics=diagnostics) is None
            assert diagnostics[0]['reason']==('BASE_HEIGHT_LIMIT' if z<0 else 'JAW_HEIGHT_LIMIT')
            with pytest.raises(ReachedIK):
                _select_executable_grasp(*args,local_height_filters_enabled=False)
            with pytest.raises(ValueError,match='boolean'):
                _select_executable_grasp(*args,local_height_filters_enabled='false')
