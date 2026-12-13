## @file test_worker_memory.py
# @brief No camera, model or robot: worker payload/lifecycle and preprocessing parity.
"""No camera, model or robot: worker payload/lifecycle and preprocessing parity."""
import ast
import importlib.util
import json
import pickle
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('memory_worker',ROOT/'utils/graspnet_worker.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)

## @brief Provide the synthetic `__init__` interface for worker memory regressions.
class Group:
    ## @brief Initialize Group with stored `grasp_group_array`.
    # @param array Array backing the synthetic group/worker value object.
    def __init__(self,array):self.grasp_group_array=array

## @brief Provide the synthetic `__init__`, `recv`, `send`, `close` interface for worker memory
#   regressions.
class Connection:
    ## @brief Initialize Connection with stored `requests`, `sent`, `closed`.
    # @param request Incoming ROS service request supplied by the existing service server.
    def __init__(self,request):self.requests=iter([request,{'type':'stop'}]);self.sent=[];self.closed=False
    ## @brief Consume the next queued worker-protocol request.
    # @return Result of `next(self.requests)`.
    def recv(self):return next(self.requests)
    ## @brief Capture an outgoing worker-protocol message in the fake connection.
    # @param value Value supplied to `self.sent.append`.
    def send(self,value):self.sent.append(value)
    ## @brief Record that the fake worker connection was closed.
    # @details Updates stored `closed`.
    def close(self):self.closed=True

## @brief Run the worker with synthetic inference to inspect output size, diagnostic copies and
#   error cleanup.
# @param diagnostics Mutable diagnostic record receiving rejection/solver evidence.
# @param n Value supplied to `np.arange(n * 17, dtype=np.float64).reshape`.
# @param crash Whether the isolated worker fixture should exit with the configured failure.
# @param minimum Minimum generated grasp width/depth qualification value used by the fixture.
# @param collision Whether the fixture enables the existing collision-filter path.
# @return `connection.sent[-1]`.
def exercise(diagnostics,n=10000,crash=False,minimum=0.,collision=None):
    array=np.arange(n*17,dtype=np.float64).reshape(n,17)
    ## @brief Require visualization-free preprocessing and optionally raise the synthetic failure.
    # @param args Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    # @param kwargs Mapping with inspected entries `visualize`.
    # @return Tuple containing `{}`, `None`, `np.zeros((8, 3))`.
    # @throws ValueError Raised with `'synthetic failure'`.
    def points(*args,**kwargs):
        assert kwargs['visualize'] is False
        if crash:raise ValueError('synthetic failure')
        return {},None,np.zeros((8,3))
    ## @brief Return synthetic grasps while checking depth/collision options and optional diagnostic
    #   snapshots.
    # @param diagnostics Mutable diagnostic record receiving rejection/solver evidence.
    # @param args Unused compatibility argument accepted to match the existing callback, adapter or
    #   regression-fixture signature.
    # @param kwargs Mapping with inspected entries `minimum_grasp_depth_m`, `cloud_collision`.
    # @return Tuple containing `Group(array)`, `{'decoded': n}`.
    def infer(*args,diagnostics=None,**kwargs):
        assert kwargs["minimum_grasp_depth_m"]==minimum
        assert kwargs["cloud_collision"]==collision
        if diagnostics is not None:diagnostics['decoded_grasps']=array.copy()
        return Group(array),{'decoded':n}
    fake=types.SimpleNamespace(build_net=lambda *a:object(),build_end_points=points,
        infer_grasps=infer,
        filter_grasps_by_bbox=lambda g,*a,**kw:Group(g.grasp_group_array[::2]),
        filter_grasps_by_width=lambda g,*a:Group(g.grasp_group_array[::2]),
        filter_grasps_by_depth=lambda g,*a:g)
    package=types.ModuleType('utils');package.graspnet_utils=fake
    request=dict(type='infer',color_bgr=np.zeros((4,4,3),np.uint8),depth_mm=np.ones((4,4),np.uint16),K=np.eye(3),num_point=10000,min_depth=.1,max_depth=1.,collision_thresh=.01,voxel_size=.01,bbox_xyxy=(0,0,4,4),target_margin_px=0,target_expand_ratio=1.,max_grasp_width_m=.1,max_grasp_depth_m=.1,minimum_grasp_depth_m=minimum,include_diagnostics=diagnostics,cloud_collision=collision)
    connection=Connection(request)
    with patch.dict(sys.modules,{'utils':package}):worker._worker_main(connection,'unused',300)
    assert connection.closed
    return connection.sent[-1]

## @brief Group the worker memory regression cases and their isolated fixtures.
class MemoryTests(unittest.TestCase):
    ## @brief Verify geometry config crosses worker boundary.
    def test_geometry_config_crosses_worker_boundary(self):
        options={'model':'rars01_convex','opening_width_m':.1}
        result=exercise(True,n=10,collision=options)
        self.assertEqual(result['filter_parameters']['cloud_collision'],options)

    ## @brief Verify depth floor is forwarded and reported.
    def test_depth_floor_is_forwarded_and_reported(self):
        result=exercise(True,n=10,minimum=.04)
        self.assertEqual(result["filter_parameters"]["minimum_grasp_depth_m"],.04)

    ## @brief Verify width roundoff is clamped but real oversize is rejected.
    def test_width_roundoff_is_clamped_but_real_oversize_is_rejected(self):
        source=ast.parse((ROOT/'utils/graspnet_utils.py').read_text())
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='filter_grasps_by_width')
        ## @brief Provide the synthetic `__init__`, `widths`, `widths`, `__len__`, `__getitem__`
        #   interface for worker memory regressions.
        class G:
            ## @brief Initialize Memory Tests.test width roundoff is clamped but real oversize is
            #   rejected.G with stored `grasp_group_array`.
            # @param widths Value supplied to `np.asarray`.
            def __init__(self,widths):self.grasp_group_array=np.asarray(widths,dtype=np.float32).reshape(-1,1)
            ## @brief Read or replace the synthetic group's jaw-width column for boundary-roundoff
            #   tests.
            # @return `self.grasp_group_array[:, 0]`.
            @property
            def widths(self):return self.grasp_group_array[:,0]
            ## @brief Read or replace the synthetic group's jaw-width column for boundary-roundoff
            #   tests.
            # @param value Synthetic jaw-width values assigned to the group's width column.
            @widths.setter
            def widths(self,value):self.grasp_group_array[:,0]=value
            ## @brief Read the number of retained Memory Tests.test width roundoff is clamped but
            #   real oversize is rejected.G entries.
            # @return Result of `len(self.widths)`.
            def __len__(self):return len(self.widths)
            ## @brief Read the selected item from this wrapper without changing its contents.
            # @param mask Target/selection mask aligned with the corresponding image or point grid.
            # @return Result of `G(self.widths[mask].copy())`.
            def __getitem__(self,mask):return G(self.widths[mask].copy())
        scope=dict(np=np,GraspGroup=G,Optional=__import__('typing').Optional)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'width_filter','exec'),scope)
        original=G([.096,float(np.float32(.1)),.100001,np.nan,-.01])
        result=scope['filter_grasps_by_width'](original,.1)
        np.testing.assert_array_equal(result.widths,[float(np.float32(.096)),.1])
        self.assertGreater(float(original.widths[1]),.1)

    ## @brief Verify selected grasps and counts identical without unused diagnostics.
    def test_selected_grasps_and_counts_identical_without_unused_diagnostics(self):
        for n in (0,100,10000):
            full=exercise(True,n);lean=exercise(False,n)
            np.testing.assert_array_equal(full['grasps'],lean['grasps'])
            self.assertEqual(full['counts'],lean['counts'])
            self.assertEqual(lean['filter_counts'],dict(decoded=n,after_cloud_collision=n,
                after_bbox=n//2,after_width=n//4,after_depth=n//4))
            self.assertEqual(lean['filter_parameters']['bbox_xyxy'],(0,0,4,4))
            self.assertNotIn('pre_bbox_grasps',lean);self.assertNotIn('bbox_grasps',lean)
            self.assertIn('pre_bbox_grasps',full);self.assertIn('bbox_grasps',full)
            self.assertNotIn('decoded_grasps',lean)
            np.testing.assert_array_equal(full['decoded_grasps'],np.arange(n*17).reshape(n,17))
    ## @brief Verify decoded snapshot is taken before cloud collision.
    def test_decoded_snapshot_is_taken_before_cloud_collision(self):
        from contextlib import nullcontext
        source=ast.parse((ROOT/'utils/graspnet_utils.py').read_text())
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='infer_grasps')
        array=np.arange(3*17,dtype=float).reshape(3,17)
        ## @brief Provide the synthetic `__len__`, `__getitem__` interface for worker memory
        #   regressions.
        class G(Group):
            ## @brief Read the number of retained Memory Tests.test decoded snapshot is taken before
            #   cloud collision.G entries.
            # @return Result of `len(self.grasp_group_array)`.
            def __len__(self):return len(self.grasp_group_array)
            ## @brief Read the selected item from this wrapper without changing its contents.
            # @param mask Target/selection mask aligned with the corresponding image or point grid.
            # @return Result of `G(self.grasp_group_array[mask])`.
            def __getitem__(self,mask):return G(self.grasp_group_array[mask])
        ## @brief Provide the synthetic `detach`, `cpu`, `numpy` interface for worker memory
        #   regressions.
        class Tensor:
            ## @brief Keep this fake decoded tensor detached without changing its backing fixture.
            # @return This component instance for context-managed use.
            def detach(self):return self
            ## @brief Keep this fake decoded tensor on its synthetic CPU path.
            # @return This component instance for context-managed use.
            def cpu(self):return self
            ## @brief Return an independent copy of the decoded fixture array.
            # @return Result of `array.copy()`.
            def numpy(self):return array.copy()
        detector=types.SimpleNamespace(detect=lambda *a,**kw:np.array([True,False,True]))
        scope=dict(np=np,torch=types.SimpleNamespace(no_grad=nullcontext),pred_decode=lambda _: [Tensor()],
            GraspNet=object,GraspGroup=G,DEFAULT_VOXEL_SIZE=.01,Optional=__import__('typing').Optional,
            ModelFreeCollisionDetector=lambda *a,**kw:detector)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'infer_grasps','exec'),scope)
        audit={}
        full,counts=scope['infer_grasps'](lambda x:x,{},np.zeros((4,3)),.01,diagnostics=audit)
        lean,lean_counts=scope['infer_grasps'](lambda x:x,{},np.zeros((4,3)),.01)
        np.testing.assert_array_equal(audit['decoded_grasps'],array)
        np.testing.assert_array_equal(full.grasp_group_array,array[1:2])
        np.testing.assert_array_equal(lean.grasp_group_array,full.grasp_group_array)
        self.assertEqual(counts,lean_counts);self.assertEqual(counts['collision_removed'],2)

    ## @brief Verify worker error closes pipe.
    def test_worker_error_closes_pipe(self):
        self.assertEqual(exercise(False,crash=True)['type'],'error')
    ## @brief Verify preprocessing numbers unchanged when visualizer skipped.
    def test_preprocessing_numbers_unchanged_when_visualizer_skipped(self):
        # Execute the actual production function without importing CUDA/SDK.
        source=ast.parse((ROOT/'utils/graspnet_utils.py').read_text())
        fn=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='build_end_points')
        fn.returns=None
        for arg in [*fn.args.args,*fn.args.kwonlyargs]:arg.annotation=None
        calls=[]
        ## @brief Provide the synthetic `__init__`, `cuda` interface for worker memory regressions.
        class Tensor:
            ## @brief Initialize Memory Tests.test preprocessing numbers unchanged when visualizer
            #   skipped.Tensor with stored `array`.
            # @param a NumPy array retained as the fake preprocessed tensor's backing storage.
            def __init__(self,a):self.array=a
            ## @brief Expose the fake preprocessed tensor's NumPy backing array instead of accessing
            #   CUDA.
            # @param kwargs Unused compatibility argument accepted to match the existing callback,
            #   adapter or regression-fixture signature.
            # @return The stored `array` value.
            def cuda(self,**kwargs):return self.array
        ## @brief Back-project synthetic depth to an organized metric cloud with fixed test focal
        #   length.
        # @param depth Object exposing `shape` used by this operation.
        # @param camera Unused compatibility argument accepted to match the existing callback,
        #   adapter or regression-fixture signature.
        # @param organized Unused compatibility argument accepted to match the existing callback,
        #   adapter or regression-fixture signature.
        # @return Result of `np.stack([x * z / 200, y * z / 200, z], axis=-1)`.
        def cloud(depth,camera,organized):
            y,x=np.indices(depth.shape);z=depth/1000.
            return np.stack([x*z/200,y*z/200,z],axis=-1)
        o3d=types.SimpleNamespace(geometry=types.SimpleNamespace(PointCloud=lambda:calls.append(1) or types.SimpleNamespace()),utility=types.SimpleNamespace(Vector3dVector=lambda a:a.copy()))
        import cv2
        scope=dict(np=np,cv2=cv2,torch=types.SimpleNamespace(from_numpy=Tensor),CameraInfo=lambda *a:object(),create_point_cloud_from_depth_image=cloud,o3d=o3d)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'production_build_end_points','exec'),scope)
        rng=np.random.default_rng(17);color=rng.integers(0,255,(80,120,3),dtype=np.uint8);depth=rng.integers(0,1000,(80,120),dtype=np.uint16)
        args=(color,depth,np.eye(3),10000,.1,1.)
        np.random.seed(17);full=scope['build_end_points'](*args)
        np.random.seed(17);lean=scope['build_end_points'](*args,visualize=False)
        self.assertEqual(len(calls),1);self.assertIsNone(lean[1]);self.assertIsNotNone(full[1])
        for key in full[0]:np.testing.assert_array_equal(full[0][key],lean[0][key])
        np.testing.assert_array_equal(full[2],lean[2])

if __name__=='__main__':unittest.main()
