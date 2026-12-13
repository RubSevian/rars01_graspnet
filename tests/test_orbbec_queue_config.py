## @file test_orbbec_queue_config.py
# @brief SDK XML and mocked lifecycle only; never creates a real SDK Context.
"""SDK XML and mocked lifecycle only; never creates a real SDK Context."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drivers.camera.orbbec_queue import SDKQueueConfig
from drivers.camera.orbbec_gemini2 import OrbbecGemini2

## @brief Group the orbbec queue config regression cases and their isolated fixtures.
class QueueTests(unittest.TestCase):
    ## @brief Verify only two queue values change and cleanup is repeatable.
    def test_only_two_queue_values_change_and_cleanup_is_repeatable(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source.xml';source.write_text('<Config><Memory><PipelineFrameQueueSize>10</PipelineFrameQueueSize><FrameProcessingBlockQueueSize>10</FrameProcessingBlockQueueSize><MaxFrameBufferSize>2048</MaxFrameBufferSize></Memory><Other>unchanged</Other></Config>')
            original=source.read_bytes()
            for size in (10,2,1):
                config=SDKQueueConfig(source,size);path=config.path;tree=ET.parse(path)
                self.assertEqual(tree.findtext('Memory/PipelineFrameQueueSize'),str(size))
                self.assertEqual(tree.findtext('Memory/FrameProcessingBlockQueueSize'),str(size))
                self.assertEqual(tree.findtext('Memory/MaxFrameBufferSize'),'2048')
                self.assertEqual(tree.findtext('Other'),'unchanged')
                self.assertEqual(source.read_bytes(),original)
                config.close();config.close();self.assertFalse(path.exists())
    ## @brief Verify invalid queue rejected before sdk.
    def test_invalid_queue_rejected_before_sdk(self):
        for size in (True,0,3,-1,'2'):
            with self.assertRaises(ValueError):OrbbecGemini2(sdk_queue_size=size)
    ## @brief Verify mock context device pipeline reopen and failure cleanup.
    def test_mock_context_device_pipeline_reopen_and_failure_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/'source.xml';source.write_text('<Config><Memory><PipelineFrameQueueSize>10</PipelineFrameQueueSize><FrameProcessingBlockQueueSize>10</FrameProcessingBlockQueueSize></Memory></Config>')
            paths=[];devices=[];device=object()
            ## @brief Provide the synthetic `__init__`, `query_devices`, `set_logger_severity`
            #   interface for orbbec queue config regressions.
            class Context:
                ## @brief Initialize Queue Tests.test mock context device pipeline reopen and
                #   failure cleanup.Context for the declared component contract.
                # @param path Input/output filesystem path used by the operation.
                def __init__(self,path=None):
                    if path:paths.append(Path(path));assert Path(path).is_file()
                ## @brief Expose the synthetic camera device through the SDK discovery interface.
                # @return Result of `types.SimpleNamespace(get_device_by_index=lambda i: device)`.
                def query_devices(self):return types.SimpleNamespace(get_device_by_index=lambda i:device)
                ## @brief Accept a camera logging setting without touching a real SDK context.
                # @param a Unused compatibility argument accepted to match the existing callback,
                #   adapter or regression-fixture signature.
                def set_logger_severity(self,*a):pass
            ## @brief Provide the synthetic `__init__`, `get_stream_profile_list`, `start`, `stop`,
            #   `get_camera_param` interface for orbbec queue config regressions.
            class Pipeline:
                ## @brief Initialize Queue Tests.test mock context device pipeline reopen and
                #   failure cleanup.Pipeline for the declared component contract.
                # @param d Value supplied to `devices.append`.
                def __init__(self,d=None):devices.append(d)
                ## @brief Return a sentinel stream-profile collection for mocked pipeline
                #   configuration.
                # @param a Unused compatibility argument accepted to match the existing callback,
                #   adapter or regression-fixture signature.
                # @return Result of `object()`.
                def get_stream_profile_list(self,*a):return object()
                ## @brief Accept mocked pipeline startup without accessing a camera.
                # @param a Unused compatibility argument accepted to match the existing callback,
                #   adapter or regression-fixture signature.
                def start(self,*a):pass
                ## @brief Accept mocked pipeline shutdown without accessing a camera.
                def stop(self):pass
                ## @brief Return fixed RGB intrinsics for the mocked Orbbec pipeline.
                # @return Result of
                #   `types.SimpleNamespace(rgb_intrinsic=types.SimpleNamespace(fx=500, fy=500,
                #   cx=320, cy=240))`.
                def get_camera_param(self):return types.SimpleNamespace(rgb_intrinsic=types.SimpleNamespace(fx=500,fy=500,cx=320,cy=240))
            ## @brief Provide the synthetic `enable_stream`, `set_frame_aggregate_output_mode`
            #   interface for orbbec queue config regressions.
            class Config:
                ## @brief Accept a mocked stream-profile selection without configuring camera
                #   hardware.
                # @param a Unused compatibility argument accepted to match the existing callback,
                #   adapter or regression-fixture signature.
                def enable_stream(self,*a):pass
                ## @brief Accept a mocked aggregate-frame mode without configuring camera hardware.
                # @param a Unused compatibility argument accepted to match the existing callback,
                #   adapter or regression-fixture signature.
                def set_frame_aggregate_output_mode(self,*a):pass
            sdk=types.ModuleType('pyorbbecsdk');sdk.__file__=str(Path(d)/'__init__.py')
            for k,v in dict(Context=Context,Pipeline=Pipeline,Config=Config,AlignFilter=lambda **kw:object(),OBSensorType=types.SimpleNamespace(COLOR_SENSOR=1,DEPTH_SENSOR=2),OBFormat=types.SimpleNamespace(MJPG=1,RGB=2,Y16=3),OBAlignMode=object(),OBFrameAggregateOutputMode=types.SimpleNamespace(FULL_FRAME_REQUIRE=1),OBStreamType=types.SimpleNamespace(COLOR_STREAM=1),OBLogSeverity=types.SimpleNamespace(FATAL=1)).items():setattr(sdk,k,v)
            camera=OrbbecGemini2(alignment='software',sdk_queue_size=2,sdk_config_path=str(source));camera._profile=lambda *a:object();camera._load_distortion=lambda:np.zeros(5)
            with patch.dict(sys.modules,{'pyorbbecsdk':sdk}):
                for _ in range(2):
                    camera.open();self.assertIs(camera._sdk_device,device);camera.close()
                    self.assertIsNone(camera._sdk_context);self.assertIsNone(camera._queue_config)
                    self.assertFalse(paths[-1].exists())
                ## @brief Provide the synthetic `__init__` interface for orbbec queue config
                #   regressions.
                class BrokenContext:
                    ## @brief Initialize Queue Tests.test mock context device pipeline reopen and
                    #   failure cleanup.Broken Context for the declared component contract.
                    # @param path Input/output filesystem path used by the operation.
                    # @throws RuntimeError Raised with `'synthetic SDK failure'`.
                    def __init__(self,path):paths.append(Path(path));raise RuntimeError('synthetic SDK failure')
                sdk.Context=BrokenContext
                with self.assertRaisesRegex(RuntimeError,'synthetic SDK'):camera.open()
                self.assertFalse(paths[-1].exists());self.assertIsNone(camera._queue_config)
            self.assertEqual(devices,[device,device])

if __name__=='__main__':unittest.main()
