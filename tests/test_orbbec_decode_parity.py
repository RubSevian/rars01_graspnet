## @file test_orbbec_decode_parity.py
# @brief Known RGB/Y16 conversions and original acquisition stamps, no SDK context.
"""Known RGB/Y16 conversions and original acquisition stamps, no SDK context."""
import sys,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from drivers.camera.orbbec_gemini2 import OrbbecGemini2
## @brief Provide the synthetic `__init__`, `get_data`, `get_width`, `get_height`, `get_format`,
#   `get_depth_scale` interface for orbbec decode parity regressions.
class Frame:
 ## @brief Initialize Frame with stored `data`, `depth`.
 # @param data Original encoded/color/depth buffer exposed by the fake SDK frame.
 # @param depth Whether the synthetic SDK frame represents depth rather than color data.
 def __init__(self,data,depth=False):self.data=data;self.depth=depth
 ## @brief Expose the fake SDK frame's original data buffer.
 # @return The stored `data` value.
 def get_data(self):return self.data
 ## @brief Return the synthetic SDK image width of three pixels.
 # @return The literal `3`.
 def get_width(self):return 3
 ## @brief Return the synthetic SDK image height of two pixels.
 # @return The literal `2`.
 def get_height(self):return 2
 ## @brief Return the fake SDK image-format identifier.
 # @return The literal `2`.
 def get_format(self):return 2
 ## @brief Return the synthetic depth-unit scale used by decode-parity checks.
 # @return The literal `0.5`.
 def get_depth_scale(self):return .5
 ## @brief Return a fixed SDK system timestamp in microseconds.
 # @return The literal `123456789`.
 def get_system_timestamp_us(self):return 123456789
 ## @brief Return a fixed original device timestamp in microseconds.
 # @return The literal `987654`.
 def get_timestamp_us(self):return 987654
 ## @brief Return a fixed SDK global acquisition timestamp in microseconds.
 # @return The literal `123406789`.
 def get_global_timestamp_us(self):return 123406789
## @brief Provide the synthetic `__init__`, `get_color_frame`, `get_depth_frame` interface for
#   orbbec decode parity regressions.
class Frames:
 ## @brief Initialize Frames with stored `color`, `depth`.
 def __init__(self):self.color=Frame(np.arange(18,dtype=np.uint8));self.depth=Frame(np.array([0,1,2,3,65534,65535],dtype=np.uint16),True)
 ## @brief Expose the synthetic color frame without decoding or copying it.
 # @return The stored `color` value.
 def get_color_frame(self):return self.color
 ## @brief Expose the synthetic depth frame without decoding or copying it.
 # @return The stored `depth` value.
 def get_depth_frame(self):return self.depth
## @brief Group the orbbec decode parity regression cases and their isolated fixtures.
class Tests(unittest.TestCase):
 ## @brief Verify request driven decoder preserves pixels units and timestamps.
 def test_request_driven_decoder_preserves_pixels_units_and_timestamps(self):
  c=OrbbecGemini2();f=Frames();c._pipeline=object()
  with patch.dict(sys.modules,{'pyorbbecsdk':types.SimpleNamespace(OBFormat=types.SimpleNamespace(MJPG=1,RGB=2))}):
   color,depth=c.decode_frames(f)
  np.testing.assert_array_equal(color,np.arange(18,dtype=np.uint8).reshape(2,3,3)[:,:,::-1])
  np.testing.assert_array_equal(depth,np.rint(f.depth.data.reshape(2,3)*.5).astype(np.uint16))
  self.assertEqual(c.last_frame_timing,c.frame_timing(f))
  self.assertEqual(c.last_frame_timing['color_system_ns']-c.last_frame_timing['color_global_ns'],50_000_000)
 ## @brief Verify alignment does not replace original capture time.
 def test_alignment_does_not_replace_original_capture_time(self):
  c=OrbbecGemini2();f=Frames();derived=Frames();c._pipeline=object()
  derived.color.get_global_timestamp_us=lambda:0;derived.depth.get_global_timestamp_us=lambda:0
  c._align_filter=types.SimpleNamespace(process=lambda _:derived)
  with patch.dict(sys.modules,{'pyorbbecsdk':types.SimpleNamespace(OBFormat=types.SimpleNamespace(MJPG=1,RGB=2))}):
   c.decode_frames(f)
  self.assertEqual(c.last_frame_timing['color_global_ns'],123406789000)
 ## @brief Verify unavailable global timestamp does not become receipt time.
 def test_unavailable_global_timestamp_does_not_become_receipt_time(self):
  f=Frames()
  ## @brief Simulate an SDK that cannot provide a global acquisition timestamp.
  # @throws RuntimeError Raised with `'global timestamp unsupported'`.
  def unavailable():raise RuntimeError('global timestamp unsupported')
  f.color.get_global_timestamp_us=unavailable
  timing=OrbbecGemini2.frame_timing(f)
  self.assertEqual(timing['color_global_ns'],0)
  self.assertEqual(timing['color_system_ns'],123456789000)
 ## @brief Verify acquisition returns owned original frameset without decode.
 def test_acquisition_returns_owned_original_frameset_without_decode(self):
  c=OrbbecGemini2();f=Frames();c._pending_frames=f;c._pipeline=object()
  self.assertIs(c.acquire_frames(),f);self.assertIsNone(c._pending_frames);self.assertIsNone(getattr(c,'last_frame_timing',None))
if __name__=='__main__':unittest.main()
