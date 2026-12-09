## @file orbbec_gemini2.py
# @brief Orbbec Gemini 2 camera driver.
"""Orbbec Gemini 2 camera driver.

OrbbecGemini2:
  open() / close(): manage the pyorbbecsdk pipeline.
  get_frame(): return aligned BGR and depth-mm frames.
  K / D: camera matrix and distortion coefficients.
"""
from __future__ import annotations

import os
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Tuple

from .base import CameraDriver, CameraFrameError


## @brief Expose original Orbbec frames, calibrated image decoding and bounded SDK queues.
class OrbbecGemini2(CameraDriver):
    """Orbbec Gemini 2 RGB-D camera driver."""

    ## @brief Validate Orbbec stream/alignment/queue settings and initialize unopened SDK resources.
    # @param width Image width in pixels.
    # @param height Image height in pixels.
    # @param fps Requested camera acquisition frequency in frames per second.
    # @param calib_dir Optional directory containing the camera's saved intrinsic/distortion
    #   calibration.
    # @param alignment Explicit requested depth-to-color alignment policy.
    # @param sdk_queue_size Optional bounded Orbbec queue-size experiment; only 1, 2 or 10 frames
    #   are accepted.
    # @param sdk_config_path Source Orbbec SDK XML used to create the owned temporary queue
    #   configuration.
    # @throws ValueError Raised with `'Orbbec alignment must be auto, hardware, or software'`.
    # @throws ValueError Raised with `'SDK queue experiment requires1,2 or10'`.
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        calib_dir: Optional[str] = None,
        alignment: str = "auto",
        sdk_queue_size: Optional[int] = None,
        sdk_config_path: Optional[str] = None,
    ) -> None:
        self._w = width
        self._h = height
        self._fps = fps
        self._calib_dir = Path(calib_dir) if calib_dir else None
        self._alignment = str(alignment).lower()
        if self._alignment not in ("auto", "hardware", "software"):
            raise ValueError("Orbbec alignment must be auto, hardware, or software")

        if sdk_queue_size is not None and (type(sdk_queue_size) is not int or sdk_queue_size not in (1,2,10)):
            raise ValueError("SDK queue experiment requires1,2 or10")
        self._sdk_queue_size=sdk_queue_size;self._sdk_config_path=sdk_config_path
        self._sdk_context=None;self._sdk_device=None;self._queue_config=None
        self._pipeline = None
        self._align_filter = None
        self._pending_frames = None
        self.active_alignment: Optional[str] = None
        self._depth_scale_mm: float = 1.0
        self._K: Optional[np.ndarray] = None
        self._D: Optional[np.ndarray] = None
        self._aruco = None
        self._reset_frame_failures()

    # Lifecycle

    ## @brief Open the camera pipeline.
    # @details Updates stored `_queue_config`, `_sdk_context`, `_sdk_device`, `_pipeline`,
    #   `active_alignment`, `_pending_frames`.
    # @details Invokes `self._pipeline.start` on the owned/configured resources.
    # @throws RuntimeError Raised with `f'pyorbbecsdk is not installed: {e}'`.
    # @throws RuntimeError Raised with `f'Orbbec camera not found: {e}\n  Check USB connection and
    #   udev permissions.\n  Permission quick fix: sudo chmod a+rw /dev/bus/usb/*/*'`.
    # @throws RuntimeError Raised with `'Gemini 336 has no hardware-D2C profile for the requested
    #   stream; set camera.alignment to auto or software'`.
    # @throws RuntimeError Raised with `'Hardware D2C started but produced no RGB-D frames'`.
    def open(self) -> None:
        """Open the camera pipeline."""
        # Import first so native load errors stay visible.
        try:
            from pyorbbecsdk import (
                AlignFilter, Pipeline, Config,
                OBSensorType, OBFormat, OBAlignMode,
                OBFrameAggregateOutputMode, OBStreamType,
                Context,
            )
        except ImportError as e:
            raise RuntimeError(f"pyorbbecsdk is not installed: {e}") from e

        # Opt-in only: preserve the installed SDK config except two queue sizes.
        # Keep context/device/XML alive across pipeline software-D2C fallback.
        if self._sdk_queue_size is not None:
            import pyorbbecsdk
            from .orbbec_queue import SDKQueueConfig
            source=self._sdk_config_path or str(Path(pyorbbecsdk.__file__).with_name('OrbbecSDKConfig.xml'))
            try:
                self._queue_config=SDKQueueConfig(source,self._sdk_queue_size)
                self._sdk_context=Context(str(self._queue_config.path))
                self._sdk_device=self._sdk_context.query_devices().get_device_by_index(0)
            except BaseException:
                self.close()
                raise

        # Silence noisy native logs during SDK initialization.
        devnull = os.open(os.devnull, os.O_WRONLY)
        saved = os.dup(2)
        os.dup2(devnull, 2)
        os.close(devnull)

        try:
            try:
                from pyorbbecsdk import OBLogSeverity
                (self._sdk_context or Context()).set_logger_severity(OBLogSeverity.FATAL)
            except Exception:
                pass

            try:
                self._pipeline = Pipeline(self._sdk_device) if self._sdk_device is not None else Pipeline()
            except Exception as e:
                raise RuntimeError(
                    f"Orbbec camera not found: {e}\n"
                    "  Check USB connection and udev permissions.\n"
                    "  Permission quick fix: sudo chmod a+rw /dev/bus/usb/*/*"
                ) from e

            cfg = None
            if self._alignment in ("auto", "hardware"):
                cfg = self._hardware_d2c_config(Config, OBAlignMode, OBFormat, OBSensorType)
                if cfg is None and self._alignment == "hardware":
                    raise RuntimeError(
                        "Gemini 336 has no hardware-D2C profile for the requested stream; "
                        "set camera.alignment to auto or software"
                    )

            use_software = cfg is None
            if cfg is not None:
                try:
                    self._pipeline.enable_frame_sync()
                except Exception as exc:
                    print(f"[OrbbecGemini2] Frame sync warning: {exc}")
                self._pipeline.start(cfg)
                self.active_alignment = "hardware"
                for _ in range(3):
                    self._pending_frames = self._pipeline.wait_for_frames(1000)
                    if self._pending_frames is not None:
                        break
                if self._pending_frames is None:
                    if self._alignment == "hardware":
                        self._pipeline.stop()
                        raise RuntimeError("Hardware D2C started but produced no RGB-D frames")
                    print("[OrbbecGemini2] Hardware D2C produced no frames; using software")
                    self._pipeline.stop()
                    self._pipeline = Pipeline(self._sdk_device) if self._sdk_device is not None else Pipeline()
                    use_software = True

            if use_software:
                cfg = Config()
                color_profiles = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
                color_profile = self._profile(
                    color_profiles, (OBFormat.MJPG, OBFormat.RGB)
                )
                depth_profiles = self._pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
                depth_profile = self._profile(depth_profiles, (OBFormat.Y16,))
                cfg.enable_stream(color_profile)
                cfg.enable_stream(depth_profile)
                try:
                    cfg.set_frame_aggregate_output_mode(
                        OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE
                    )
                except Exception:
                    pass
                self._align_filter = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
                self._pipeline.start(cfg)
                self.active_alignment = "software"

            print(f"[OrbbecGemini2] D2C alignment: {self.active_alignment}")
            self._reset_frame_failures()

            # Intrinsics from SDK
            intr = self._pipeline.get_camera_param().rgb_intrinsic
            self._K = np.array([
                [intr.fx, 0,       intr.cx],
                [0,       intr.fy, intr.cy],
                [0,       0,       1      ],
            ], dtype=np.float64)

            # Distortion
            self._D = self._load_distortion()

        finally:
            os.dup2(saved, 2)
            os.close(saved)

    ## @brief Stop the owned Orbbec SDK pipeline and release stream resources.
    # @details Updates stored `_pipeline`, `_align_filter`, `_pending_frames`, `active_alignment`,
    #   `_sdk_device`, `_sdk_context`.
    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:
                pass
            self._pipeline = None
        self._align_filter = None
        self._pending_frames = None
        self.active_alignment = None
        self._sdk_device=None;self._sdk_context=None
        if self._queue_config is not None:self._queue_config.close()
        self._queue_config=None

    # Frames

    ## @brief Own one unprocessed SDK frameset; no alignment or image conversion.
    # @return `frames if frames is not None else self._pipeline.wait_for_frames(500)`. Returns None
    #   on the no-value branch.
    # @details Updates stored `_pending_frames`.
    def acquire_frames(self):
        """Own one unprocessed SDK frameset; no alignment or image conversion."""
        if self._pipeline is None:
            return None
        frames = self._pending_frames
        self._pending_frames = None
        return frames if frames is not None else self._pipeline.wait_for_frames(500)

    ## @brief Extract original SDK timing fields from an owned frameset.
    # @param frames Owned original camera frameset or requested frame count, according to the call
    #   site.
    # @return Mapping containing `color_system_ns`, `depth_system_ns`, `color_device_us`,
    #   `depth_device_us`, `color_global_ns`, `depth_global_ns`. Returns None on the no-value branch.
    @staticmethod
    def frame_timing(frames):
        if frames is None:
            return None
        try:
            cf,df=frames.get_color_frame(),frames.get_depth_frame()
            if cf is None or df is None:return None
            ## @brief Read the SDK global acquisition timestamp in nanoseconds, using zero when
            #   unavailable.
            # @param frame Original SDK frame supplying an optional global acquisition timestamp in
            #   microseconds.
            # @return Depending on the accepted/rejected branch:
            #   `int(frame.get_global_timestamp_us()) * 1000`, `0`.
            def global_stamp(frame):
                try:return int(frame.get_global_timestamp_us())*1000
                except (AttributeError,RuntimeError,TypeError,ValueError):return 0
            return dict(color_system_ns=int(cf.get_system_timestamp_us())*1000,
                depth_system_ns=int(df.get_system_timestamp_us())*1000,
                color_device_us=int(cf.get_timestamp_us()),depth_device_us=int(df.get_timestamp_us()),
                color_global_ns=global_stamp(cf),depth_global_ns=global_stamp(df))
        except (AttributeError,TypeError,ValueError):
            return None

    ## @brief Acquire and decode one aligned color/depth pair from the current pipeline.
    # @return Depending on the accepted/rejected branch: `self.decode_frames(...)`, `tuple(None,
    #   None)`.
    # @details Updates stored `last_frame_timing`.
    def get_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        # Legacy synchronous interface, using exactly the same decoder as the
        # request-driven mission pump. No shared SDK/global configuration.
        try:
            return self.decode_frames(self.acquire_frames())
        except CameraFrameError:
            raise
        except Exception as exc:
            self.last_frame_timing=None
            self._record_frame_failure(str(exc))
            return None,None

    ## @brief Decode one owned SDK frameset while retaining its original timing metadata.
    # @param frames Owned original camera frameset or requested frame count, according to the call
    #   site.
    # @return Depending on the accepted/rejected branch: `tuple(None, None)`, `tuple(color_bgr,
    #   depth_mm)`.
    # @details Updates stored `last_frame_timing`, `_depth_scale_mm`.
    def decode_frames(self, frames) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        self.last_frame_timing = None
        if self._pipeline is None:
            return None, None
        try:
            from pyorbbecsdk import OBFormat
            if frames is None:
                self._record_frame_failure("wait_for_frames timeout")
                return None, None
            # Read metadata before software alignment can create derived frames.
            # Processing changes the pixels' geometry, never their capture time.
            source_timing=self.frame_timing(frames)
            if self._align_filter is not None:
                frames = self._align_filter.process(frames)
                if frames is None:
                    self._record_frame_failure("software D2C returned no frames")
                    return None, None

            color_bgr = None
            cf = frames.get_color_frame()
            if cf is not None:
                w, h = cf.get_width(), cf.get_height()
                raw = np.asanyarray(cf.get_data(), dtype=np.uint8)
                fmt = cf.get_format()
                try:
                    if fmt == OBFormat.MJPG:
                        color_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    elif fmt == OBFormat.RGB:
                        color_bgr = cv2.cvtColor(raw.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
                    else:
                        color_bgr = raw.reshape(h, w, 3)
                except Exception:
                    pass

            depth_mm = None
            df = frames.get_depth_frame()
            if df is not None:
                dw, dh = df.get_width(), df.get_height()
                depth_raw = np.frombuffer(df.get_data(), dtype=np.uint16).reshape(dh, dw)
                depth_scale = self._depth_scale_mm
                try:
                    depth_scale = float(df.get_depth_scale())
                    self._depth_scale_mm = depth_scale
                except Exception:
                    pass
                depth_mm = np.clip(
                    np.rint(depth_raw.astype(np.float32) * depth_scale),
                    0,
                    np.iinfo(np.uint16).max,
                ).astype(np.uint16)

            if color_bgr is None or depth_mm is None:
                self._record_frame_failure("missing color or depth frame")
            elif color_bgr.shape[:2] != depth_mm.shape:
                self._record_frame_failure(
                    f"RGB/depth alignment mismatch: RGB={color_bgr.shape[:2]}, "
                    f"depth={depth_mm.shape}"
                )
                return None, None
            else:
                self._reset_frame_failures()
                # system = host receipt; global = device capture mapped to host.
                # Zero/missing global time stays unavailable, never receipt time.
                self.last_frame_timing=source_timing
            return color_bgr, depth_mm
        except CameraFrameError:
            raise
        except Exception as exc:
            self._record_frame_failure(str(exc))
            return None, None

    # Intrinsics

    ## @brief Read the camera intrinsic matrix in pixel units.
    # @return The stored `_K` value.
    # @throws RuntimeError Raised with `'Camera is not open'`.
    @property
    def K(self) -> np.ndarray:
        if self._K is None:
            raise RuntimeError("Camera is not open")
        return self._K

    ## @brief Read the camera lens-distortion coefficient array.
    # @return The stored `_D` value.
    # @throws RuntimeError Raised with `'Camera is not open'`.
    @property
    def D(self) -> np.ndarray:
        if self._D is None:
            raise RuntimeError("Camera is not open")
        return self._D

    # Internals

    ## @brief Build a config only from a device-approved HW D2C profile pair.
    # @param Config SDK configuration type used to construct a device-approved stream
    #   configuration.
    # @param OBAlignMode Installed Orbbec alignment-mode enum used to request hardware
    #   depth-to-color alignment.
    # @param OBFormat Installed Orbbec pixel-format enum used to select the color profile.
    # @param OBSensorType Installed Orbbec sensor-type enum identifying the color stream.
    # @return `cfg`. Returns None on the no-value branch.
    def _hardware_d2c_config(self, Config, OBAlignMode, OBFormat, OBSensorType):
        """Build a config only from a device-approved HW D2C profile pair."""
        try:
            color_profiles = self._pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            try:
                color_profile = color_profiles.get_video_stream_profile(
                    self._w, self._h, OBFormat.RGB, self._fps
                )
            except Exception:
                return None
            depth_profiles = self._pipeline.get_d2c_depth_profile_list(
                color_profile, OBAlignMode.HW_MODE
            )
            if len(depth_profiles) == 0:
                return None
            candidates = [depth_profiles[index] for index in range(len(depth_profiles))]
            candidates.sort(key=lambda profile: (
                profile.get_fps() != color_profile.get_fps(),
                profile.get_width() != color_profile.get_width(),
                profile.get_height() != color_profile.get_height(),
            ))
            depth_profile = candidates[0]
            cfg = Config()
            cfg.enable_stream(depth_profile)
            cfg.enable_stream(color_profile)
            cfg.set_align_mode(OBAlignMode.HW_MODE)
            return cfg
        except Exception as exc:
            print(f"[OrbbecGemini2] Hardware D2C unavailable: {exc}")
            return None

    ## @brief Select a device-provided stream profile matching the requested formats.
    # @param profiles Device-provided video-stream profiles queried in requested format preference
    #   order.
    # @param formats Accepted device pixel/depth format constants in preference order.
    # @return Depending on the accepted/rejected branch: `profiles.get_video_stream_profile(...)`,
    #   `profiles.get_default_video_stream_profile(...)`.
    def _profile(self, profiles, formats):
        for image_format in formats:
            try:
                return profiles.get_video_stream_profile(
                    self._w, self._h, image_format, self._fps
                )
            except Exception:
                continue
        return profiles.get_default_video_stream_profile()

    ## @brief Load distortion; fall back to zeros for invalid calibration.
    # @return Depending on the accepted/rejected branch: `np.zeros(...)`, `D.reshape(...)`.
    def _load_distortion(self) -> np.ndarray:
        """Load distortion; fall back to zeros for invalid calibration."""
        if self._calib_dir is not None:
            npz_path = self._calib_dir / "intrinsics.npz"
            if npz_path.exists():
                try:
                    data = np.load(str(npz_path))
                    D = data["dist_coeffs"].flatten()
                    if abs(D[0]) > 5.0:
                        print(f"[OrbbecGemini2] Invalid k1={D[0]:.2f}; using zero distortion")
                        return np.zeros((1, 5), dtype=np.float64)
                    return D.reshape(1, -1)
                except Exception:
                    pass
        return np.zeros((1, 5), dtype=np.float64)
