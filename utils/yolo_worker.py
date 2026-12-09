## @file yolo_worker.py
# @brief Persistent spawned YOLO worker. No ROS, camera or actuator ownership.
"""Persistent spawned YOLO worker. No ROS, camera or actuator ownership."""
import multiprocessing as mp
import queue
import threading
import time
from pathlib import Path

import numpy as np


## @brief Own the child-process inference loop and its request/response connection.
# @param connection Owned parent/child multiprocessing connection carrying detector protocol
#   requests/replies.
# @param config Detector configuration passed into the isolated inference worker.
# @param root Project/model root used to resolve resources and worker imports.
# @param classes Configured target class names supplied to the inference worker.
# @param cpu_threads CPU thread limit applied inside the owned inference worker.
# @details Invokes `connection.send` on the owned/configured resources.
def _worker_main(connection, config, root, classes, cpu_threads):
    try:
        import cv2
        import torch
        from utils.yolo_utils import load_yolo, detect_objects
        cv2.setNumThreads(cpu_threads)
        torch.set_num_threads(cpu_threads)
        model, options = load_yolo(config, project_root=Path(root), extra_classes=classes)
        image = np.zeros((config['camera']['color_height'], config['camera']['color_width'], 3), np.uint8)
        detect_objects(model, image, options)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        connection.send({'type': 'ready'})
        while True:
            request = connection.recv()
            if request['type'] == 'stop':
                return
            started = time.monotonic_ns()
            _, detections = detect_objects(model, request['image'], options)
            # NumPy masks and scalar metadata only, never CUDA tensors/Results.
            connection.send(dict(type='result', id=request['id'],
                capture_ns=request['capture_ns'], started_ns=started,
                completed_ns=time.monotonic_ns(), detections=detections))
            del request, detections, _
    except BaseException as error:
        try:
            connection.send(dict(type='error', error=f'{type(error).__name__}: {error}'))
        except (EOFError, OSError):
            pass
    finally:
        connection.close()


## @brief Own an isolated detector process, bounded IPC waits and original-frame request matching.
class YoloWorker:
    ## @brief Start the configured detector subprocess and establish bounded IPC/cancellation state.
    # @param config Configuration mapping governing this component; values are validated by the
    #   owning loader.
    # @param root Project/model root used to resolve resources and worker imports.
    # @param classes Configured target class names supplied to the inference worker.
    # @param cpu_threads CPU thread limit applied inside the owned inference worker.
    # @param timeout_s Maximum wait/age in seconds for this explicit operation.
    # @param _target Injectable worker entry point used instead of the normal inference child.
    # @details Invokes `self._process.start` on the owned/configured resources.
    # @throws RuntimeError Raised with `message.get('error', 'YOLO_STARTUP_FAILED')`.
    def __init__(self, config, root, classes, cpu_threads, timeout_s, *, _target=_worker_main):
        self._closed = False
        self._close_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._sequence = 0
        context = mp.get_context('spawn')
        self._connection, child = context.Pipe()
        self._process = context.Process(target=_target,
            args=(child, config, str(root), classes, cpu_threads),
            name='yolo-worker', daemon=True)
        self._process.start()
        child.close()
        try:
            message = self._receive(time.monotonic() + timeout_s, lambda: None)
            if message.get('type') != 'ready':
                raise RuntimeError(message.get('error', 'YOLO_STARTUP_FAILED'))
        except BaseException:
            self.close(force=True)
            raise

    ## @brief Wait for the matching worker response while enforcing cancellation and deadline.
    # @param deadline Absolute deadline in the clock domain used by the worker wait loop.
    # @param check_cancel Cancellation predicate checked while waiting or evaluating this
    #   operation.
    # @return Result of `self._connection.recv()`.
    # @throws TimeoutError Raised with `'YOLO_DEADLINE_EXCEEDED'`.
    # @throws RuntimeError Raised with `'YOLO_WORKER_EXITED'`.
    def _receive(self, deadline, check_cancel):
        while True:
            check_cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('YOLO_DEADLINE_EXCEEDED')
            if self._connection.poll(min(.02, remaining)):
                try:
                    return self._connection.recv()
                except (EOFError, OSError) as error:
                    raise RuntimeError('YOLO_WORKER_EXITED') from error
            if not self.is_alive():
                raise RuntimeError('YOLO_WORKER_EXITED')

    ## @brief Send one original-frame detection request and require its matching worker result.
    # @param image Image array in the camera pixel grid.
    # @param capture_ns Original capture timestamp in nanoseconds carried with this inference
    #   request.
    # @param deadline Absolute deadline in the clock domain used by the worker wait loop.
    # @param check_cancel Cancellation predicate checked while waiting or evaluating this
    #   operation.
    # @return `message`.
    # @details Updates stored `_sequence`.
    # @details Invokes `threading.Thread(target=exchange, name='yolo-ipc', daemon=True).start` on
    #   the owned/configured resources.
    # @throws RuntimeError Raised with `'YOLO_BUSY'`.
    # @throws RuntimeError Raised with `'YOLO_WORKER_EXITED'`.
    # @throws TimeoutError Raised with `'YOLO_DEADLINE_EXCEEDED'`.
    # @throws RuntimeError Raised with `message['error']`.
    # @throws RuntimeError Raised with `'YOLO_RESPONSE_MISMATCH'`.
    def detect(self, image, capture_ns, deadline, check_cancel):
        # No queued frames and no second request while the worker is occupied.
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError('YOLO_BUSY')
        try:
            check_cancel()
            if not self.is_alive():
                raise RuntimeError('YOLO_WORKER_EXITED')
            if time.monotonic() >= deadline:
                raise TimeoutError('YOLO_DEADLINE_EXCEEDED')
            self._sequence += 1
            # Pipe.send/recv may block halfway through a large frame/mask.
            # Keep both inside a disposable transport thread so the caller can
            # enforce cancellation/deadline even if the child stops reading.
            result = queue.Queue(maxsize=1)
            request = dict(type='detect', id=self._sequence,
                capture_ns=capture_ns, image=np.ascontiguousarray(image))
            ## @brief Exchange one inference request/reply through the worker pipe and report
            #   transport errors to the waiting caller.
            # @details Invokes `self._connection.send` on the owned/configured resources.
            def exchange():
                try:
                    self._connection.send(request)
                    result.put((True, self._connection.recv()))
                except (EOFError, OSError) as error:
                    result.put((False, error))
            threading.Thread(target=exchange, name='yolo-ipc', daemon=True).start()
            while True:
                check_cancel()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('YOLO_DEADLINE_EXCEEDED')
                try:
                    ok, message = result.get(timeout=min(.02, remaining))
                    break
                except queue.Empty:
                    if not self.is_alive():
                        raise RuntimeError('YOLO_WORKER_EXITED')
            if not ok:
                raise RuntimeError('YOLO_WORKER_EXITED') from message
            if time.monotonic() >= deadline:
                raise TimeoutError('YOLO_DEADLINE_EXCEEDED')
            check_cancel()
            if message.get('type') == 'error':
                raise RuntimeError(message['error'])
            if (message.get('type') != 'result' or message.get('id') != self._sequence
                    or message.get('capture_ns') != capture_ns):
                raise RuntimeError('YOLO_RESPONSE_MISMATCH')
            return message
        except BaseException:
            # No unread late result may become the next request's response.
            self.close(force=True)
            raise
        finally:
            self._request_lock.release()

    ## @brief Check whether the owned worker process is still alive.
    # @return Boolean result of `not self._closed and self._process.is_alive()`.
    def is_alive(self):
        return not self._closed and self._process.is_alive()

    ## @brief Stop the owned YOLO worker and bound process/resource cleanup.
    # @param force Whether cleanup may forcibly terminate a nonresponsive owned worker.
    # @details Updates stored `_closed`.
    # @details Invokes `self._connection.send`, `self._process.terminate`, `self._process.kill` on
    #   the owned/configured resources.
    def close(self, force=False):
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
            if self._process.is_alive() and not force:
                try:
                    self._connection.send({'type': 'stop'})
                    self._process.join(timeout=1.)
                except (EOFError, OSError):
                    pass
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2.)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=2.)
            self._connection.close()
