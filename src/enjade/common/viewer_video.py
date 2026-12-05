"""Capture a Viser client's current camera and encode the frames off the step thread."""

import logging
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from uuid import uuid4

from viser import _messages


class ViewerVideo:
    def __init__(self, client, done, *, fps=20):
        self.client = client
        self.done = done
        self.fps = fps
        self.stop = Event()
        self.ffmpeg = shutil.which("ffmpeg")
        if self.ffmpeg is None:
            raise RuntimeError("Install FFmpeg to record MP4.")
        self.thread = Thread(target=self._run, name="enjade-video", daemon=True)

    def _capture(self, width, height):
        camera = self.client.camera
        connection = self.client._websock_connection
        request_id = uuid4().hex
        ready = Event()
        payload = None

        def receive(_client_id, message):
            nonlocal payload
            if message.render_uuid == request_id:
                payload = message.payload
                ready.set()

        # Viser's synchronous render helper waits indefinitely after disconnect.
        # Use the same render messages with a cancellable, bounded wait.
        kind = _messages.GetRenderResponseMessage
        connection.register_handler(kind, receive)
        try:
            connection.queue_message(_messages.GetRenderRequestMessage(
                "image/jpeg", height=height, width=width, quality=85,
                position=tuple(map(float, camera.position)), wxyz=tuple(map(float, camera.wxyz)),
                fov=camera.fov, render_uuid=request_id,
            ))
            deadline = time.monotonic() + 15
            while not ready.wait(0.05):
                if self.stop.is_set():
                    return None
                if time.monotonic() >= deadline:
                    raise RuntimeError("Browser frame capture timed out.")
            if not payload:
                raise RuntimeError("Browser could not capture the viewport.")
            return payload
        finally:
            connection.unregister_handler(kind, receive)

    def _run(self):
        try:
            result = self._encode()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            logging.getLogger(__name__).warning("Video recording failed: %s", error)
            self.done(None, str(error))
        else:
            self.done(result, None)

    def _encode(self):
        camera = self.client.camera
        if camera.update_timestamp <= 0:
            raise RuntimeError("Wait for the viewport to load before recording.")
        scale = min(1.0, 640 / max(1, camera.image_width), 480 / max(1, camera.image_height))
        width = max(2, int(camera.image_width * scale) // 2 * 2)
        height = max(2, int(camera.image_height * scale) // 2 * 2)
        with TemporaryDirectory(prefix="enjade-video-") as directory:
            path = Path(directory) / "capture.mp4"
            command = [
                self.ffmpeg, "-loglevel", "error", "-y",
                "-f", "image2pipe", "-framerate", str(self.fps), "-c:v", "mjpeg", "-i", "-",
                "-c:v", "libx264", "-preset", "ultrafast", "-threads", "2",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                assert encoder.stdin is not None
                start = time.monotonic()
                count = 0
                previous = None
                try:
                    while not self.stop.is_set():
                        frame = self._capture(width, height)
                        if frame is None:
                            break
                        due = int((time.monotonic() - start) * self.fps)
                        if previous is not None:
                            while count < due:
                                encoder.stdin.write(previous)
                                count += 1
                        encoder.stdin.write(frame)
                        count += 1
                        previous = frame
                        self.stop.wait(max(0.0, start + count / self.fps - time.monotonic()))
                finally:
                    encoder.stdin.close()
                try:
                    status = encoder.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    encoder.kill()
                    raise
                if status and previous is not None:
                    raise RuntimeError("FFmpeg could not encode the MP4.")
            return path.read_bytes() if previous is not None else None
