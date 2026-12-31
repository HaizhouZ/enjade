"""Capture a Viser client's current camera and encode the frames off the step thread."""

import logging
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

from viser import ClientHandle


class ViewerVideo:
    def __init__(
        self,
        client: ClientHandle,
        done: Callable[[bytes | None, str | None], None],
        *,
        fps: int = 20,
    ):
        self.client = client
        self.done = done
        self.fps = fps
        self.stop = Event()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("Install FFmpeg to record MP4.")
        self.ffmpeg = ffmpeg
        self.thread = Thread(target=self._run, name="enjade-video", daemon=True)

    def _capture(self, width: int, height: int):
        frame = self.client.get_render(
            height, width, transport_format="jpeg", timeout=15.0
        )
        if self.stop.is_set():
            return None
        if frame.shape != (height, width, 3) or frame.dtype.name != "uint8":
            raise RuntimeError("Browser returned an invalid RGB frame.")
        return frame.tobytes()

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
        scale = min(
            1.0, 640 / max(1, camera.image_width), 480 / max(1, camera.image_height)
        )
        width = max(2, int(camera.image_width * scale) // 2 * 2)
        height = max(2, int(camera.image_height * scale) // 2 * 2)
        with TemporaryDirectory(prefix="enjade-video-") as directory:
            path = Path(directory) / "capture.mp4"
            command = [
                self.ffmpeg,
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(self.fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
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
                        self.stop.wait(
                            max(0.0, start + count / self.fps - time.monotonic())
                        )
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
