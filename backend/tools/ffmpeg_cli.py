# Modified for the Video Text Eraser Turbo V5 fork.
"""Locates a working FFmpeg binary for the current platform.

Use a working FFmpeg binary. On Apple Silicon prefer a PATH installation
over the bundled Intel binary, even when Rosetta can run the latter.
"""

import os
import platform
import shutil
import stat
import subprocess
from functools import cached_property
from typing import Optional

from backend.config import BASE_DIR

from .common_tools import merge_big_file_if_not_exists


def _runs(binary: Optional[str]) -> bool:
    """Whether the binary exists and executes on this CPU/OS."""
    if not binary or not os.path.exists(binary):
        return False
    try:
        subprocess.run(
            [binary, "-version"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=10, check=True,
        )
        return True
    except Exception:
        return False


class FFmpegCLI:
    """Singleton resolving the FFmpeg executable path once per process."""

    _instance = None

    @classmethod
    def instance(cls) -> "FFmpegCLI":
        if cls._instance is None:
            cls._instance = FFmpegCLI()
        return cls._instance

    @cached_property
    def ffmpeg_path(self) -> str:
        on_path = shutil.which("ffmpeg")
        prefer_path = platform.system() == "Darwin" and platform.machine() == "arm64"
        if prefer_path and on_path and _runs(on_path):
            return on_path

        bundled = self._bundled_path()
        if _runs(bundled):
            return bundled

        if not prefer_path and on_path and _runs(on_path):
            return on_path

        try:
            import imageio_ffmpeg

            wheel_binary = imageio_ffmpeg.get_ffmpeg_exe()
            if _runs(wheel_binary):
                return wheel_binary
        except ImportError:
            pass

        # Nothing runnable found; return the bundled path so callers fail
        # with a clear "cannot execute" error instead of a None crash.
        return bundled

    def _bundled_path(self) -> str:
        system = platform.system()
        if system == "Windows":
            ffmpeg_dir = os.path.join(BASE_DIR, "ffmpeg", "win_x64")
            merge_big_file_if_not_exists(ffmpeg_dir, "ffmpeg.exe")
            binary = os.path.join(ffmpeg_dir, "ffmpeg.exe")
        elif system == "Linux":
            binary = os.path.join(BASE_DIR, "ffmpeg", "linux_x64", "ffmpeg")
        else:
            binary = os.path.join(BASE_DIR, "ffmpeg", "macos", "ffmpeg")
        if os.path.exists(binary) and not os.access(binary, os.X_OK):
            os.chmod(binary, os.stat(binary).st_mode | stat.S_IXUSR)
        return binary
