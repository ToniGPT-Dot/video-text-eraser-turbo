"""Regression tests for the Turbo export path, without models or video fixtures."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.main import SubtitleRemover
from backend.tools import ffmpeg_cli
from backend.tools.video_io import FFmpegVideoWriter


class AudioMuxTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.destination = Path(directory.name) / "output.mp4"
        self.remover = SimpleNamespace(
            video_out_path=str(self.destination),
            video_temp_file=SimpleNamespace(name="encoded.mp4"),
            video_path="input.mkv",
            is_successful_merged=False,
            append_output=Mock(),
        )

    @staticmethod
    def successful_mux(command, **_kwargs):
        Path(command[-1]).write_bytes(b"finished export")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    @patch("backend.main.FFmpegCLI")
    @patch("backend.main.subprocess.run")
    def test_mp4_compatible_audio_is_copied(self, run, ffmpeg):
        ffmpeg.instance.return_value.ffmpeg_path = "ffmpeg"
        run.side_effect = self.successful_mux
        SubtitleRemover.merge_audio_to_video(self.remover)

        run.assert_called_once()
        self.assertEqual(run.call_args.args[0][-3:-1], ["-c:a", "copy"])
        self.assertTrue(self.remover.is_successful_merged)
        self.assertEqual(self.destination.read_bytes(), b"finished export")

    @patch("backend.main.FFmpegCLI")
    @patch("backend.main.subprocess.run")
    def test_audio_unsupported_by_mp4_is_encoded_as_aac(self, run, ffmpeg):
        ffmpeg.instance.return_value.ffmpeg_path = "ffmpeg"
        failure = subprocess.CompletedProcess(
            [], 1, stderr="Could not find tag for codec wmav2 in stream #1"
        )
        results = iter((failure, self.successful_mux))

        def respond(command, **kwargs):
            result = next(results)
            return result(command, **kwargs) if callable(result) else result

        run.side_effect = respond
        SubtitleRemover.merge_audio_to_video(self.remover)

        self.assertEqual(run.call_args_list[1].args[0][-5:-1], ["-c:a", "aac", "-b:a", "256k"])
        self.assertTrue(self.remover.is_successful_merged)
        self.assertEqual(self.destination.read_bytes(), b"finished export")

    @patch("backend.main.FFmpegCLI")
    @patch("backend.main.subprocess.run")
    def test_unrelated_mux_failure_preserves_existing_output(self, run, ffmpeg):
        ffmpeg.instance.return_value.ffmpeg_path = "ffmpeg"
        self.destination.write_bytes(b"previous output")
        run.return_value = subprocess.CompletedProcess([], 1, stderr="No space left on device")

        with self.assertRaisesRegex(RuntimeError, "No space left on device"):
            SubtitleRemover.merge_audio_to_video(self.remover)

        run.assert_called_once()
        self.assertEqual(self.destination.read_bytes(), b"previous output")
        self.assertFalse(self.remover.is_successful_merged)


class FFmpegTests(unittest.TestCase):
    def test_apple_silicon_uses_path_instead_of_intel_bundle(self):
        with (
            patch.object(ffmpeg_cli.platform, "system", return_value="Darwin"),
            patch.object(ffmpeg_cli.platform, "machine", return_value="arm64"),
            patch.object(ffmpeg_cli.shutil, "which", return_value="/opt/homebrew/bin/ffmpeg"),
            patch.object(ffmpeg_cli, "_runs", return_value=True),
            patch.object(ffmpeg_cli.FFmpegCLI, "_bundled_path") as bundle,
        ):
            self.assertEqual(ffmpeg_cli.FFmpegCLI().ffmpeg_path, "/opt/homebrew/bin/ffmpeg")
            bundle.assert_not_called()

    def test_encoder_timeout_is_reported_as_failed(self):
        writer = FFmpegVideoWriter.__new__(FFmpegVideoWriter)
        process = Mock(stdin=None)
        process.wait.side_effect = [subprocess.TimeoutExpired("ffmpeg", 600), -15]
        writer._process = process

        with self.assertRaisesRegex(RuntimeError, "did not finish encoding in time"):
            writer.release()

        process.terminate.assert_called_once()
        process.kill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
