"""Measure region error and produce a 2×2 comparison of the same frames."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--scene", choices=["default", "motion"], default="default")
parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
folder = args.work_dir
labels = ("Subtitled input", "Clean reference", "Original Video Text Eraser", "Turbo V5")
if args.scene == "motion":
    names = ("motion-input", "motion-reference", "motion-base", "motion-v5")
    frame_count, caption_end = 120, 108
    output = "motion-comparison.mp4"
else:
    names = ("subtitled-input", "clean-reference", "base", "v5")
    frame_count, caption_end = 240, 222
    output = "upstream-vs-turbo-v5.mp4"
trials = {}
base, turbo = names[2:]
for name in (base, turbo):
    log = (folder / f"{name}.log").read_text()
    trials[name] = float(next(line.split()[1] for line in log.splitlines() if line.startswith("real ")))

videos = [cv2.VideoCapture(str(folder / f"{name}.mp4")) for name in names]
writer = subprocess.Popen([
    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
    "-pixel_format", "bgr24", "-video_size", "1280x838", "-framerate", "30",
    "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
    "-movflags", "+faststart", str(folder / output),
], stdin=subprocess.PIPE)
errors = {name: 0.0 for name in (names[0], base, turbo)}
turbo_lower_error_frames = 0
font = cv2.FONT_HERSHEY_DUPLEX

def title(canvas, label, xy, size):
    cv2.putText(canvas, label, xy, font, size, (235, 239, 249), 1, cv2.LINE_AA)

try:
    for frame_index in range(frame_count):
        frames = []
        for video in videos:
            ok, frame = video.read()
            if not ok:
                raise RuntimeError(f"Missing frame {frame_index}")
            frames.append(frame)
        if frame_index < caption_end:
            clean = frames[1][610:665, 350:930].astype(np.int16)
            frame_errors = {
                name: np.abs(frame[610:665, 350:930].astype(np.int16) - clean).mean()
                for name, frame in zip(names, frames)
                if name in errors
            }
            for name, error in frame_errors.items():
                errors[name] += error
            turbo_lower_error_frames += frame_errors[turbo] < frame_errors[base]

        canvas = np.full((838, 1280, 3), (35, 29, 22), dtype=np.uint8)
        title(canvas, "Video Text Eraser Turbo V5  |  Same clip, same region", (16, 29), 0.75)
        for index, (label, frame, name) in enumerate(zip(labels, frames, names)):
            left = (index % 2) * 640
            top = 40 + (index // 2) * 396
            if name in trials:
                elapsed = trials[name]
                label = f"{label}  |  {elapsed:.1f} s  ({frame_count / elapsed:.2f} fps)"
            title(canvas, label, (left + 14, top + 23), 0.59)
            canvas[top + 30:top + 381, left + 8:left + 632] = cv2.resize(
                frame, (624, 351), interpolation=cv2.INTER_AREA
            )
        writer.stdin.write(canvas.tobytes())
finally:
    writer.stdin.close()
    if writer.wait():
        raise SystemExit("FFmpeg failed to export the comparison")
    for video in videos:
        video.release()

print(json.dumps({
    "wall_seconds": trials,
    "processing_fps": {name: frame_count / seconds for name, seconds in trials.items()},
    "speedup": trials[base] / trials[turbo],
    "captioned_frames": caption_end,
    "turbo_lower_error_frames": int(turbo_lower_error_frames),
    "region_rgb_mae": {name: error / caption_end for name, error in errors.items()},
}, indent=2))
