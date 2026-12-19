"""Generate an original clean test scene and a matching subtitled version."""
import subprocess
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS, FRAMES = 1280, 720, 30, 240
OUT = Path(__file__).resolve().parent
x, y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
rng = np.random.default_rng(42)
grain = rng.normal(0, 1.8, (HEIGHT, WIDTH))
base = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
for channel, (level, amplitude) in enumerate([(94, 10), (67, 11), (50, 9)]):
    base[:, :, channel] = np.clip(
        level + 30 * y / HEIGHT
        + amplitude * np.sin(x / 47 + y / 67) + grain, 0, 255
    )

def encoder(path):
    return subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "bgr24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
        "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(path),
    ], stdin=subprocess.PIPE)

clean = encoder(OUT / "clean-reference.mp4")
captioned = encoder(OUT / "subtitled-input.mp4")
try:
    for frame_index in range(FRAMES):
        frame = np.roll(base, -2 * frame_index, axis=1)
        for layer, color in enumerate([(108, 86, 67), (81, 64, 51), (65, 53, 42)]):
            ridge_y = 350 + 135 * layer
            ridge = [(pos, int(ridge_y + 30 * np.sin((pos + frame_index * (1 + layer)) / 123)
                           + 19 * np.sin(pos / 53))) for pos in range(0, WIDTH + 20, 20)]
            polygon = np.array(ridge + [(WIDTH, HEIGHT), (0, HEIGHT)], dtype=np.int32)
            cv2.fillPoly(frame, [polygon], color, cv2.LINE_AA)
        glow_x = 200 + frame_index * 4
        cv2.circle(frame, (glow_x, 244), 57, (135, 174, 218), -1, cv2.LINE_AA)
        for index in range(11):
            start = (index * 171 - frame_index * 5) % (WIDTH + 160) - 80
            end = start + 75 + (index % 4) * 13
            road_y = 615 + (index % 4) * 18
            cv2.line(frame, (start, road_y), (end, road_y + 10), (97, 82, 71), 2, cv2.LINE_AA)
        clean.stdin.write(frame.tobytes())
        if frame_index < 222:
            caption = ["THE SIGNAL RETURNED.", "STAY ON THE ROAD.", "KEEP THE LIGHTS ON."][frame_index // 80]
            font = cv2.FONT_HERSHEY_DUPLEX
            width = cv2.getTextSize(caption, font, 1.35, 2)[0][0]
            xy = ((WIDTH - width) // 2, 649)
            cv2.putText(frame, caption, xy, font, 1.35, (8, 8, 8), 7, cv2.LINE_AA)
            cv2.putText(frame, caption, xy, font, 1.35, (255, 255, 255), 2, cv2.LINE_AA)
        captioned.stdin.write(frame.tobytes())
finally:
    for process in (clean, captioned):
        process.stdin.close()
    if any(process.wait() for process in (clean, captioned)):
        raise SystemExit("FFmpeg failed to encode the fixture")
