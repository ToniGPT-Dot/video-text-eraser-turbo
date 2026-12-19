"""Generate matching clean and subtitled clips with a moving foreground and a cut."""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np


WIDTH = 1280
HEIGHT = 720
FPS = 30
FRAME_COUNT = 120
CAPTION_END = 108


def open_encoder(output):
    return subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "bgr24",
            "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
            "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ],
        stdin=subprocess.PIPE,
    )


def main(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    reference = open_encoder(output_dir / "motion-reference.mp4")
    subtitled = open_encoder(output_dir / "motion-input.mp4")
    x, y = np.meshgrid(np.arange(WIDTH), np.arange(HEIGHT))
    scene = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    wave = 9 * np.sin(x / 33 + y / 28) + 5 * np.cos(x / 21 - y / 15)
    for channel, luminance in enumerate((58, 76, 110)):
        scene[:, :, channel] = np.clip(luminance + 22 * y / HEIGHT + wave, 0, 255)

    try:
        for index in range(FRAME_COUNT):
            frame = np.roll(scene, index * 3, axis=1)
            if index >= 60:
                frame = frame[:, ::-1, ::-1].copy()
            rail = 571 + 16 * np.sin(index / 18)
            for column in range(-90, WIDTH + 90, 90):
                position = int(column + 13 * index % 90)
                cv2.line(frame, (position, int(rail)), (position + 60, HEIGHT), (111, 130, 153), 2)
            center_x = 160 + ((index * 12) % 960)
            cv2.ellipse(frame, (center_x, 623), (128, 40), 0, 0, 360, (112, 165, 181), -1)
            cv2.circle(frame, (center_x - 74, 645), 25, (37, 43, 48), -1, cv2.LINE_AA)
            cv2.circle(frame, (center_x + 74, 645), 25, (37, 43, 48), -1, cv2.LINE_AA)
            reference.stdin.write(frame.tobytes())
            if index < CAPTION_END:
                label = "WATCH THE TRACKS." if index < 60 else "THE SCENE CHANGES."
                font = cv2.FONT_HERSHEY_DUPLEX
                width = cv2.getTextSize(label, font, 1.4, 2)[0][0]
                origin = ((WIDTH - width) // 2, 649)
                cv2.putText(frame, label, origin, font, 1.4, (8, 8, 8), 7, cv2.LINE_AA)
                cv2.putText(frame, label, origin, font, 1.4, (255, 255, 255), 2, cv2.LINE_AA)
            subtitled.stdin.write(frame.tobytes())
    finally:
        reference.stdin.close()
        subtitled.stdin.close()
        if (reference.wait(), subtitled.wait()) != (0, 0):
            raise SystemExit("FFmpeg could not write the motion fixtures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    main(args.out_dir)
