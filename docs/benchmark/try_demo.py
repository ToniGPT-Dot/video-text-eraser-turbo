"""Process the bundled demo, validate the export, and print a test report."""
import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("turbo-demo.mp4"))
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    if output.exists():
        parser.error(f"{output.name} already exists. Choose a new --output path.")

    try:
        import cv2
        import torch
    except ImportError as error:
        parser.exit(1, f"Missing dependency: {error.name}. Follow the README installation steps.\n")

    root = Path(__file__).resolve().parents[2]
    fixture = root / "docs" / "benchmark" / "subtitled-input.mp4"
    model = root / "backend" / "models" / "sttn-auto" / "infer_model.pth"
    if not fixture.is_file() or not model.is_file():
        parser.exit(1, "The benchmark clip or STTN model is missing. Use a complete checkout.\n")

    environment = os.environ.copy()
    environment.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    started = time.monotonic()
    run = subprocess.run(
        [
            sys.executable, "-m", "backend.main", "-i", str(fixture), "-o", str(output),
            "--inpaint-mode", "sttn-auto", "-c", "610", "665", "350", "930",
        ],
        cwd=root,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.monotonic() - started
    if run.returncode:
        print(run.stdout, file=sys.stderr)
        raise SystemExit(run.returncode)

    capture = cv2.VideoCapture(str(output))
    frame_count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (720, 1280):
                parser.exit(1, f"Unexpected dimensions in exported frame {frame_count + 1}.\n")
            frame_count += 1
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if frame_count != 240 or abs(fps - 30) > 0.01:
        parser.exit(1, f"Unexpected export: {frame_count} frames at {fps:.2f} fps.\n")

    backend = next(
        (line.strip() for line in run.stdout.splitlines() if "motion tracking" in line),
        "Hybrid backend was not reported",
    )
    print(f"PASS: {output.name} has {frame_count} readable frames at 1280×720, {fps:.0f} fps.")
    print(f"{platform.system()} {platform.mac_ver()[0]} {platform.machine()}, "
          f"Python {platform.python_version()}, PyTorch {torch.__version__}")
    print(f"{backend} · {elapsed:.2f} s total · {frame_count / elapsed:.2f} processed fps")


if __name__ == "__main__":
    main()
