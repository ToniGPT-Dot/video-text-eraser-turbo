# Turbo V5 subtitle-removal benchmark

The clips are synthetic. Each comparison video shows the same four views: the subtitled input, the clean ground truth, the original app's output and the Turbo V5 output.

| Scene | Frames | Original | Turbo V5 | Speedup | RGB MAE, original → V5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Scrolling landscape](upstream-vs-turbo-v5.mp4) | 240 | 172.52 s | 52.04 s | 3.32× | 3.94 → 3.54 |
| [Moving foreground and hard cut](motion-comparison.mp4) | 120 | 86.45 s | 62.58 s | 1.38× | 6.94 → 4.97 |

Over both clips, total processing time fell from **258.97 s to 114.62 s (2.26× as fast)**. Turbo V5 had lower subtitle-region error on **195 of 222** captioned landscape frames and **107 of 108** captioned motion frames, for **302 of 330 frames overall (92%)**. Weighting each captioned frame equally, combined mean RGB error went from **4.92 to 4.01**.

Both versions can leave traces when the foreground crosses the subtitles. The new reference filter reduced the motion-case error from 7.41 in the initial Turbo implementation to 4.97 in this preview by rejecting background samples with a conflicting color cast. This removed visible color carryover before the cut in this fixture. Some marks remain near the moving object after the cut. The pixel score covers only these two scenes.

Each time is one end-to-end CPU run on a MacBook Pro M4. Both apps used the same clip, 1280 × 720 at 30 fps, FFmpeg 8.1 and the same rectangle (`610 665 350 930`, in `ymin ymax xmin xmax` order). Both commands used `sttn-auto`; the fork uses its hybrid pipeline for a narrow selection in that mode. The comparison is against the installed Video Text Eraser 1.4.0 baseline. PyTorch MPS was unavailable in the test session. Wall time includes startup, decoding, processing and export. Every export contains all the expected frames.

Mean absolute RGB error is measured within the selected rectangle against the decoded clean reference on captioned frames (222 for the landscape and 108 for the motion scene), on a 0–255 scale. Lower is better for that scene. See the [landscape measurements](results.json) and [motion measurements](motion-results.json).

The [desktop MPS export test](MPS.md) documents a separate functional check on an M4.

## Try the included demo

From the repository root, after installing the dependencies in the [quick start](../../README.md#try-turbo-v5-on-apple-silicon):

```sh
.venv/bin/python docs/benchmark/try_demo.py
```

The script reports the rendering backend and verifies that the output has 240 readable frames with the expected resolution and frame rate.

## Reproduce both comparisons

Set up the two checkouts following their dependency instructions and ensure `ffmpeg` is on PATH. The original source is [sueun-dev/video-text-eraser](https://github.com/sueun-dev/video-text-eraser). Set `benchmark_dir` to the absolute path of this directory in the Turbo checkout.

From the original repository root, using its virtual environment:

```sh
/usr/bin/time -p .venv/bin/python -m backend.main \
  -i "$benchmark_dir/subtitled-input.mp4" -o "$benchmark_dir/base.mp4" \
  --inpaint-mode sttn-auto -c 610 665 350 930 > "$benchmark_dir/base.log" 2>&1
```

From the Turbo V5 repository root, using its virtual environment:

```sh
/usr/bin/time -p .venv/bin/python -m backend.main \
  -i "$benchmark_dir/subtitled-input.mp4" -o "$benchmark_dir/v5.mp4" \
  --inpaint-mode sttn-auto -c 610 665 350 930 > "$benchmark_dir/v5.log" 2>&1
.venv/bin/python "$benchmark_dir/compare_fixture.py"
```

For the moving foreground test, repeat both commands with `motion-input.mp4` as the input and write to `motion-base.mp4` / `motion-base.log` and `motion-v5.mp4` / `motion-v5.log`. Then run:

```sh
.venv/bin/python "$benchmark_dir/compare_fixture.py" --scene motion
```

The [landscape generator](make_fixture.py) and [motion generator](make_motion_fixture.py) recreate the original fixtures.
