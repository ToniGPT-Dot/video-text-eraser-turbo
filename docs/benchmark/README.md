# Turbo V5 subtitle-removal benchmark

[Watch the eight-second comparison](upstream-vs-turbo-v5.mp4). The four views show the subtitled input, the clean ground truth, the original app's output and the Turbo V5 output. The scene and its subtitles were generated for this benchmark.

| Version | End-to-end time | Throughput | Subtitle-region RGB MAE |
| --- | ---: | ---: | ---: |
| Video Text Eraser 1.4.0, installed baseline | 172.52 s | 1.39 fps | 3.94 |
| Turbo V5 | 60.67 s | 3.96 fps | 3.54 |

Turbo V5 processed this clip **2.84× as fast** and had about **10% lower mean absolute pixel error** in the subtitle region. This is one CPU comparison on a MacBook Pro M4. PyTorch MPS was unavailable in the test session. Results depend on the scene, model backend and selected region.

Both runs used the same 240-frame 1280 × 720, 30 fps silent input, the `sttn-auto` option, FFmpeg 8.1 and the same rectangle (`610 665 350 930`, in `ymin ymax xmin xmax` order). Turbo V5 uses the hybrid algorithm in this mode for narrow subtitle regions. Wall time includes startup, decoding, processing and export. The RGB error is averaged over the selected rectangle and the 222 frames that contain captions, using the decoded clean reference and a 0–255 scale. Both outputs contain all 240 frames.

## Run the comparison

Set up the two checkouts following their dependency instructions and ensure `ffmpeg` is on PATH. The original source is [sueun-dev/video-text-eraser](https://github.com/sueun-dev/video-text-eraser). The common input and the clean reference are in this directory. Set `benchmark_dir` to its absolute path.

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

Use [make_fixture.py](make_fixture.py) if you want to regenerate the two fixture videos.
