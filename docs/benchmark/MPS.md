# Apple Silicon desktop export test

The Turbo V5 desktop app was tested on a MacBook Pro M4 running macOS 26.6.2 with Qt 6.12.1. The application reported `STTN Hybrid V5 (MPS)` during processing.

| Check | Result |
| --- | --- |
| [Source clip](mps-smoke-input.mkv) | Synthetic two-second MKV with a burned-in caption and WMA audio |
| Settings | STTN Hybrid V5, hardware acceleration on, subtitle area `598 652 494 966` (`ymin ymax xmin xmax`) |
| [Export](mps-smoke-output.mp4) | H.264 MP4 with all 60 frames at 1280 × 720, 30 fps |
| Audio | WMA converted to AAC so the audio could be included in the MP4 |

To reproduce the test, open the source clip in the desktop app, enable hardware acceleration, select the caption area and run the export. Check the log for the backend and inspect the output with:

```sh
ffprobe -v error -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,nb_frames -of compact mps-smoke-output.mp4
```

This is a local functional test of the desktop and GPU export path on one M4. The [comparative speed and quality measurements](README.md) use two separate fixtures and were run on CPU.
