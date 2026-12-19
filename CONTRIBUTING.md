# Contributing to Turbo V5

The quickest comparison uses the [included benchmark clip](docs/benchmark/README.md).
Follow the [Apple Silicon quick start](README.md#try-turbo-v5-on-apple-silicon)
to process it. Reports of successful runs are useful alongside bugs, especially
on other Apple Silicon generations.

Share your Mac model, macOS version, backend (CPU or MPS), mode, input width,
height and frame rate. A timing report is easiest to compare when it covers the
whole command, including encoding, and states how many frames were written.
For quality problems, a frame number and a short description of the nearby
motion or cut help narrow down the cause. The test corpus is synthetic so
anyone can reproduce the results.

Keep pull requests scoped to a problem you can reproduce. For changes to export or reference selection,
run the Turbo regression tests from the repository root:

```sh
.venv/bin/python -m unittest discover -s tests -p 'test_turbo_*.py' -v
```

GitHub Actions runs the Turbo regression tests automatically. The complete inherited suite, lint, and type checks are available from the CI workflow's manual **Run workflow** option with **full_audit** enabled.

For changes to the hybrid algorithm, render the benchmark to check frame count,
the selected region and the reconstructed background.

[Report a bug or share a test run](https://github.com/ToniGPT-Dot/video-text-eraser-turbo/issues/new/choose)
