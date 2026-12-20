#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    printf '%s\n' 'Open a native Apple Silicon terminal and run this script again.' >&2
    exit 1
fi

if ! command -v python3.12 >/dev/null || ! command -v ffmpeg >/dev/null; then
    printf '%s\n' 'Python 3.12 and FFmpeg are required. With Homebrew, run:' \
        '  brew install python@3.12 ffmpeg' >&2
    exit 1
fi

check_python() {
    "$1" -I -c 'import platform, sys; sys.exit(platform.machine() != "arm64" or sys.version_info[:2] != (3, 12))'
}

if ! check_python python3.12; then
    printf '%s\n' 'python3.12 must be a native ARM64 interpreter.' >&2
    exit 1
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

if [[ -x .venv/bin/python ]]; then
    if ! check_python .venv/bin/python; then
        printf '%s\n' 'This checkout already has a .venv with a different Python version or architecture.' \
            'Move it aside or use a fresh checkout, then try again.' >&2
        exit 1
    fi
else
    python3.12 -m venv .venv
fi

printf '%s\n' 'Installing Turbo V5 dependencies into .venv…'
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt torch torchvision paddlepaddle
.venv/bin/python -m pip check

printf '\n%s\n' 'Setup complete. From the repository directory, try the bundled clip:' \
    '  .venv/bin/python docs/benchmark/try_demo.py'
