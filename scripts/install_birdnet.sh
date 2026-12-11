#!/usr/bin/env bash
# Optional BirdNET install for species ID.
# BirdNET stack is heavy (TensorFlow) and finicky on Python 3.12.
# Prefer a side venv on 3.11 if the main station venv cannot resolve deps.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "BirdNET optional install helper"
echo "Main station uses spectral_v2 when BirdNET is unavailable."
echo
echo "Option A — try tensorflow-cpu in this venv (large download):"
echo "  uv pip install tensorflow-cpu"
echo "  uv add birdnetlib librosa"
echo "  systemctl --user restart birdwatch"
echo
echo "Option B — BirdNET-Analyzer CLI (recommended for batch ID of clips):"
echo "  git clone https://github.com/kahst/BirdNET-Analyzer.git tools/BirdNET-Analyzer"
echo "  # follow their setup; then analyze data/clips/audio/*.wav"
echo
echo "Option C — Python 3.11 side env (often more compatible):"
echo "  uv venv --python 3.11 .venv-birdnet"
echo "  source .venv-birdnet/bin/activate"
echo "  pip install birdnetlib tensorflow librosa"
echo
echo "After install, restart birdwatch and check status audio.bird_backend."
