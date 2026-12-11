#!/usr/bin/env bash
# Start or restart the birdwatch station (safe after power loss / disruption).
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export LD_LIBRARY_PATH="${HOME}/.local/lib:${LD_LIBRARY_PATH:-}"
export DISPLAY="${DISPLAY:-:0}"
export BIRDWATCH_KINECT_PIPELINE="${BIRDWATCH_KINECT_PIPELINE:-gl}"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs data/live

# Prefer user systemd unit when available
if systemctl --user list-unit-files 2>/dev/null | grep -q '^birdwatch.service'; then
  systemctl --user daemon-reload || true
  systemctl --user restart birdwatch.service
  sleep 2
  systemctl --user --no-pager status birdwatch.service || true
  IP=$(hostname -I 2>/dev/null | awk '{print $1}')
  echo ""
  echo "Birdwatch service restarted."
  echo "Dashboard:  http://${IP:-127.0.0.1}:8787/"
  echo "Training:   http://${IP:-127.0.0.1}:8787/train"
  exit 0
fi

# Fallback: direct process
# Stop previous
if [[ -f logs/station.pid ]]; then
  kill "$(cat logs/station.pid)" 2>/dev/null || true
fi
pkill -x kinect_grabber 2>/dev/null || true
sleep 1

if [[ ! -x .venv/bin/birdwatch ]]; then
  echo "Installing Python env..."
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
  uv sync
fi

nohup nice -n 5 .venv/bin/birdwatch --host 0.0.0.0 --port 8787 \
  > logs/stdout.log 2>&1 &
echo $! > logs/station.pid
sleep 3
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
echo "Birdwatch started (PID $(cat logs/station.pid))"
echo "Dashboard:  http://${IP:-127.0.0.1}:8787/"
echo "Training:   http://${IP:-127.0.0.1}:8787/train"
echo "Logs:       $ROOT/logs/stdout.log"
