#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="${HOME}/.local/share/applications"
DESKTOP_DIR="${HOME}/Desktop"
mkdir -p "$APP_DIR"

# Install user systemd unit too (best for power recovery)
mkdir -p "${HOME}/.config/systemd/user"
cp "$ROOT/scripts/birdwatch.service" "${HOME}/.config/systemd/user/birdwatch.service"
systemctl --user daemon-reload
systemctl --user enable birdwatch.service || true

# Desktop + applications menu launcher
LAUNCHER_SRC="$ROOT/scripts/Birdwatch Dashboard.desktop"
# Expand HOME in Exec via installed copy
cat > "$APP_DIR/birdwatch-dashboard.desktop" << EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Birdwatch Station
Comment=Start/restart the hummingbird watcher and open the dashboard
Exec=bash -c '$ROOT/scripts/start_birdwatch.sh; sleep 2; xdg-open http://127.0.0.1:8787/ || true'
Icon=camera-web
Terminal=true
Categories=Utility;Science;
StartupNotify=true
EOF
chmod +x "$ROOT/scripts/start_birdwatch.sh"
chmod +x "$APP_DIR/birdwatch-dashboard.desktop"

if [[ -d "$DESKTOP_DIR" ]]; then
  cp "$APP_DIR/birdwatch-dashboard.desktop" "$DESKTOP_DIR/"
  chmod +x "$DESKTOP_DIR/birdwatch-dashboard.desktop" || true
  # Mark trusted on GNOME if available
  gio set "$DESKTOP_DIR/birdwatch-dashboard.desktop" metadata::trusted true 2>/dev/null || true
fi

echo "Installed:"
echo "  Applications menu → Birdwatch Station"
echo "  Desktop launcher (if Desktop exists)"
echo "  systemd --user birdwatch.service (enabled)"
echo ""
echo "After power loss, either:"
echo "  • Double-click Birdwatch Station on the desktop, or"
echo "  • systemctl --user start birdwatch"
echo ""
echo "Optional linger so user services start at boot without login:"
echo "  sudo loginctl enable-linger $USER"
