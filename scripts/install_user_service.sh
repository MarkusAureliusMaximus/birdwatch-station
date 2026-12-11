#!/usr/bin/env bash
set -euo pipefail
mkdir -p "${HOME}/.config/systemd/user"
cp "$(dirname "$0")/birdwatch.service" "${HOME}/.config/systemd/user/birdwatch.service"
systemctl --user daemon-reload
systemctl --user enable birdwatch.service
echo "Installed. Start with: systemctl --user start birdwatch"
echo "Status:              systemctl --user status birdwatch"
echo "Logs:                journalctl --user -u birdwatch -f"
echo "Dashboard:           http://$(hostname -I | awk '{print $1}'):8787/"
