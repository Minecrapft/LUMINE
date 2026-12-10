#!/usr/bin/env bash
set -euo pipefail

if [[ "$EUID" -eq 0 ]]; then
    echo "Run this installer as the desktop user, not with sudo." >&2
    exit 1
fi

if [[ ! -r /proc/device-tree/model ]] || ! tr -d '\000' < /proc/device-tree/model | grep -qi "Raspberry Pi"; then
    echo "This installer is intended for Raspberry Pi OS." >&2
    exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LUMINE_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
LUMINE_USER="$(id -un)"
SERVICE_TEMPLATE="$LUMINE_DIR/lumine.service"
SERVICE_FILE="/etc/systemd/system/lumine.service"

if [[ ! -f "$SERVICE_TEMPLATE" ]]; then
    echo "Missing service template: $SERVICE_TEMPLATE" >&2
    exit 1
fi

TEMP_SERVICE="$(mktemp)"
sed \
    -e "s|__LUMINE_USER__|$LUMINE_USER|g" \
    -e "s|__LUMINE_DIR__|$LUMINE_DIR|g" \
    "$SERVICE_TEMPLATE" > "$TEMP_SERVICE"

chmod 0644 "$TEMP_SERVICE"
sudo install -m 0644 "$TEMP_SERVICE" "$SERVICE_FILE"
rm -f "$TEMP_SERVICE"

AUTOSTART_DIR="$HOME/.config/autostart"
mkdir -p "$AUTOSTART_DIR"
cat > "$AUTOSTART_DIR/lumine.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=LUMINE Kiosk
Comment=Open LUMINE in fullscreen kiosk mode
Exec=/bin/bash $LUMINE_DIR/scripts/start-lumine-kiosk.sh
Terminal=false
X-GNOME-Autostart-enabled=true
EOF

chmod 0644 "$AUTOSTART_DIR/lumine.desktop"
chmod 0755 "$LUMINE_DIR/scripts/start-lumine-kiosk.sh"

sudo systemctl daemon-reload
sudo systemctl enable --now lumine.service

echo "LUMINE autostart installed."
echo "Service: sudo systemctl status lumine"
echo "Desktop kiosk: $AUTOSTART_DIR/lumine.desktop"
