#!/usr/bin/env bash
set -euo pipefail

APP_URL="${LUMINE_URL:-http://127.0.0.1:5000/}"

for ((attempt = 1; attempt <= 60; attempt++)); do
    if curl -fsS --max-time 2 "$APP_URL" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

BROWSER=""
if command -v chromium >/dev/null 2>&1; then
    BROWSER="$(command -v chromium)"
elif command -v chromium-browser >/dev/null 2>&1; then
    BROWSER="$(command -v chromium-browser)"
else
    echo "Chromium is unavailable; open $APP_URL manually." >&2
    exit 1
fi

exec "$BROWSER" --kiosk --no-first-run --noerrdialogs --disable-infobars "$APP_URL"
