#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/Sky MS.app"
STAGE="$ROOT/dist/dmg"
DMG="$ROOT/dist/Sky MS-1.0.dmg"
[ -d "$APP" ] || "$ROOT/scripts/build_app.sh"
rm -rf "$STAGE" "$DMG"
mkdir -p "$STAGE"
ditto "$APP" "$STAGE/Sky MS.app"
ln -s /Applications "$STAGE/Applications"
hdiutil create -volname "Sky MS" -srcfolder "$STAGE" -ov -format UDZO "$DMG"
echo "DMG: $DMG"
