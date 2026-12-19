#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/dist/Sky MS.app"
VERSION="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$ROOT/packaging/Info.plist")"
OUT="$ROOT/dist/Sky MS-$VERSION.dmg"
STAGE="$ROOT/dist/dmg-stage"
RWDMG="$ROOT/dist/SkyMS-rw.dmg"
BG="$ROOT/packaging/assets/dmg-background.png"
VOL="Sky MS"
[ -d "$APP" ] || "$ROOT/scripts/build_app.sh"

rm -rf "$STAGE" "$OUT" "$RWDMG"
mkdir -p "$STAGE/.background"
ditto "$APP" "$STAGE/Sky MS.app"
ln -s /Applications "$STAGE/Applications"
cp "$BG" "$STAGE/.background/background.png"
cp "$ROOT/packaging/assets/AppIcon.icns" "$STAGE/.VolumeIcon.icns"

hdiutil create -volname "$VOL" -srcfolder "$STAGE" -fs HFS+ -format UDRW -ov "$RWDMG" >/dev/null
MNT="/Volumes/$VOL"
hdiutil detach "$MNT" >/dev/null 2>&1 || true
hdiutil attach -nobrowse -readwrite "$RWDMG" >/dev/null
sleep 1

# Finder 布局：大图标视图 + 背景图 + 图标位置 + 隐藏工具栏/状态栏
osascript <<'APPLESCRIPT' || true
tell application "Finder"
    tell disk "Sky MS"
        open
        set current view of container window to icon view
        set toolbar visible of container window to false
        set statusbar visible of container window to false
        set the bounds of container window to {260, 180, 940, 633}
        set viewOptions to the icon view options of container window
        set arrangement of viewOptions to not arranged
        set icon size of viewOptions to 112
        set text size of viewOptions to 13
        set background picture of viewOptions to file ".background:background.png"
        set position of item "Sky MS.app" of container window to {180, 235}
        set position of item "Applications" of container window to {500, 235}
        update without registering applications
        delay 1
        close
        open
        update without registering applications
        delay 1
    end tell
end tell
APPLESCRIPT

if command -v SetFile >/dev/null 2>&1; then SetFile -a C "$MNT" || true; fi
sync
hdiutil detach "$MNT" >/dev/null
hdiutil convert "$RWDMG" -format UDZO -imagekey zlib-level=9 -ov -o "$OUT" >/dev/null
rm -f "$RWDMG"
rm -rf "$STAGE"
echo "DMG: $OUT"
