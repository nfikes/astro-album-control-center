#!/bin/sh
# Build the styled drag-to-Applications DMG from the output of build_app.sh.
#
#   packaging/macos/build_dmg.sh            # after build_app.sh
#
# Output (packaging/macos/build/dist/):
#   Astro-Album-Control-Center-<version>-arm64.dmg
#   Astro-Album-Control-Center-<version>-arm64.dmg.sha256
#   manifest.json        every file in the DMG: path, size, SHA-256 (+ the commit it was built from)
#
# Needs dmgbuild in a throwaway venv at packaging/macos/build/dmgvenv (created on first run; PyPI download).
set -eu
NAME="Astro Album Control Center"
HERE="$(cd "$(dirname "$0")" && pwd -P)"
BUILD="$HERE/build"
FOLDER="$BUILD/out/$NAME"
APP="$FOLDER/$NAME.app"
DIST="$BUILD/dist"
[ -d "$APP" ] || { echo "build_dmg.sh: run build_app.sh first" >&2; exit 1; }
codesign --verify --deep --strict "$APP" || { echo "build_dmg.sh: the app's signature is broken" >&2; exit 1; }

VERSION="$(/usr/libexec/PlistBuddy -c 'Print :AACCVersion' "$APP/Contents/Info.plist")"
COMMIT="$(/usr/libexec/PlistBuddy -c 'Print :AACCCommit' "$APP/Contents/Info.plist")"
DMG="$DIST/Astro-Album-Control-Center-$VERSION-arm64.dmg"

VENV="$BUILD/dmgvenv"
if [ ! -x "$VENV/bin/dmgbuild" ]; then
  PY="$BUILD/cache/rt/python/bin/python3"; [ -x "$PY" ] || PY=python3
  "$PY" -m venv "$VENV"
  "$VENV/bin/python" -m pip install -q --disable-pip-version-check "dmgbuild==2.0.0" "pillow>=11"
fi

# Folder icon: the app's icon on the "Astro Album Control Center" folder, so the DMG shows it, not a plain folder
"$VENV/bin/python" - "$FOLDER" "$APP/Contents/Resources/AppIcon.icns" <<'PY' 2>/dev/null || echo "(folder icon skipped)"
import sys, subprocess
subprocess.run(["osascript", "-l", "JavaScript", "-e",
  'ObjC.import("AppKit"); var a=$.NSProcessInfo.processInfo.arguments; '
  '$.NSWorkspace.sharedWorkspace.setIconForFileOptions($.NSImage.alloc.initWithContentsOfFile(a.objectAtIndex(a.count-1)), a.objectAtIndex(a.count-2), 0)',
  sys.argv[1], sys.argv[2]], check=True, capture_output=True)
PY

# Background: 1x + 2x joined into one Retina TIFF
mkdir -p "$DIST" "$BUILD/dmgtmp"
"$VENV/bin/python" "$HERE/make_dmg_background.py" "$BUILD/dmgtmp"
tiffutil -cathidpicheck "$BUILD/dmgtmp/dmg_background.png" "$BUILD/dmgtmp/dmg_background@2x.png" \
  -out "$BUILD/dmgtmp/background.tiff" >/dev/null 2>&1

rm -f "$DMG"
"$VENV/bin/dmgbuild" -s "$HERE/dmg_settings.py" \
  -D folder="$FOLDER" -D background="$BUILD/dmgtmp/background.tiff" \
  -D icon="$APP/Contents/Resources/AppIcon.icns" \
  "$NAME" "$DMG"
rm -rf "$BUILD/dmgtmp"

( cd "$DIST" && shasum -a 256 "$(basename "$DMG")" > "$(basename "$DMG").sha256" )

# manifest.json: every file inside the DMG, read back from the mounted image
MNT="$(mktemp -d /tmp/aacc-dmg.XXXXXX)"
hdiutil attach -nobrowse -readonly -mountpoint "$MNT" "$DMG" >/dev/null
"$VENV/bin/python" - "$MNT" "$DIST/manifest.json" "$VERSION" "$COMMIT" "$(basename "$DMG")" "$(cut -d' ' -f1 "$DMG.sha256")" <<'PY'
import hashlib, json, os, sys
mnt, out, version, commit, dmg, dmg_sha = sys.argv[1:7]
files = []
for root, dirs, names in os.walk(mnt):
    dirs[:] = sorted(d for d in dirs if d not in (".fseventsd", ".Trashes"))
    for n in sorted(names):
        p = os.path.join(root, n)
        rel = os.path.relpath(p, mnt)
        if os.path.islink(p):
            files.append({"path": rel, "link": os.readlink(p)})
            continue
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        files.append({"path": rel, "size": os.path.getsize(p), "sha256": h.hexdigest()})
json.dump({"dmg": dmg, "dmg_sha256": dmg_sha, "version": version, "commit": commit, "files": files},
          open(out, "w"), indent=1)
print(f"manifest: {len(files)} files")
PY
hdiutil detach "$MNT" >/dev/null && rmdir "$MNT"

ls -l "$DMG" | awk '{printf "%s  %.0f MB\n", $NF, $5/1048576}'
cat "$DMG.sha256"
