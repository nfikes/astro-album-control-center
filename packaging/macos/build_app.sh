#!/bin/sh
# Build "Astro Album Control Center.app" (and its uninstaller) for Apple Silicon Macs, from a git commit.
#
#   packaging/macos/build_app.sh [commit]          # default: HEAD
#   AACC_VERSION=0.2.0-alpha packaging/macos/build_app.sh <commit>
#
# Output: packaging/macos/build/out/Astro Album Control Center/
#           Astro Album Control Center.app
#           Uninstall Astro Album Control Center.app
#
# The source is `git archive <commit>`, never the working folder, so untracked or ignored files (your own
# app/data, which holds a real location) can never reach a build. Needs: macOS on arm64, the Xcode Command Line
# Tools (clang, codesign, iconutil), and network access for python-build-standalone and PyPI wheels.
set -eu

COMMIT_ARG="${1:-HEAD}"
VERSION="${AACC_VERSION:-0.2.0-alpha}"
NAME="Astro Album Control Center"
BUNDLE_ID="io.github.nfikes.astro-album-control-center"
MIN_MACOS="13.0"

# python-build-standalone, pinned (CPython 3.13.18, aarch64-apple-darwin, install_only)
PBS_TAG="20261215"
PBS_FILE="cpython-3.13.18+${PBS_TAG}-aarch64-apple-darwin-install_only.tar.gz"
PBS_SHA256="181427362c2020b901e316118aecf7f1c8960a5cba34981c597e2dde35b01793"
# pywebview depends on proxy_tools, which PyPI has only as an sdist (pure Python): pinned by hash, built here.
PROXY_TOOLS_SDIST="proxy_tools-0.1.0.tar.gz"
PROXY_TOOLS_SHA256="ccb3751f529c047e2d8a58440d86b205303cf0fe8146f784d1cbcd94f0a28010"

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'build_app.sh: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || die "build on an Apple Silicon Mac"
HERE="$(cd "$(dirname "$0")" && pwd -P)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
COMMIT="$(git -C "$REPO" rev-parse --verify "${COMMIT_ARG}^{commit}")" || die "no such commit: $COMMIT_ARG"
SHORT="$(printf %s "$COMMIT" | cut -c1-9)"
BUILD="$HERE/build"
CACHE="$BUILD/cache"
STAGE="$BUILD/stage"
OUT="$BUILD/out/$NAME"
APP="$OUT/$NAME.app"
RES="$APP/Contents/Resources"
RT="$RES/runtime"
SP="$RT/lib/python3.13/site-packages"
mkdir -p "$CACHE"
umask 022

say "Astro Album Control Center $VERSION from commit $SHORT"
rm -rf "$STAGE" "$OUT"
mkdir -p "$STAGE/src" "$APP/Contents/MacOS" "$RES"

# 1. Source: exactly the commit
git -C "$REPO" archive --format=tar "$COMMIT" | tar -x -C "$STAGE/src"
PK="$STAGE/src/packaging/macos"           # the packaging files as committed, too
[ -f "$PK/launcher.c" ] || die "commit $SHORT has no packaging/macos (build from a commit that includes it)"

# 2. Runtime: python-build-standalone, verified
if [ ! -f "$CACHE/$PBS_FILE" ]; then
  say "downloading $PBS_FILE"
  curl -sSfL -o "$CACHE/$PBS_FILE.part" \
    "https://github.com/astral-sh/python-build-standalone/releases/download/$PBS_TAG/$PBS_FILE"
  mv "$CACHE/$PBS_FILE.part" "$CACHE/$PBS_FILE"
fi
echo "$PBS_SHA256  $CACHE/$PBS_FILE" | shasum -a 256 -c - >/dev/null || die "python-build-standalone checksum mismatch"
mkdir -p "$STAGE/pbs"
tar -xzf "$CACHE/$PBS_FILE" -C "$STAGE/pbs"
mv "$STAGE/pbs/python" "$RT"
PY="$RT/bin/python3"
"$PY" -V

# 3. Wheels, with the runtime's own pip, natively on this Mac (sys_platform == "darwin" markers apply, so
#    pywebview's PyObjC dependencies are installed; the 0.1.0 cross-install from Linux silently dropped them).
say "building the proxy_tools wheel from its pinned sdist"
WHEELS="$STAGE/wheelhouse"
mkdir -p "$WHEELS"
if [ ! -f "$CACHE/$PROXY_TOOLS_SDIST" ]; then
  "$PY" -s -E -m pip download -q --disable-pip-version-check --no-deps --no-binary=:all: \
    "proxy_tools==0.1.0" -d "$CACHE"
fi
echo "$PROXY_TOOLS_SHA256  $CACHE/$PROXY_TOOLS_SDIST" | shasum -a 256 -c - >/dev/null || die "proxy_tools sdist checksum mismatch"
"$PY" -s -E -m pip wheel -q --disable-pip-version-check --no-deps --no-build-isolation \
  "$CACHE/$PROXY_TOOLS_SDIST" -w "$WHEELS" 2>/dev/null \
  || "$PY" -s -E -m pip wheel -q --disable-pip-version-check --no-deps "$CACHE/$PROXY_TOOLS_SDIST" -w "$WHEELS"

say "installing requirements.txt (binary wheels for macOS $MIN_MACOS arm64)"
"$PY" -s -E -m pip install -q --disable-pip-version-check --no-warn-script-location \
  --only-binary=:all: --platform "macosx_$(echo "$MIN_MACOS" | tr . _)_arm64" \
  --python-version 3.13 --implementation cp --abi cp313 \
  --target "$SP" --upgrade --find-links "$WHEELS" \
  -c "$PK/constraints.txt" -r "$STAGE/src/requirements.txt"
rm -rf "$SP/bin"                      # console scripts with build-machine shebangs; the app never uses them
find "$RT" -name __pycache__ -type d -prune -exec rm -rf {} +

say "checking the runtime"
"$PY" -s -E -c "import webview, objc, AppKit, WebKit, cv2, numpy, PIL, scipy, psutil, torch, bm3d; \
print('imports ok: pywebview', webview.__version__ if hasattr(webview, '__version__') else '?', \
'| opencv', cv2.__version__, '| numpy', numpy.__version__, '| torch', torch.__version__)" \
  || die "a required module does not import in the bundled runtime"
if grep -rIl --exclude-dir=__pycache__ "$STAGE" "$RT" >/dev/null 2>&1; then
  grep -rIl --exclude-dir=__pycache__ "$STAGE" "$RT" | head >&2
  die "build-machine paths leaked into the runtime"
fi
# Every native library must load on the minimum macOS. bm4d (BM3D denoiser) is the known exception: see below.
NEWER="$(find "$RT" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 | xargs -0 -n1 sh -c '
  v=$(otool -l "$0" 2>/dev/null | awk "/LC_BUILD_VERSION/{f=1} f&&/minos/{print \$2; exit}")
  [ -n "$v" ] && [ "$(printf "%s\n%s\n" "$v" "'"$MIN_MACOS"'" | sort -V | tail -1)" != "'"$MIN_MACOS"'" ] && echo "$v $0"
' || true)"
if [ -n "$NEWER" ]; then
  echo "native libraries that need a newer macOS than $MIN_MACOS:"
  printf '%s\n' "$NEWER" | sed "s|$RT/||"
  printf '%s\n' "$NEWER" | grep -v '/bm4d/' >/dev/null && die "unexpected library above macOS $MIN_MACOS"
fi

# Never write bytecode inside the signed bundle, in any Python the app starts (sitecustomize runs even with -s -E);
# instead ship precompiled, never-revalidated .pyc files so start-up stays fast.
cat > "$RT/lib/python3.13/sitecustomize.py" <<'EOF'
# Runs in every Python process the app starts (even with -s -E). Packaging-level settings for the macOS app:
import sys
sys.dont_write_bytecode = True          # the .app is signed: never write .pyc into it
# The server must get its port back right after a quit. Without SO_REUSEADDR the port stays taken for ~30-60 s
# (TIME_WAIT), the server walks on to 8791 while the window loads 8790, and the app opens white after a 15 s wait.
# On macOS/Linux SO_REUSEADDR never lets two live servers share a port. (Also sent to the app as a serve.py diff.)
import socketserver
socketserver.TCPServer.allow_reuse_address = True
EOF
say "precompiling the runtime"
# -d: a .pyc records its source path, and without it that is this build folder under your home folder (your user
# name). Record the path inside the app instead, then refuse the build if any .pyc still names the home folder.
"$PY" -s -E -m compileall -q -f -j 0 --invalidation-mode unchecked-hash -d "runtime/lib/python3.13" "$RT/lib/python3.13" >/dev/null 2>&1 || true
if grep -rlF --include='*.pyc' "$HOME" "$RT" >/dev/null 2>&1; then
  echo "$(grep -rlF --include='*.pyc' "$HOME" "$RT" | wc -l | tr -d ' ') .pyc files still name the home folder" >&2
  die "build-machine paths leaked into the precompiled runtime"
fi

# 4. The app's own files
say "copying the app"
A="$RES/aacc"
mkdir -p "$A/app"
for f in launch.py requirements.txt LICENSE README.md; do cp "$STAGE/src/$f" "$A/"; done
for d in src web tools pipeline defaults; do cp -R "$STAGE/src/app/$d" "$A/app/"; done
printf '%s+%s\n' "$VERSION" "$SHORT" > "$A/.bundle_version"
cp "$PK/mac_start.py" "$RES/mac_start.py"

# 5. Icon: the app's official icon (app/web/icons/icon-512.png, the North America Nebula -- the same artwork as
#    the Windows app's icon.ico) on the macOS icon grid. A 1024 px app/web/icons/icon-1024.png is used if present.
say "making the icon"
ICON="$STAGE/icon"
mkdir -p "$ICON/AppIcon.iconset"
ART="$STAGE/src/app/web/icons/icon-1024.png"
[ -f "$ART" ] || ART="$STAGE/src/app/web/icons/icon-512.png"
"$PY" -s -E "$PK/make_icon.py" "$ART" "$ICON/icon-1024.png"
for s in 16 32 128 256 512; do
  sips -z "$s" "$s" "$ICON/icon-1024.png" --out "$ICON/AppIcon.iconset/icon_${s}x${s}.png" >/dev/null
  d=$((s * 2))
  sips -z "$d" "$d" "$ICON/icon-1024.png" --out "$ICON/AppIcon.iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICON/AppIcon.iconset" -o "$RES/AppIcon.icns"
cp "$ICON/icon-1024.png" "$BUILD/AppIcon-1024.png"     # for the DMG

# 6. The main executable: a small compiled launcher that embeds the bundled Python (see launcher.c)
say "compiling the launcher"
clang -O2 -Wall -mmacosx-version-min="$MIN_MACOS" -arch arm64 \
  -I "$RT/include/python3.13" "$PK/launcher.c" \
  -L "$RT/lib" -lpython3.13 -Wl,-rpath,@executable_path/../Resources/runtime/lib \
  -o "$APP/Contents/MacOS/$NAME"

# 7. Info.plist
PLIST_VERSION="$(printf %s "$VERSION" | sed 's/[^0-9.].*$//')"     # 0.2.0-alpha -> 0.2.0 (Apple wants numbers)
cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>$NAME</string>
  <key>CFBundleDisplayName</key><string>$NAME</string>
  <key>CFBundleExecutable</key><string>$NAME</string>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleShortVersionString</key><string>$PLIST_VERSION</string>
  <key>CFBundleVersion</key><string>$PLIST_VERSION</string>
  <key>AACCVersion</key><string>$VERSION</string>
  <key>AACCCommit</key><string>$COMMIT</string>
  <key>NSHumanReadableCopyright</key><string>$VERSION ($SHORT). Licensed under the terms in LICENSE.</string>
  <key>LSMinimumSystemVersion</key><string>$MIN_MACOS</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.photography</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
  <key>NSAppTransportSecurity</key>
  <dict>
    <key>NSAllowsLocalNetworking</key><true/>
    <key>NSExceptionDomains</key>
    <dict>
      <key>localhost</key><dict><key>NSExceptionAllowsInsecureHTTPLoads</key><true/></dict>
      <key>127.0.0.1</key><dict><key>NSExceptionAllowsInsecureHTTPLoads</key><true/></dict>
    </dict>
  </dict>
  <key>NSLocationWhenInUseUsageDescription</key>
  <string>Only when you press "Use my location": your position sets your observing site, so the app can work out which objects are above your horizon, when it is dark, and your local weather and cloud forecast.</string>
  <key>NSLocationUsageDescription</key>
  <string>Only when you press "Use my location": your position sets your observing site, so the app can work out which objects are above your horizon, when it is dark, and your local weather and cloud forecast.</string>
</dict>
</plist>
EOF
plutil -lint "$APP/Contents/Info.plist" >/dev/null
printf 'APPL????' > "$APP/Contents/PkgInfo"

# 8. The uninstaller, next to the app
say "building the uninstaller"
UN="$OUT/Uninstall $NAME.app"
osacompile -o "$UN" "$PK/uninstaller.applescript"
plutil -replace CFBundleIdentifier -string "$BUNDLE_ID.uninstaller" "$UN/Contents/Info.plist"
plutil -replace CFBundleName -string "Uninstall $NAME" "$UN/Contents/Info.plist"
plutil -replace CFBundleShortVersionString -string "$PLIST_VERSION" "$UN/Contents/Info.plist"

# 9. Modes, extended attributes, signature (ad-hoc, inside-out, last)
say "signing (ad-hoc)"
chmod -R u+rwX,go+rX,go-w "$OUT"
xattr -cr "$OUT"
find "$RES" -type f \( -name '*.so' -o -name '*.dylib' \) -print0 | xargs -0 -n 50 codesign --force --sign - 2>/dev/null
codesign --force --sign - "$RT/bin/python3.13"
codesign --force --sign - --identifier "$BUNDLE_ID" "$APP"
codesign --force --deep --sign - "$UN"
codesign --verify --deep --strict --verbose=2 "$APP" 2>&1 | tail -2
codesign --verify --deep --strict "$UN"

rm -rf "$STAGE"
say "done: $OUT"
du -sh "$APP" | sed "s|$BUILD/||"
