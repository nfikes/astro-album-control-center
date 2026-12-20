"""Start-up script inside Astro Album Control Center.app (Contents/Resources/mac_start.py).

The .app is signed and may be read-only (App Translocation, a mounted DMG), so nothing is ever written inside
it. Everything the app writes -- library, settings, logs, the window's web profile -- lives in

    ~/Library/Application Support/Astro Album Control Center/

which this script prepares before handing over to the normal launch.py:

* the small code folders (app/src, app/tools, app/pipeline) and launch.py are COPIED there whenever the
  bundle's version stamp changes (an update), so the app runs exactly as from source;
* the big read-only folders (app/web, app/defaults, ~280 MB) are SYMLINKED back into the bundle, re-pointed on
  every launch so they stay right after the app is moved, replaced or translocated.

Started by the bundle's compiled launcher (Contents/MacOS/Astro Album Control Center), which embeds the
bundled Python with -s -E -B semantics.
"""
import os
import runpy
import shutil
import sys
import time
from pathlib import Path

APP_NAME = "Astro Album Control Center"
RES = Path(__file__).resolve().parent                  # .../Contents/Resources
SRC = RES / "aacc"                                       # launch.py, app/{src,web,tools,pipeline,defaults}, ...
SUP = Path.home() / "Library" / "Application Support" / APP_NAME
COPIED = ("app/src", "app/tools", "app/pipeline")        # small code folders, replaced on update
LINKED = ("app/web", "app/defaults")                     # big read-only folders, symlinked into the bundle
KEEP_ON_UPDATE = ("app/pipeline/models",)                # downloaded at run time (git-ignored): never replaced
FILES = ("launch.py", "requirements.txt", "LICENSE", "README.md")


def _log_to_file() -> None:
    """Started from Finder there is no terminal: keep this script's own output in a log next to server.log."""
    try:
        SUP.mkdir(parents=True, exist_ok=True)
        f = open(SUP / "launcher.log", "a", buffering=1, encoding="utf-8")
        f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {APP_NAME} from {RES.parent.parent}\n")
        sys.stdout = sys.stderr = f
    except OSError:
        pass


def _sync_code() -> None:
    stamp_file = SUP / ".bundle_version"
    stamp = (SRC / ".bundle_version").read_text(encoding="utf-8").strip()
    if stamp_file.exists() and stamp_file.read_text(encoding="utf-8").strip() == stamp \
            and all((SUP / d).is_dir() for d in COPIED) and (SUP / "launch.py").is_file():
        return
    print(f"installing code for {stamp}")
    kept = SUP / ".kept_on_update"
    shutil.rmtree(kept, ignore_errors=True)
    for k in KEEP_ON_UPDATE:                               # park run-time downloads while the folder is replaced
        if (SUP / k).is_dir():
            (kept / k).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(SUP / k), str(kept / k))
    for d in COPIED:
        dst = SUP / d
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(SRC / d, dst, symlinks=True)
    for k in KEEP_ON_UPDATE:
        if (kept / k).is_dir():
            shutil.rmtree(SUP / k, ignore_errors=True)
            shutil.move(str(kept / k), str(SUP / k))
    shutil.rmtree(kept, ignore_errors=True)
    for f in FILES:
        if (SRC / f).is_file():
            shutil.copy2(SRC / f, SUP / f)
    stamp_file.write_text(stamp + "\n", encoding="utf-8")


def _link_read_only() -> None:
    for d in LINKED:
        link, target = SUP / d, SRC / d
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            if os.readlink(link) == str(target):
                continue
            link.unlink()
        elif link.exists():                                # a real folder from an older layout: set it aside
            link.rename(link.with_name(link.name + f".old-{int(time.time())}"))
        link.symlink_to(target, target_is_directory=True)


class Splash:
    """A native splash window (app/web/icons/splash.png with a status line), shown the moment the app starts and
    faded out once the app's own window is on screen -- like a desktop CAD/photo app's start-up screen. Purely
    cosmetic: any failure here is ignored and the app starts without it."""

    TIMEOUT_S = 90.0

    def __init__(self) -> None:
        self.win = self.label = None
        self.t0 = time.time()
        try:
            import AppKit
            from Foundation import NSMakeRect
            self.AppKit = AppKit
            app = AppKit.NSApplication.sharedApplication()
            app.setActivationPolicy_(AppKit.NSApplicationActivationPolicyRegular)
            img = AppKit.NSImage.alloc().initWithContentsOfFile_(str(SRC / "app" / "web" / "icons" / "splash.png"))
            if img is None:
                return
            w, h = 840, 450
            win = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
                NSMakeRect(0, 0, w, h), AppKit.NSWindowStyleMaskBorderless, AppKit.NSBackingStoreBuffered, False)
            win.setLevel_(AppKit.NSFloatingWindowLevel)
            win.setOpaque_(False)
            win.setBackgroundColor_(AppKit.NSColor.clearColor())
            win.setHasShadow_(True)
            win.setReleasedWhenClosed_(False)
            view = AppKit.NSView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
            view.setWantsLayer_(True)
            view.layer().setCornerRadius_(10.0)
            view.layer().setMasksToBounds_(True)
            iv = AppKit.NSImageView.alloc().initWithFrame_(NSMakeRect(0, 0, w, h))
            iv.setImage_(img)
            iv.setImageScaling_(AppKit.NSImageScaleAxesIndependently)
            view.addSubview_(iv)
            # status line and version in the dark strip along the bottom of splash.png
            label = AppKit.NSTextField.labelWithString_("Starting…")
            label.setFrame_(NSMakeRect(40, 22, 560, 22))
            label.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.85, 1.0))
            label.setFont_(AppKit.NSFont.systemFontOfSize_(13))
            view.addSubview_(label)
            ver = (SRC / ".bundle_version").read_text(encoding="utf-8").strip().split("+")[0]
            vlabel = AppKit.NSTextField.labelWithString_(f"Version {ver}")
            vlabel.setFrame_(NSMakeRect(w - 240, 22, 200, 22))
            vlabel.setAlignment_(AppKit.NSTextAlignmentRight)
            vlabel.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.55, 1.0))
            vlabel.setFont_(AppKit.NSFont.systemFontOfSize_(12))
            view.addSubview_(vlabel)
            spin = AppKit.NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(w - 40 - 230, 25, 16, 16))
            spin.setStyle_(AppKit.NSProgressIndicatorStyleSpinning)
            spin.setControlSize_(AppKit.NSControlSizeSmall)
            spin.setDisplayedWhenStopped_(False)
            view.addSubview_(spin)
            spin.startAnimation_(None)
            win.setContentView_(view)
            win.center()
            win.orderFrontRegardless()
            app.activateIgnoringOtherApps_(True)
            self.win, self.label = win, label
            self.pump()
        except Exception as e:  # noqa: BLE001 -- cosmetic only
            print(f"splash: {e!r}")
            self.win = None

    def pump(self, seconds: float = 0.03) -> None:
        """Draw now: before pywebview starts the app's event loop nothing else would."""
        if self.win is None:
            return
        try:
            from Foundation import NSDate, NSRunLoop
            NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))
        except Exception:  # noqa: BLE001
            pass

    def status(self, text: str) -> None:
        if self.label is not None:
            self.label.setStringValue_(text)
            self.pump()

    def close_when_app_window_shows(self) -> None:
        """Poll on the main run loop (it starts when pywebview does) and fade out once another window is visible."""
        if self.win is None:
            return
        AppKit, splash = self.AppKit, self
        state = {"seen": None}

        def tick(timer) -> None:
            try:
                others = [w for w in AppKit.NSApp.windows()
                          if w is not splash.win and w.isVisible() and w.frame().size.width > 400]
                now = time.time()
                if others and state["seen"] is None:
                    state["seen"] = now
                    splash.label.setStringValue_("Opening…")
                    splash.win.setLevel_(AppKit.NSNormalWindowLevel)
                if (state["seen"] is not None and now - state["seen"] > 1.2) or now - splash.t0 > splash.TIMEOUT_S:
                    timer.invalidate()
                    AppKit.NSAnimationContext.beginGrouping()
                    AppKit.NSAnimationContext.currentContext().setDuration_(0.35)
                    splash.win.animator().setAlphaValue_(0.0)
                    AppKit.NSAnimationContext.endGrouping()
                    AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.4, False, lambda t: splash.win.orderOut_(None))
                    if others:
                        others[0].makeKeyAndOrderFront_(None)
                        AppKit.NSApp.activateIgnoringOtherApps_(True)
            except Exception as e:  # noqa: BLE001
                print(f"splash: {e!r}")
                timer.invalidate()
                splash.win.orderOut_(None)

        AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.15, True, tick)


def main() -> None:
    _log_to_file()
    splash = Splash()
    SUP.mkdir(parents=True, exist_ok=True)
    splash.status("Preparing your library…")
    _sync_code()
    _link_read_only()
    splash.status("Starting the server…")
    try:
        import webview  # noqa: F401 -- launch.py opens its window with it; without it no event loop ever runs
        splash.close_when_app_window_shows()
    except Exception:  # noqa: BLE001
        if splash.win is not None:
            splash.win.orderOut_(None)
    os.chdir(SUP)
    sys.argv = [str(SUP / "launch.py"), *sys.argv[1:]]
    sys.path[0:0] = [str(SUP)]
    runpy.run_path(str(SUP / "launch.py"), run_name="__main__")


if __name__ == "__main__":
    main()
