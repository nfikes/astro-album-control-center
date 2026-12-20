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


PORT = 8790                                              # launch.py's port


def _server_procs():
    """This library's own server processes (python3 .../Application Support/.../app/src/serve.py)."""
    try:
        import psutil
    except ImportError:
        return []
    mine = str(SUP / "app" / "src" / "serve.py")
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if mine in (p.info["cmdline"] or []):
                out.append(p)
        except Exception:  # noqa: BLE001
            pass
    return out


def _stop_servers(timeout: float = 3.0) -> None:
    procs = _server_procs()
    if not procs:
        return
    import psutil
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    print(f"stopped {len(procs)} server process(es)")


def _port_free(port: int) -> bool:
    """True when the server will be able to bind the port (it binds with SO_REUSEADDR, see sitecustomize.py)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


_LOCK = None


def _single_instance(splash) -> None:
    """One copy of the app per library. A copy that is still quitting gets a few seconds to finish; a copy that is
    running normally is brought to the front and this one exits (macOS usually does that itself, except while the
    old copy is mid-quit -- the case that started two servers in testing)."""
    global _LOCK
    import fcntl
    _LOCK = open(SUP / ".instance.lock", "a+")
    for i in range(100):                                   # up to 10 s
        try:
            fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError:
            if i == 5:
                splash.step("Waiting for the previous session to close…", 12)
            time.sleep(0.1)
    print("another copy is running: bringing it to the front")
    try:
        import AppKit
        me = AppKit.NSRunningApplication.currentApplication()
        for other in AppKit.NSRunningApplication.runningApplicationsWithBundleIdentifier_(me.bundleIdentifier()):
            if other.processIdentifier() != me.processIdentifier():
                other.activateWithOptions_(AppKit.NSApplicationActivateAllWindows)
    except Exception:  # noqa: BLE001
        pass
    os._exit(0)


def _quit_now(*_args) -> None:
    """The splash's Cancel button (and ⌘Q before the window exists): stop the server and leave."""
    _stop_servers(1.5)
    os._exit(0)


def _stop_server_on_quit() -> None:
    """⌘Q (or Quit in the Dock) ends the process from inside AppKit without returning to launch.py, which is where
    the server would be stopped -- 0.1.0 left it running and the next launch got a blank window. Stop it here."""
    import atexit
    atexit.register(_stop_servers, 2.0)
    try:
        import AppKit
        AppKit.NSNotificationCenter.defaultCenter().addObserverForName_object_queue_usingBlock_(
            AppKit.NSApplicationWillTerminateNotification, None, None, lambda note: _stop_servers(2.0))
    except Exception as e:  # noqa: BLE001
        print(f"quit hook: {e!r}")


try:
    from Foundation import NSObject

    class _CancelTarget(NSObject):
        def cancel_(self, sender):
            print("start-up cancelled from the splash")
            _quit_now()
except Exception:  # noqa: BLE001 -- no PyObjC: no splash either
    _CancelTarget = None


class Splash:
    """Native start-up screen: app/web/icons/splash.png, a status line and a progress bar. It stays in front, and the
    app's window is kept invisible, until the page inside that window has finished loading; then the splash fades
    out and the window fades in. Cosmetic only: any failure here is ignored and the app starts without it."""

    TIMEOUT_S = 90.0
    W, H = 840, 450

    def __init__(self) -> None:
        self.win = self.label = self.bar = None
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
            w, h = self.W, self.H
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
            # the dark strip along the bottom of splash.png: status on the left, version on the right, bar under them
            label = AppKit.NSTextField.labelWithString_("Starting…")
            label.setFrame_(NSMakeRect(40, 30, 520, 20))
            label.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.88, 1.0))
            label.setFont_(AppKit.NSFont.systemFontOfSize_(13))
            view.addSubview_(label)
            ver = (SRC / ".bundle_version").read_text(encoding="utf-8").strip().split("+")[0]
            vlabel = AppKit.NSTextField.labelWithString_(f"Version {ver}")
            vlabel.setFrame_(NSMakeRect(w - 240, 30, 200, 20))
            vlabel.setAlignment_(AppKit.NSTextAlignmentRight)
            vlabel.setTextColor_(AppKit.NSColor.colorWithWhite_alpha_(0.55, 1.0))
            vlabel.setFont_(AppKit.NSFont.systemFontOfSize_(12))
            view.addSubview_(vlabel)
            bar = AppKit.NSProgressIndicator.alloc().initWithFrame_(NSMakeRect(40, 12, w - 80, 12))
            bar.setStyle_(AppKit.NSProgressIndicatorStyleBar)
            bar.setIndeterminate_(False)
            bar.setControlSize_(AppKit.NSControlSizeSmall)
            bar.setMinValue_(0.0)
            bar.setMaxValue_(100.0)
            bar.setDoubleValue_(3.0)
            view.addSubview_(bar)
            # a way out while starting: "Cancel" in the top-right corner (also Esc / ⌘.)
            cancel = AppKit.NSButton.buttonWithTitle_target_action_("Cancel", None, None)
            cancel.setBezelStyle_(AppKit.NSBezelStyleRounded)
            cancel.setControlSize_(AppKit.NSControlSizeSmall)
            cancel.setFont_(AppKit.NSFont.systemFontOfSize_(11))
            cancel.sizeToFit()
            cw = cancel.frame().size.width
            cancel.setFrameOrigin_((w - cw - 14, h - 34))
            cancel.setKeyEquivalent_("\x1b")
            self._cancel_target = _CancelTarget.alloc().init()
            cancel.setTarget_(self._cancel_target)
            cancel.setAction_("cancel:")
            view.addSubview_(cancel)
            win.setContentView_(view)
            win.center()
            win.orderFrontRegardless()
            app.activateIgnoringOtherApps_(True)
            self.win, self.label, self.bar = win, label, bar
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

    def step(self, text: str, percent: float) -> None:
        if self.win is None:
            return
        self.label.setStringValue_(text)
        self.bar.setDoubleValue_(max(self.bar.doubleValue(), percent))
        self.pump()

    def hide(self) -> None:
        if self.win is not None:
            self.win.orderOut_(None)

    _WK = None

    @classmethod
    def _find_webview(cls, view):
        """pywebview's view is its own WKWebView subclass, so test the class, not the class name."""
        if view is None:
            return None
        if cls._WK is None:
            import WebKit
            cls._WK = WebKit.WKWebView
        if view.isKindOfClass_(cls._WK):
            return view
        for sub in view.subviews() or []:
            found = Splash._find_webview(sub)
            if found is not None:
                return found
        return None

    def hand_over_when_loaded(self) -> None:
        """Poll on the main run loop (it runs once pywebview starts): hide the app window the moment it appears,
        drive the bar from the page's real load progress, and swap splash -> window when the page is done."""
        if self.win is None:
            return
        AppKit, sp = self.AppKit, self
        st = {"app": None, "done_at": None, "shown": False}

        def show_app(timer=None) -> None:
            if st["shown"]:
                return
            st["shown"] = True
            app_win = st["app"]
            print(f"handed over after {time.time() - START:.1f}s")
            AppKit.NSAnimationContext.beginGrouping()
            AppKit.NSAnimationContext.currentContext().setDuration_(0.35)
            sp.win.animator().setAlphaValue_(0.0)
            if app_win is not None:
                app_win.animator().setAlphaValue_(1.0)
            AppKit.NSAnimationContext.endGrouping()
            AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.4, False, lambda t: sp.win.orderOut_(None))
            if app_win is not None:
                app_win.makeKeyAndOrderFront_(None)
            AppKit.NSApp.activateIgnoringOtherApps_(True)

        def tick(timer) -> None:
            try:
                now = time.time()
                if st["app"] is None:
                    for w in AppKit.NSApp.windows():
                        if w is not sp.win and w.frame().size.width > 400 and sp._find_webview(w.contentView()):
                            st["app"] = w
                            w.setAlphaValue_(0.0)            # invisible until its page has loaded
                            print(f"window created after {now - START:.1f}s")
                            sp.step("Loading the album…", 55)
                            break
                    else:
                        sp.step("Starting the server…", 45)
                if st["app"] is not None:
                    wv = sp._find_webview(st["app"].contentView())
                    prog = float(wv.estimatedProgress()) if wv is not None else 0.0
                    loading = bool(wv.isLoading()) if wv is not None else True
                    sp.bar.setDoubleValue_(max(sp.bar.doubleValue(), 55 + 40 * prog))
                    if not loading and prog >= 1.0:
                        if st["done_at"] is None:
                            st["done_at"] = now
                            sp.label.setStringValue_("Ready")
                            sp.bar.setDoubleValue_(100)
                        elif now - st["done_at"] > 0.6:           # let the page paint its first frame
                            timer.invalidate()
                            show_app()
                if now - sp.t0 > sp.TIMEOUT_S:
                    timer.invalidate()
                    show_app()
            except Exception as e:  # noqa: BLE001
                print(f"splash: {e!r}")
                timer.invalidate()
                show_app()

        AppKit.NSTimer.scheduledTimerWithTimeInterval_repeats_block_(0.05, True, tick)


START = time.time()


def main() -> None:
    _log_to_file()
    splash = Splash()
    SUP.mkdir(parents=True, exist_ok=True)
    splash.step("Preparing your library…", 10)
    _sync_code()
    _link_read_only()
    _single_instance(splash)
    splash.step("Checking for a previous session…", 25)
    _stop_servers()                                      # a server left behind by a crash would take the port
    t = time.time()
    while not _port_free(PORT) and time.time() - t < 10:
        splash.step("Waiting for the previous session to close…", 28)
        time.sleep(0.2)
    if not _port_free(PORT):
        print(f"port {PORT} is busy with another program")
    print(f"ready to start after {time.time() - START:.1f}s")
    _stop_server_on_quit()
    splash.step("Starting the server…", 35)
    try:
        import webview  # noqa: F401 -- launch.py opens its window with it; without it no event loop ever runs
        splash.hand_over_when_loaded()
    except Exception:  # noqa: BLE001
        splash.hide()
    os.chdir(SUP)
    sys.argv = [str(SUP / "launch.py"), *sys.argv[1:]]
    sys.path[0:0] = [str(SUP)]
    runpy.run_path(str(SUP / "launch.py"), run_name="__main__")


if __name__ == "__main__":
    main()
