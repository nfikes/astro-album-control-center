# -*- mode: python ; coding: utf-8 -*-
# Start Album.exe, with the loading screen (owner 2026-11-26: "maybe it needs a
# fast loading screen"). Build from the repo root:
#     python tools/make_splash.py
#     python -m PyInstaller --noconfirm tools\album_launcher.spec
# then put dist\Start Album.exe in the repo root (with the album closed).
import os

HERE = SPECPATH                                   # tools/
ROOT = os.path.dirname(HERE)

a = Analysis([os.path.join(HERE, "album_launcher.py")], pathex=[], binaries=[], datas=[],
             hiddenimports=[], hookspath=[], runtime_hooks=[], excludes=[], noarchive=False)
pyz = PYZ(a.pure)
# The bootloader draws this before anything is unpacked: it is on screen within
# a moment of the double-click. album_launcher.splash() writes each step into
# the strip at the bottom and closes it once the album window is showing.
# Owner 2026-12-17: "the loading part should not steal screen focus", then "I like the little splash, I'm wondering
# where it went, and the loading bar should be in the splash scnreen." Back, NOT always on top, with the bar drawn as
# text in the strip (album_launcher.bar_text; Consolas so the block glyphs line up). A tool's restart sets
# PYINSTALLER_SUPPRESS_SPLASH_SCREEN=1 and passes --background: no splash at all.
splash = Splash(os.path.join(ROOT, "web", "icons", "splash.png"),
                binaries=a.binaries, datas=a.datas,
                text_pos=(40, 426), text_size=13, text_color="#c7d2fe", text_font="Consolas",
                text_default="\u2591" * 24 + "    0%  Unpacking\u2026", minify_script=True, always_on_top=False)
exe = EXE(pyz, a.scripts, splash, splash.binaries, a.binaries, a.datas, [],
          name="Start Album", debug=False, bootloader_ignore_signals=False, strip=False,
          upx=False, runtime_tmpdir=None, console=False,
          icon=[os.path.join(ROOT, "web", "icons", "icon.ico")])
