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
# Owner 2026-12-19: "make the app splash have an actual real loading bar, with text to the side showing what is pre
# loading etc. So the splash actually shows exactly what is loading and getting setup." The bootloader's splash is a Tk
# script; its one text line now carries "percent|step|detail" (album_launcher.bar_text) and the script below draws a
# real bar, the percentage, the step beside it and the detail under it. The window stays withdrawn until it is placed
# in the middle (it used to show at the top-left corner for a second), and the image is no longer shrunk to PyInstaller's
# 760 x 480 default (the 840 x 450 picture was drawn at 760 x 407, its text strip cut off).
# 12-20: the splash had stopped appearing. The bootloader's Tcl never sources init.tcl, so the script-defined maths
# functions min() and max() do not exist there: the first status line threw inside its trace, the script stopped before
# `wm deiconify`, and the window stayed withdrawn (a full Tcl, where the script was tested, has them). Core commands only.
from PyInstaller.building import splash_templates as _st
_st.splash_canvas_setup = _st.splash_canvas_setup.replace("package require Tk", "package require Tk\nwm withdraw .", 1)
_st.splash_canvas_custom_font = r"""
font create myFont -family %(font)s -size %(font_size)d
font create myFontB -family %(font)s -size %(font_size)d -weight bold
font create myFontS -family %(font)s -size [expr {%(font_size)d - 2}]
"""
_st.splash_canvas_text = r"""
set bar_x0 40
set bar_x1 330
set bar_y0 [expr {$image_height - 50}]
set bar_y1 [expr {$bar_y0 + 8}]
.root.canvas create rectangle $bar_x0 $bar_y0 $bar_x1 $bar_y1 -fill #1b2040 -outline #343c70 -tag bartrack
.root.canvas create rectangle $bar_x0 $bar_y0 $bar_x0 $bar_y1 -fill #8fa3ff -outline "" -tag barfill
.root.canvas create text [expr {$bar_x1 + 12}] [expr {$bar_y0 + 4}] -fill %(color)s -font myFont -anchor w -tag barpct -text "0%%"
.root.canvas create text [expr {$bar_x1 + 62}] [expr {$bar_y0 + 4}] -fill #eef0ff -font myFontB -anchor w -tag barstep -text ""
.root.canvas create text $bar_x0 [expr {$image_height - 18}] -fill #8c95cc -font myFontS -anchor w -tag bardetail -text ""
proc splash_status {canvas _var args} {
    upvar $_var var
    global bar_x0 bar_x1 bar_y0 bar_y1
    set p [split $var "|"]
    if {[llength $p] >= 2 && [string is double -strict [lindex $p 0]]} {
        set pct [expr {double([lindex $p 0])}]
        if {$pct < 0.0} { set pct 0.0 }
        if {$pct > 100.0} { set pct 100.0 }
        $canvas coords barfill $bar_x0 $bar_y0 [expr {$bar_x0 + ($bar_x1 - $bar_x0) * $pct / 100.0}] $bar_y1
        $canvas itemconfigure barpct -text "[expr {int($pct)}]%%"
        $canvas itemconfigure barstep -text [lindex $p 1]
        $canvas itemconfigure bardetail -text [join [lrange $p 2 end] "|"]
    } else {
        $canvas itemconfigure barstep -text $var
    }
}
trace variable status_text w [list splash_status .root.canvas]
set status_text "%(default_text)s"
"""
_st.raise_window = r"""
update idletasks
wm geometry . +${x_position}+${y_position}
wm deiconify .
raise .
"""
splash = Splash(os.path.join(ROOT, "web", "icons", "splash.png"),
                binaries=a.binaries, datas=a.datas, max_img_size=(840, 450),
                text_pos=(40, 426), text_size=11, text_color="#c7d2fe", text_font="{Segoe UI}",
                text_default="1|Unpacking the app\u2026|Start Album.exe is unpacking its Python and WebView2 parts",
                minify_script=True, always_on_top=False)
exe = EXE(pyz, a.scripts, splash, splash.binaries, a.binaries, a.datas, [],
          name="Start Album", debug=False, bootloader_ignore_signals=False, strip=False,
          upx=False, runtime_tmpdir=None, console=False,
          icon=[os.path.join(ROOT, "web", "icons", "icon.ico")])
