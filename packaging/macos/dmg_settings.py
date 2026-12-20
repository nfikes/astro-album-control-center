# dmgbuild settings for the Astro Album Control Center DMG (used by build_dmg.sh). The window: the app folder on
# the left, an arrow, Applications on the right; icon positions match make_dmg_background.py.
# build_dmg.sh passes: -D folder=<path to "Astro Album Control Center"> -D background=<tiff> -D icon=<icns>
import os.path

folder = defines["folder"]                        # noqa: F821 -- provided by dmgbuild
name = os.path.basename(folder)

format = "UDZO"
compression_level = 9
filesystem = "APFS"
files = [folder]
symlinks = {"Applications": "/Applications"}
icon = defines["icon"]                            # noqa: F821 -- volume icon
background = defines["background"]                # noqa: F821

window_rect = ((200, 160), (540, 380))
default_view = "icon-view"
show_status_bar = False
show_tab_view = False
show_toolbar = False
show_pathbar = False
show_sidebar = False
show_icon_preview = False
include_icon_view_settings = True
icon_size = 112
text_size = 13
arrange_by = None
label_pos = "bottom"
icon_locations = {name: (140, 175), "Applications": (400, 175)}
hide_extensions = [name + ".app"]
