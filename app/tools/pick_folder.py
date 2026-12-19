"""Open a native folder chooser and print the chosen path as JSON.

WHY THIS IS ITS OWN SCRIPT
--------------------------
serve.py used to build this dialog inside its own process, on a worker
thread. That works when the album is started with `python serve.py`, and it
is dead in `Start Album.exe`: the frozen bundle carries no `_tkinter.pyd`,
so the import raised and the one button that tells the album where the
telescope is returned an error instead of a folder.

Bundling Tcl/Tk would fix that build. Running the dialog out-of-process
fixes every build, including the one already on disk, and it is better
besides: Tk insists on owning the thread it was created on, serve.py is
single-threaded, and a modal nobody has answered yet cannot hold up the
album's own page if it lives in another process. It can also simply be
killed on timeout, which a thread cannot.

Prints one line of JSON: {"path": "..."} — empty path means cancelled.
"""
from __future__ import annotations

import json
import sys


def main() -> int:
    title = (sys.argv[1] if len(sys.argv) > 1
             else "Choose the telescope folder (or any drive)")
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as e:
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)      # else it opens behind
        path = filedialog.askdirectory(title=title, mustexist=True)
        root.destroy()
    except Exception as e:                     # no display, no Tk
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 1
    print(json.dumps({"path": path or ""}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
