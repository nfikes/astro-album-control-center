#!/usr/bin/env python3
"""Run a command under a watchdog: it cannot run forever, and it cannot orphan.

    python tools/run_watched.py -- python rescan.py
    python tools/run_watched.py --timeout 1800 --idle 600 -- python pipeline/pipelines.py m8
    python tools/run_watched.py --port 8777 --kill-port --detach-on "8777" \
        --pidfile .preview.pid -- python public_gallery/publish.py --preview
    python tools/run_watched.py --stop .preview.pid
    python tools/run_watched.py --selftest

WHY THIS EXISTS
---------------
On 2026-09-05 a wait-for-the-build loop was written as `until grep -q ...; do
:; done` — no sleep in the body. It span a CPU core for its full 600 s timeout
while the thing it was waiting for had already finished, and when it was
finally killed it left **two orphaned preview servers** holding port 8777, so
the next build could not tell which tree it was even looking at. Three separate
faults, one cause: nothing was watching.

  1. **A process ran far longer than its work.** A wall-clock timeout ends that.
  2. **It produced no output the whole time.** Silence is the signature of a
     spin loop, a deadlock, and a process waiting on a prompt nobody will
     answer — an idle timeout catches all three, and legitimate long work is
     unaffected because legitimate long work prints.
  3. **Killing the parent orphaned the children.** A bare kill on Windows drops
     the tree; taskkill /T (or psutil, when present) takes the whole thing.

WHAT IT WILL NOT DO
-------------------
It never kills on CPU usage alone. A stack, a warp and a GraXpert call all peg
a core for minutes and are meant to — CPU is not evidence of a fault, whereas
"no output for ten minutes" nearly always is. And the idle clock only starts
once the child has printed something, so a slow-starting process is not shot
during its own import.

Buffering matters here: a child that block-buffers into a pipe looks idle even
when it is working. PYTHONUNBUFFERED=1 and -u are forced into the environment
for python children for exactly that reason.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

EXIT_TIMEOUT = 124        # same convention as coreutils timeout(1)
EXIT_IDLE = 125
EXIT_PORT_BUSY = 126

IS_WIN = os.name == "nt"


# ------------------------------------------------------------ process tree ---

def kill_tree(pid: int, why: str = "") -> list[int]:
    """Kill a process and every descendant. Returns the pids it killed.

    Tries psutil first (accurate, cross-platform), then taskkill /T on Windows.
    A plain Popen.kill() is deliberately the LAST resort: it leaves the
    children running, which is the orphaned-server half of the fault this
    module exists to prevent.
    """
    killed: list[int] = []
    try:
        import psutil
        try:
            parent = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return killed
        procs = parent.children(recursive=True) + [parent]
        for p in procs:
            try:
                p.kill()
                killed.append(p.pid)
            except psutil.Error:
                pass
        psutil.wait_procs(procs, timeout=5)
        if killed:
            return killed
    except ImportError:
        pass

    if IS_WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                       capture_output=True)
        killed.append(pid)
    else:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
            killed.append(pid)
        except (ProcessLookupError, PermissionError):
            pass
    return killed


# -------------------------------------------------------------------- port ---

def port_listeners(port: int) -> list[int]:
    """Pids listening on a TCP port. Empty list if it cannot be determined."""
    try:
        import psutil
        pids = set()
        for c in psutil.net_connections(kind="tcp"):
            if c.laddr and c.laddr.port == port and c.status == "LISTEN" and c.pid:
                pids.add(c.pid)
        return sorted(pids)
    except Exception:
        pass
    try:                                     # netstat fallback
        out = subprocess.run(["netstat", "-ano"], capture_output=True,
                             text=True, timeout=30).stdout
        pids = set()
        for line in out.splitlines():
            if f":{port} " in line and "LISTEN" in line.upper():
                parts = line.split()
                if parts and parts[-1].isdigit():
                    pids.add(int(parts[-1]))
        return sorted(pids)
    except Exception:
        return []


# --------------------------------------------------------------- the watch ---

def run(cmd: list[str], *, timeout: float, idle: float,
        detach_on: str | None, pidfile: Path | None,
        log: Path | None, quiet: bool) -> int:
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"            # or the child looks idle while working
    if cmd and Path(cmd[0]).name.lower().startswith("python") and "-u" not in cmd:
        cmd = [cmd[0], "-u"] + cmd[1:]

    kw: dict = {}
    if IS_WIN:
        # NO_WINDOW as well as the new group: this runs under a windowless
        # album, where a child with no console gets a brand new one -- a
        # terminal that pops up over the app and, worse, can be closed,
        # which kills the deposit mid-copy.
        kw["creationflags"] = (subprocess.CREATE_NEW_PROCESS_GROUP
                               | getattr(subprocess, "CREATE_NO_WINDOW",
                                         0x08000000))
    else:
        kw["start_new_session"] = True

    started = time.monotonic()

    # A DETACHED child must not be left writing into a pipe we are about to
    # stop reading. On --detach-on we return, this process exits, the read
    # end closes, and the child dies on its very next write to stdout —
    # which for a preview server is the first request it logs. The browser
    # that --open launches is therefore what kills it: the port comes up,
    # the watchdog reports success, and the server is dead seconds later
    # with nothing in any log to say so.
    #
    # So when the child is going to outlive us, spool it to a FILE and tail
    # that instead. The child holds its own handle, nothing it writes ever
    # reaches a closed pipe, and the output stays readable afterwards.
    #
    # Only when detach_on is set: every deposit stage runs through here and
    # streams live through the pipe, which is what the panel's console shows.
    spool = spool_fh = None
    if detach_on:
        spool = ((pidfile.with_suffix(".out") if pidfile
                  else Path(tempfile.gettempdir()) / "run_watched_detached.out"))
        spool.parent.mkdir(parents=True, exist_ok=True)
        spool_fh = spool.open("wb")
        proc = subprocess.Popen(cmd, stdout=spool_fh,
                                stderr=subprocess.STDOUT,
                                env=env, **kw)
        spool_fh.close()      # the child kept its own dup; we hold nothing
    else:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace",
                                bufsize=1, env=env, **kw)

    state = {"last": None, "lines": 0, "detached": False}
    pat = re.compile(detach_on) if detach_on else None
    fh = log.open("w", encoding="utf-8") if log else None

    def emit(line: str) -> None:
        state["last"] = time.monotonic()
        state["lines"] += 1
        if not quiet and not state.get("echo_dead"):
            # Our own stdout is the app's pipe. If the app dies (2026-11-26, 12:31) a
            # write raises here; that killed this pump thread, nobody read the child's
            # pipe again, and the whole run froze mid-stack with Siril holding 16 GB.
            # Stop echoing instead and keep reading and logging: the run finishes.
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except (OSError, ValueError):
                state["echo_dead"] = True
                # later prints, and Python's flush at exit, would fail too (exit 120)
                sys.stdout = open(os.devnull, "w", encoding="utf-8")
                if fh:
                    fh.write("[watchdog] console reader is gone; still running, "
                             "logging here only\n")
        if fh:
            fh.write(line)
            fh.flush()
        if pat and not state["detached"] and pat.search(line):
            state["detached"] = True

    def pump() -> None:
        if spool is None:
            assert proc.stdout is not None
            for line in proc.stdout:
                emit(line)
            return
        # Tail the spool. readline() returning "" means "nothing written
        # yet", not EOF, so keep waiting while the child lives — and read
        # once more after it exits so the last lines are not lost.
        with spool.open("r", encoding="utf-8", errors="replace") as r:
            while True:
                line = r.readline()
                if line:
                    emit(line)
                    continue
                if proc.poll() is not None or state["detached"]:
                    for line in r:
                        emit(line)
                    return
                time.sleep(0.05)

    t = threading.Thread(target=pump, daemon=True)
    t.start()

    reason, code = "", 0
    while True:
        rc = proc.poll()
        if rc is not None:
            t.join(timeout=5)
            code = rc
            break
        now = time.monotonic()
        if state["detached"]:
            if pidfile:
                pidfile.write_text(str(proc.pid), encoding="utf-8")
            print(f"\n[watchdog] ready after {now-started:.1f}s — leaving pid "
                  f"{proc.pid} running"
                  + (f", pid recorded in {pidfile}" if pidfile else ""),
                  flush=True)
            print(f"[watchdog] stop it with: python tools/run_watched.py --stop "
                  f"{pidfile or proc.pid}", flush=True)
            if fh:
                fh.close()
            return 0
        if timeout and now - started > timeout:
            reason, code = (f"wall-clock timeout after {timeout:.0f}s", EXIT_TIMEOUT)
            break
        # The idle clock only starts once the child has said something, so a
        # slow import is not mistaken for a hang.
        if idle and state["last"] and now - state["last"] > idle:
            reason, code = (f"no output for {idle:.0f}s "
                            f"({state['lines']} line(s) total) — treating it as "
                            f"hung", EXIT_IDLE)
            break
        time.sleep(0.25)                     # a real sleep. This is the point.

    if reason:
        print(f"\n[watchdog] KILLING: {reason}", file=sys.stderr, flush=True)
        killed = kill_tree(proc.pid)
        print(f"[watchdog] killed {len(killed)} process(es): "
              f"{', '.join(map(str, killed)) or 'none found'}",
              file=sys.stderr, flush=True)
    if fh:
        fh.close()
    return code


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeout", type=float, default=3600,
                    help="hard wall-clock limit in seconds (0 disables). "
                         "Default 3600")
    ap.add_argument("--idle", type=float, default=600,
                    help="kill if the child prints nothing for this many "
                         "seconds (0 disables). Default 600")
    ap.add_argument("--detach-on", default=None,
                    help="regex; when a matching line appears, stop watching "
                         "and leave the child running. For servers")
    ap.add_argument("--pidfile", type=Path, default=None,
                    help="where to record the pid when --detach-on fires")
    ap.add_argument("--log", type=Path, default=None,
                    help="also write the child's output here")
    ap.add_argument("--quiet", action="store_true",
                    help="do not echo the child's output to stdout")
    ap.add_argument("--port", type=int, default=None,
                    help="refuse to start if this TCP port is already in use")
    ap.add_argument("--kill-port", action="store_true",
                    help="with --port: kill whatever holds it first")
    ap.add_argument("--stop", metavar="PIDFILE_OR_PID", default=None,
                    help="kill a previously detached child, and its tree")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="-- followed by the command to run")
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    if a.stop:
        target = Path(a.stop)
        pid = int(target.read_text(encoding="utf-8").strip()) if target.exists() else int(a.stop)
        killed = kill_tree(pid)
        print(f"killed {len(killed)} process(es): "
              f"{', '.join(map(str, killed)) or 'none found (already gone?)'}")
        if target.exists():
            target.unlink()
        return 0

    cmd = [c for c in a.cmd if c != "--"]
    if not cmd:
        ap.error("give a command after --")

    if a.port is not None:
        holders = port_listeners(a.port)
        if holders and not a.kill_port:
            print(f"port {a.port} is already held by pid(s) "
                  f"{', '.join(map(str, holders))}. Pass --kill-port to take "
                  f"it, or stop them first.", file=sys.stderr)
            return EXIT_PORT_BUSY
        for pid in holders:
            print(f"[watchdog] freeing port {a.port}: killing pid {pid}")
            kill_tree(pid)
        if holders:
            time.sleep(0.5)

    return run(cmd, timeout=a.timeout, idle=a.idle, detach_on=a.detach_on,
               pidfile=a.pidfile, log=a.log, quiet=a.quiet)


# ---------------------------------------------------------------- selftest ---

def selftest() -> int:
    """Each guard must actually fire. A watchdog that cannot bite is decoration."""
    fails: list[str] = []

    def expect(label: str, got, want) -> None:
        ok = got == want
        print(f"  [{'ok' if ok else 'FAIL'}] {label}"
              + ("" if ok else f"  (got {got!r}, want {want!r})"))
        if not ok:
            fails.append(label)

    py = sys.executable
    print("selftest — every guard must fire\n")

    t0 = time.monotonic()
    rc = run([py, "-c", "import time\nwhile True: time.sleep(0.05)"],
             timeout=3, idle=0, detach_on=None, pidfile=None, log=None,
             quiet=True)
    expect("a silent infinite loop is killed by the wall timeout", rc, EXIT_TIMEOUT)
    expect("...and it took about 3s, not longer",
           1.5 < time.monotonic() - t0 < 12, True)

    # The exact fault: a busy spin with no sleep and no output.
    t0 = time.monotonic()
    rc = run([py, "-c", "print('starting', flush=True)\nwhile True: pass"],
             timeout=0, idle=3, detach_on=None, pidfile=None, log=None,
             quiet=True)
    expect("a CPU spin loop that prints nothing is killed by the idle timeout",
           rc, EXIT_IDLE)
    expect("...within a few seconds of the idle limit",
           2.0 < time.monotonic() - t0 < 14, True)

    rc = run([py, "-c", "print('done')"], timeout=30, idle=10,
             detach_on=None, pidfile=None, log=None, quiet=True)
    expect("a normal quick command exits 0 and is not touched", rc, 0)

    rc = run([py, "-c", "import sys; print('nope'); sys.exit(7)"],
             timeout=30, idle=10, detach_on=None, pidfile=None, log=None,
             quiet=True)
    expect("the child's own exit code is passed through", rc, 7)

    # A long job that keeps printing must NOT be killed by the idle guard.
    rc = run([py, "-c",
              "import time\n"
              "for i in range(8):\n"
              "    print('working', i, flush=True); time.sleep(0.5)"],
             timeout=30, idle=3, detach_on=None, pidfile=None, log=None,
             quiet=True)
    expect("a slow job that keeps printing survives the idle guard", rc, 0)

    # Orphan prevention: the child spawns a grandchild; both must die.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        marker = Path(td) / "grandchild.pid"
        script = (
            "import subprocess, sys, time, pathlib\n"
            f"g = subprocess.Popen([sys.executable, '-c',"
            f" 'import time\\nwhile True: time.sleep(0.05)'])\n"
            f"pathlib.Path(r'{marker}').write_text(str(g.pid))\n"
            "print('spawned', flush=True)\n"
            "while True: time.sleep(0.05)\n")
        rc = run([py, "-c", script], timeout=4, idle=0, detach_on=None,
                 pidfile=None, log=None, quiet=True)
        expect("parent killed by timeout", rc, EXIT_TIMEOUT)
        time.sleep(1.0)
        gpid = int(marker.read_text(encoding="utf-8").strip())
        alive = False
        try:
            import psutil
            alive = psutil.pid_exists(gpid) and \
                psutil.Process(gpid).status() != psutil.STATUS_ZOMBIE
        except Exception:
            pass
        expect("the GRANDCHILD is killed too — no orphan left behind",
               alive, False)
        if alive:
            kill_tree(gpid)

    # A DETACHED child must still be alive AND still able to write after the
    # watchdog is gone. Every guard above watches a child we kill, so none of
    # them could see this: the preview server came up, the watchdog reported
    # success, and it died on the first request it tried to log, because our
    # exit had closed the pipe underneath it.
    #
    # This MUST run run_watched.py as a real subprocess and wait for it to
    # EXIT. Calling run() in-process does not reproduce the fault — the
    # Popen object stays alive and holds the pipe's read end open, so the
    # child writes happily and the test passes against the broken code. That
    # version was written first and proved nothing.
    with tempfile.TemporaryDirectory() as td:
        pf = Path(td) / "detached.pid"
        beat = Path(td) / "beats.txt"
        child = (
            "import time, pathlib\n"
            "print('listening on 127.0.0.1:9', flush=True)\n"
            "time.sleep(2.0)\n"           # stay quiet until the watchdog exits
            "p = pathlib.Path(r'" + str(beat) + "')\n"
            "for i in range(6):\n"
            "    print('served request', i, flush=True)\n"   # the fatal write
            "    p.write_text(str(i))\n"
            "    time.sleep(0.25)\n")
        w = subprocess.run(
            [py, str(Path(__file__).resolve()), "--detach-on", "listening on",
             "--pidfile", str(pf), "--timeout", "30", "--idle", "10",
             "--quiet", "--", py, "-c", child],
            capture_output=True, text=True, timeout=60)
        expect("the watchdog exits 0 when the detach pattern is seen",
               w.returncode, 0)
        expect("...and it recorded the detached pid", pf.exists(), True)
        time.sleep(4.5)                   # it writes with nobody reading
        got = beat.read_text(encoding="utf-8").strip() if beat.exists() else None
        expect("the detached child SURVIVES writing to stdout once the "
               "watchdog has exited", got, "5")
        try:
            kill_tree(int(pf.read_text(encoding="utf-8").strip()))
        except Exception:
            pass

    print(f"\n{len(fails)} failed" if fails else "\nevery guard fired")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
