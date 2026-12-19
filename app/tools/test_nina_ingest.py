#!/usr/bin/env python3
"""Self-test for the NINA importer.  Exits 0 only on a clean pass.

    python tools/test_nina_ingest.py

It builds fresh fixtures in a temp folder, runs the importer as a user would,
and checks every promise in the brief:

  * every fixture is classified right (the header wins, the path is fallback);
  * calibration lands in the exact g/o/t/b/exp folder;
  * a second run copies nothing and changes no byte;
  * a corrupted destination copy is caught, not silently accepted;
  * the source tree is untouched;
  * no fake site value appears in any printout or non-FITS output;
  * dry-run writes nothing.

All work is in tempfile.TemporaryDirectory().  Nothing under the repo, the
stash or D:/ is read or written.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import make_nina_fixtures as F                              # noqa: E402
import nina_ingest as N                                     # noqa: E402

PY = sys.executable
fails: list[str] = []
checks = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global checks
    checks += 1
    print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        fails.append(name)


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, *map(str, args)], capture_output=True, text=True,
                          cwd=ROOT, timeout=300)


def tree(root: Path) -> dict[str, str]:
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def norm(rel: str) -> str:
    return Path(rel).as_posix().casefold()


def expected_layout() -> dict[str, str]:
    """Source relative path -> expected destination relative path, hard-coded.

    This is the independent expectation.  It is deliberately not derived from
    the importer's own classify()/destination_rel().
    """
    m31 = "M 31_2026-12-05_LIGHT_M 31_"
    n7k = "NGC 7000_2026-12-05_LIGHT_NGC 7000_"
    dark = "DARK_2026-12-05_DARK_10.00s_252g_"
    flat = "FLAT_2026-12-05_FLAT_1.50s_252g_-10.0C_"
    bias = "BIAS_2026-12-05_BIAS_0.00s_252g_-10.0C_"
    return {
        fr"M 31\2026-12-05\LIGHT\{m31}10.00s_252g_-10.0C_0001.fit":
            fr"M 31_sub\{m31}10.00s_252g_-10.0C_0001.fit",
        fr"M 31\2026-12-05\LIGHT\{m31}10.00s_252g_-10.0C_0002.fit":
            fr"M 31_sub\{m31}10.00s_252g_-10.0C_0002.fit",
        fr"M 31\2026-12-05\LIGHT\{m31}15.00s_252g_-10.0C_0003.fit":
            fr"M 31_sub\{m31}15.00s_252g_-10.0C_0003.fit",
        fr"M 31\2026-12-05\DARK\{m31}15.00s_252g_-10.0C_0004.fit":
            fr"M 31_sub\{m31}15.00s_252g_-10.0C_0004.fit",
        fr"NGC 7000\2026-12-05\LIGHT\{n7k}10.00s_252g_-10.0C_0001.fit":
            fr"NGC 7000_sub\{n7k}10.00s_252g_-10.0C_0001.fit",
        fr"NGC 7000\2026-12-05\LIGHT\{n7k}20.00s_252g_-10.0C_0002.fit":
            fr"NGC 7000_sub\{n7k}20.00s_252g_-10.0C_0002.fit",
        fr"DARK\{dark}-10.0C_0001.fit":
            fr"calibration\DARK\g252_o30_t-10_b1_10s\{dark}-10.0C_0001.fit",
        fr"DARK\{dark}-10.0C_0002.fit":
            fr"calibration\DARK\g252_o30_t-10_b1_10s\{dark}-10.0C_0002.fit",
        fr"DARK\{dark}-5.0C_0003.fit":
            fr"calibration\DARK\g252_o30_t-5_b1_10s\{dark}-5.0C_0003.fit",
        fr"FLAT\{flat}IRCUT_0001.fit":
            fr"calibration\FLAT\g252_o30_t-10_b1_1.5s\{flat}IRCUT_0001.fit",
        fr"FLAT\{flat}_0002.fit":
            fr"calibration\FLAT\g252_o30_t-10_b1_1.5s\{flat}_0002.fit",
        fr"BIAS\{bias}0001.fit":
            fr"calibration\BIAS\g252_o30_t-10_b1_0s\{bias}0001.fit",
        fr"BIAS\{bias}0002.fit":
            fr"calibration\BIAS\g252_o30_t-10_b1_0s\{bias}0002.fit",
        fr"SNAPSHOT\SNAPSHOT_2026-12-05_SNAPSHOT_5.00s_252g_-10.0C_0001.fit":
            r"snapshots\SNAPSHOT_2026-12-05_SNAPSHOT_5.00s_252g_-10.0C_0001.fit",
    }


def main() -> int:
    # tempfile.TemporaryDirectory() creates a 0o700 directory that this
    # sandbox's child processes cannot write into.  A plain os.mkdir under the
    # platform temp area has normal permissions, so use that and clean it up.
    td = Path(tempfile.gettempdir()) / f"nina_test_{uuid.uuid4().hex}"
    os.mkdir(td)
    try:
        _run_checks(td)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print(f"\n{'PASS' if not fails else 'FAIL'}: "
          f"{checks - len(fails)}/{checks} checks, {len(fails)} failed")
    return 0 if not fails else 1


def _run_checks(td: Path) -> None:
    src, dst = td / "nina", td / "archive"

    made = run(HERE / "make_nina_fixtures.py", src)
    check("fixtures made", made.returncode == 0, (made.stderr or made.stdout).strip()[-120:])
    src_tree = tree(src)
    n_src = sum(1 for k in src_tree if Path(k).suffix.lower() in N.FITS_SUFFIXES)
    check("fourteen fixture FITS", n_src == 14, f"{n_src}")

    exp = expected_layout()
    check("fixture expectation covers every file", norm_set(exp) == norm_set(src_tree),
          f"{len(exp)} expected, {n_src} made")

    # ---- dry run must write nothing -----------------------------------
    dry = run(HERE / "nina_ingest.py", "--source", src, "--dest", dst, "--dry-run")
    out_dry = dry.stdout + dry.stderr
    check("dry-run exits 0", dry.returncode == 0)
    check("dry-run writes nothing", tree(dst) == {})
    check("dry-run would copy all 14", "would copy: 14" in out_dry, out_dry.strip().splitlines()[-1][:100])
    check("dry-run source untouched", tree(src) == src_tree)

    # ---- first real run ------------------------------------------------
    r1 = run(HERE / "nina_ingest.py", "--source", src, "--dest", dst)
    out1 = r1.stdout + r1.stderr
    check("first run exits 0", r1.returncode == 0, out1.strip().splitlines()[-1][:120] if out1.strip() else "")
    dst_tree = tree(dst)
    got = {norm(k) for k in dst_tree}
    want = {norm(v) for v in exp.values()}
    check("classification and destination for every fixture", got == want,
          f"{len(got)} archived, {len(want)} expected")
    missing = sorted(want - got)
    extra = sorted(got - want)
    if missing:
        print("  missing: " + ", ".join(missing[:4]))
    if extra:
        print("  extra:   " + ", ".join(extra[:4]))

    # Every archived file must be byte-identical to its source.
    by_src = {norm(k): v for k, v in src_tree.items()}
    exact = True
    for s_rel, d_rel in exp.items():
        if by_src.get(norm(s_rel)) != dst_tree.get(Path(d_rel).as_posix()):
            exact = False
            print(f"  byte mismatch: {s_rel} -> {d_rel}")
    check("every copy is byte-identical (SHA-256)", exact)

    # Counts in the printout, per type and target.
    check("prints light targets", "M 31 4" in out1 and "NGC 7000 2" in out1)
    check("prints calibration counts", all(f"{t}" in out1 for t in ("DARK", "FLAT", "BIAS", "SNAPSHOT")))
    check("prints both ROWORDER values", "TOP-DOWN" in out1 and "BOTTOM-UP" in out1)
    check("reports 14 copied", "copied: 14" in out1)

    # ---- second run must copy nothing and change no byte --------------
    before2 = tree(dst)
    r2 = run(HERE / "nina_ingest.py", "--source", src, "--dest", dst)
    out2 = r2.stdout + r2.stderr
    after2 = tree(dst)
    check("second run exits 0", r2.returncode == 0)
    check("second run copies nothing", "copied: 0" in out2 and "duplicates: 14" in out2)
    check("second run changes no archived byte", before2 == after2)

    # ---- a corrupted copy must be caught ------------------------------
    victim = dst / Path(next(iter(exp.values())))
    data = bytearray(victim.read_bytes())
    data[len(data) // 2] ^= 0xFF                      # same size, different bytes
    victim.write_bytes(bytes(data))
    before_bad = tree(dst)
    bad = run(HERE / "nina_ingest.py", "--source", src, "--dest", dst)
    out_bad = bad.stdout + bad.stderr
    check("corrupted copy is caught (nonzero exit)", bad.returncode != 0)
    check("corrupted copy is named", "no longer match" in out_bad and "problems: 1" in out_bad)
    check("corrupted copy is not overwritten", tree(dst) == before_bad)

    # ---- source untouched, and no fake site value in any output -------
    check("source untouched", tree(src) == src_tree)

    texts = "\n".join((out_dry, out1, out2, out_bad,
                       made.stdout, made.stderr))
    for p in dst.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".json", ".txt", ".csv", ".log", ".md"):
            texts += "\n" + p.read_text(errors="ignore")
    leaks = []
    for label, value in (("SITELAT", F.SITE_LAT), ("SITELONG", F.SITE_LON),
                         ("SITEELEV", F.SITE_ELEV), ("OBSERVER", F.OBSERVER)):
        if str(value) in texts:
            leaks.append(label)
    check("no fake site value in any printout or non-FITS output", not leaks,
          ", ".join(leaks))
    check("no site keyword named in any printout",
          not any(k in texts.upper() for k in ("SITELAT", "SITELONG", "SITEELEV", "OBSERVER")))


def norm_set(d: dict | set) -> set[str]:
    keys = d.keys() if isinstance(d, dict) else d
    return {norm(k) for k in keys}


if __name__ == "__main__":
    sys.exit(main())
