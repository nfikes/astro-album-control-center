"""The deposit's Sky dome step (owner 2026-12-14: "the APP could keep a dome for someone and compute the dome on every
deposit"): the new subs are measured, leveled against the sky as it stands and added to it; the sections they touched are
drawn again, and the planner's list of what is still missing is made new.

Without the star catalogue (tools/raw_sky_cat.py) there is nothing to measure against: the step says so and passes."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import raw_sky as R  # noqa: E402
import raw_sky_add as A  # noqa: E402
import raw_sky_cat as C  # noqa: E402


def step(what: str, *cmd: str) -> bool:
    t = time.time()
    print(f"-- {what}", flush=True)
    rc = subprocess.call([sys.executable, "-u", str(ROOT / "tools" / cmd[0]), *cmd[1:]], cwd=ROOT)
    print(f"   {what}: {'done' if rc == 0 else f'FAILED ({rc})'}, {time.time() - t:.0f} s", flush=True)
    return rc == 0


def main() -> int:
    if not C.CAT.exists():
        print("no star catalogue on this computer: the sky dome is not kept (tools/raw_sky_cat.py makes it)")
        return 0
    known = {p for p, in R.db().execute("select path from subs where code=?", (R.CODE,))}
    new = [p for p in R.subs_on_disk() if p not in known]
    print(f"{len(new)} new subs on disk")
    if new and not step("measure", "raw_sky.py", "measure"):
        return 1
    good, _ = A.usable(R.records())
    has = R.db().execute("select count(*) from sqlite_master where name='added'").fetchone()[0]
    added = {p for p, in R.db().execute("select path from added")} if has else set()
    wait = [p for p in good if p not in added]                 # an earlier night that stopped half way is caught up too
    print(f"{len(wait)} measured subs to add to the {len(added)} in the sky")
    if wait and not (step("level", "raw_sky.py", "level") and step("add", "raw_sky.py", "add")):
        return 1
    # owner 12-17 "spots that should have way more stars": the subs kept out for their sky give their stars (raw_sky_add.STARS)
    if not step("stars of the subs kept out for their sky", "raw_sky.py", "add", "--stars"):
        return 1
    ok = step("draw", "dome_tiles.py")
    return 0 if step("what is missing", "raw_sky_plan.py") and ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
