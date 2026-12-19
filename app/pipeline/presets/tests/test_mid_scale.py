#!/usr/bin/env python3
"""test_mid_scale.py — the mid-band (murk) filter's contract.

Background: experiments/MURK.md. The stage exists because both finishers
measured noise in the fine band only, so they cut the grain several-fold and
left the 4-64 px mottle standing — which is what makes a sky read as murky
rather than grainy.

The four properties below are the ones the fix would be worthless without,
and each is a failure that actually happened while building it.

Run:  pytest pipeline/presets/tests/test_mid_scale.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import cv2

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))

from mid_scale import attenuate_mid          # noqa: E402


def _frame(seed: int = 7):
    """Dark sky + a bright round subject, each carrying fine AND mid texture.

    Two details matter or the test measures its own geometry instead of the
    code. The subject is a soft DISC, not a half-frame step: the protection
    term is built from a sigma-40 blur, so a hard edge puts a ~120 px ramp
    through whatever region you then measure. And the noise is small next to
    the sky level, so nothing clips — `out` is reassembled by summing the
    bands, and clipping a negative excursion silently alters the fine band
    the stage promises not to touch.
    """
    rng = np.random.default_rng(seed)
    h = w = 384
    fine = rng.normal(0, 1, (h, w)).astype(np.float32)
    fine -= cv2.GaussianBlur(fine, (0, 0), 2.0)
    mid = rng.normal(0, 1, (h, w)).astype(np.float32)
    mid = cv2.GaussianBlur(mid, (0, 0), 6.0) - cv2.GaussianBlur(mid, (0, 0), 40.0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(yy - h * 0.5, xx - w * 0.5)
    disc = cv2.GaussianBlur((r < h * 0.22).astype(np.float32), (0, 0), 8.0)

    g = 0.20 + 0.45 * disc + 0.015 * fine / fine.std() + 0.015 * mid / mid.std()
    assert g.min() > 0.02 and g.max() < 0.98, "frame must not clip"
    # measure well inside each region, clear of the mask's own transition
    sky = r > h * 0.40
    obj = r < h * 0.12
    return np.dstack([g] * 3).astype(np.float32), sky, obj


def _band(img, m, lo=4.0, hi=60.0):
    g = img.mean(axis=2)
    return float((cv2.GaussianBlur(g, (0, 0), lo)
                  - cv2.GaussianBlur(g, (0, 0), hi))[m].std())


def _fine(img, m, lo=4.0):
    g = img.mean(axis=2)
    return float((g - cv2.GaussianBlur(g, (0, 0), lo))[m].std())


def test_mid_band_falls_in_the_sky():
    """The point of the stage.

    Measured over 4-30 px, which is the range `--mid-band-smooth 30` actually
    removes: the blend keeps whatever survives a sigma-30 blur, so the 30-60
    px remainder of the nominal band is deliberately left alone. Asserting
    over the whole 4-60 px band would be asserting something the design does
    not claim (it lands at 0.82 there, and that is correct, not a shortfall).
    """
    f, sky, _ = _frame()
    out, st = attenuate_mid(f, 0.2)
    before, after = _band(f, sky, 4.0, 30.0), _band(out, sky, 4.0, 30.0)
    assert after < 0.70 * before, f"sky 4-30 px {before:.5f} -> {after:.5f}"
    assert st["w_sky"] > st["w_obj"], "the mask must favour the sky"


def test_fine_band_is_untouched():
    """A mid-band filter that eats grain is a blur, not a mid-band filter —
    and the grain is the texture the image is supposed to keep (C1).
    Not exactly zero, and it cannot be: the correction `w * (mid_s - mid)`
    is band-limited but `w` is not constant, and multiplying by a varying
    mask spreads a little energy across every band edge. Measured leak into
    the sky's fine band is ~2%, which is why the bar is 5% and not 0.
    """
    f, sky, obj = _frame()
    out, _ = attenuate_mid(f, 0.2)
    for name, m in (("sky", sky), ("object", obj)):
        before, after = _fine(f, m), _fine(out, m)
        assert abs(after / before - 1.0) < 0.05, (
            f"{name} fine band moved {before:.5f} -> {after:.5f}")


def test_the_subject_is_protected():
    """Dust lanes, star clouds and HII filaments live at 4-64 px too. The
    whole safety argument is that mottle is separated from structure by
    LOCATION, so the subject must come through essentially unchanged."""
    f, _, obj = _frame()
    out, _ = attenuate_mid(f, 0.2)
    for lo, hi in ((4.0, 30.0), (4.0, 60.0)):
        before, after = _band(f, obj, lo, hi), _band(out, obj, lo, hi)
        assert abs(after / before - 1.0) < 0.05, (
            f"object {lo:g}-{hi:g} px moved {before:.5f} -> {after:.5f}")


def test_strength_is_coupled_to_the_fine_band():
    """The stage has no strength of its own: it asks the mid band for the
    same ratio the fine band was asked for. So a finisher that smoothed
    nothing (fine_ratio = 1) must filter nothing here either — otherwise the
    knob is a free parameter and every render needs it re-tuned."""
    f, sky, _ = _frame()
    out, st = attenuate_mid(f, 1.0)
    assert st["w_mean"] == 0.0
    assert np.allclose(out, f, atol=1e-6)
    # ...and asking for more attenuation must deliver more of it.
    gentle, _ = attenuate_mid(f, 0.6)
    hard, _ = attenuate_mid(f, 0.1)
    assert _band(hard, sky) < _band(gentle, sky) < _band(f, sky)


def test_explicit_protect_mask_overrides_brightness():
    """The STAR layer needs this: there, brightness is the thing to KEEP,
    so the brightness term is replaced by an explicit mask."""
    f, sky, obj = _frame()
    keep_nothing = np.zeros(f.shape[:2], np.float32)
    out, st = attenuate_mid(f, 0.2, protect=keep_nothing)
    assert st["w_mean"] == 0.0 and np.allclose(out, f, atol=1e-6)
    filter_all = np.ones(f.shape[:2], np.float32)
    out2, st2 = attenuate_mid(f, 0.2, protect=filter_all)
    assert st2["w_obj"] > 0.5, "an explicit mask must reach the bright half"
    assert _band(out2, obj) < _band(f, obj)


if __name__ == "__main__":
    import traceback
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                fails += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    raise SystemExit(1 if fails else 0)
