"""
Blink detection from the per-frame iris area of a finished run (called by utils/results.py).

Why: the per-frame flag EllipseFitting writes (`blink_raw`: pupil mask inside the sclera mask) only masks gaze /
torsion. As a blink detector it fails both ways: with the eye closed no pupil is fitted, so the flag is False, and it
fires on partial lid cover and segmentation noise (87 "blinks"/min, 61 % false, on a recording with ~34/min).

Method: a blink is a short, deep dip of the visible iris. `iris_area` (pixels of the thresholded iris mask) divided by
its running median over `baseline_s` gives the openness (1 = open, 0 = no iris visible); blink_score = 1 - openness.
  1. candidate frames: openness < 1 - min_depth; gaps <= gap_ms merged (the mask flickers while the lid moves);
  2. kept when the deepest point is below 1 - max(min_depth, depth_sigma * sigma), sigma = robust frame-to-frame noise
     of the openness (a jittery segmentation needs a deeper dip), AND the lid reaches the pupil somewhere in the dip:
     `lid_overlap` (fraction of the pupil inside the open-eye region) < lid_max, or no pupil at all (`eye_closed`).
     Without that test, looking far to a side or up (iris partly behind the lids, pupil fully visible) counted as a
     blink: on an IR close-up camera 16 of 37 checked dips were such gaze shifts, all with lid_overlap = 1;
  3. shorter than min_blink_ms: segmentation flicker, dropped; longer than max_blink_ms: `tracking_lost`, not a blink.
     A closure longer than about baseline_s / 2 outweighs the running median and is not reported at all.
Frames rejected for exposure (too dark / bright, e.g. the black frames at the start of a recording) are ignored.
Without a usable iris area the frames without a fitted ellipse (`eye_closed`) are used instead.
"""
import numpy as np
import pandas as pd

MIN_BASELINE_AREA_PX = 20.0   # iris smaller than this (median) cannot show a dip


def runs(x):
    """start (inclusive) and end (exclusive) index of every run of True in a boolean vector."""
    d = np.diff(np.r_[0, np.asarray(x, dtype=np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _merge_gaps(x, gap):
    """Fill the False gaps of at most `gap` frames that sit between two True runs."""
    x = x.copy()
    starts, ends = runs(x)
    for e, s in zip(ends[:-1], starts[1:]):
        if s - e <= gap:
            x[e:s] = True
    return x


def iris_openness(iris_area, fps, baseline_s=3.0, ignore=None):
    """iris_area / running median(iris_area, baseline_s): 1 = open, 0 = no iris visible. Frames in `ignore`
    neither enter the median nor count as dips. Within baseline_s / 2 of the start and end of the recording the
    median of the first / last full window is used (a truncated window there would follow a closure that runs into
    the end of the recording). Returns (openness, baseline)."""
    area = np.asarray(iris_area, dtype=np.float64)
    if ignore is not None:
        area = np.where(ignore, np.nan, area)
    win = max(3, int(round(baseline_s * fps)) | 1)
    base = pd.Series(area).rolling(win, center=True, min_periods=1).median().to_numpy()
    h, n = win // 2, len(area)
    if n > 2 * h:
        base[:h], base[n - h:] = base[h], base[n - 1 - h]
    elif np.isfinite(area).any():
        base[:] = np.nanmedian(area)
    with np.errstate(invalid="ignore", divide="ignore"):
        openness = np.where(base >= MIN_BASELINE_AREA_PX, area / np.maximum(base, 1e-9), 1.0)
    return np.nan_to_num(openness, nan=1.0), base


def blink_track(iris_area, eye_closed, fps, baseline_s=3.0, min_depth=0.08, depth_sigma=6.0,
                gap_ms=60.0, min_blink_ms=80.0, max_blink_ms=1000.0, ignore=None, lid_overlap=None, lid_max=0.97):
    """
    Returns (blink, tracking_lost, openness): per-frame boolean vectors and the openness signal.

    iris_area  : (N,) pixels of the thresholded iris mask, or None
    eye_closed : (N,) bool, no pupil/iris ellipse although the exposure is fine (fallback without iris_area)
    ignore     : (N,) bool, frames rejected for exposure; never part of a blink
    lid_overlap: (N,) fraction of the pupil inside the open-eye region (NaN: no pupil), or None (test skipped)
    """
    eye_closed = np.asarray(eye_closed, dtype=bool)
    n = len(eye_closed)
    gap = max(1, int(round(gap_ms * fps / 1000.0)))

    base = None
    if iris_area is not None:
        openness, base = iris_openness(iris_area, fps, baseline_s, ignore)
    if base is None or not (np.isfinite(base).any() and np.nanmedian(base) >= MIN_BASELINE_AREA_PX):   # no usable iris signal
        openness = np.where(eye_closed, 0.0, 1.0)
        need = 1.0
        cand = eye_closed
    else:
        d = np.diff(openness)
        sigma = float(np.median(np.abs(d - np.median(d))) * 1.4826 / np.sqrt(2.0)) if n > 1 else 0.0
        need = max(min_depth, depth_sigma * sigma)
        cand = openness < (1.0 - min_depth)
        if ignore is not None:
            cand &= ~ignore

    cand = _merge_gaps(cand, gap)
    blink = np.zeros(n, dtype=bool)
    lost = np.zeros(n, dtype=bool)
    lid = None if lid_overlap is None else np.asarray(lid_overlap, dtype=np.float64)
    if lid is not None and not np.isfinite(lid).any():
        lid = None
    for a, b in zip(*runs(cand)):
        if openness[a:b].min() > 1.0 - need:          # too shallow for this signal's noise level
            continue
        if lid is not None and not (eye_closed[a:b].any() or np.nanmin(np.r_[lid[a:b], np.inf]) < lid_max):
            continue                                  # the lid never reached the pupil: gaze shift, not a blink
        dur_ms = (b - a) * 1000.0 / fps
        if dur_ms < min_blink_ms:                      # segmentation flicker
            continue
        if dur_ms > max_blink_ms:
            lost[a:b] = True
        else:
            blink[a:b] = True
    return blink, lost, openness
