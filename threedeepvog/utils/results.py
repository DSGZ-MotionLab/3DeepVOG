"""
Readable outputs of a predict run, written once at the end from the merged pickles (log/predict/):

  results.csv    one row per frame (columns below)
  blinks.csv     one row per blink: start_frame, end_frame, start_s, end_s, duration_ms, depth (peak blink_score),
                 complete (1 = depth >= blink_complete: the lid hid at least that fraction of the iris)
  summary.json   frames, fps, duration, valid fraction, blinks and complete blinks (count, rate per minute), parameters

results.csv
  frame, time_s
  valid              1 = gaze and pupil usable: exposure ok, ellipses fitted, no lid over the pupil,
                     pupil confidence > 0.7, not in a blink
  blink              1 = inside a blink (utils/blink.py)
  blink_score        0 = eye open ... 1 = iris fully covered (1 - visible iris area / open-eye iris area)
  tracking_lost      1 = closed / iris lost for longer than blink_max_ms (not a blink)
  hor_deg, ver_deg   gaze angles in the camera frame; empty where valid = 0                       (gaze tracking)
  pupil_diameter_mm  3-D pupil diameter; empty where valid = 0                                    (gaze tracking)
  torsion_deg        torsion; empty where not estimated                                           (torsion tracking)

ellipses.pkl keeps every per-frame value; this step adds/overwrites its `blink`, `blink_score`, `tracking_lost`
and keeps the per-frame lid-overlap flag the gaze / torsion masking used as `blink_raw`.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .blink import blink_track, runs

PUPIL_CONF_MIN = 0.7   # pye3d treats ellipses at or below this as unreliable (3-D search instead of the fit)


def write_results(save_folder, fps, args, verbose=True):
    folder = Path(save_folder)
    el_path = folder / "ellipses.pkl"
    if not el_path.exists():
        return None
    e = pd.read_pickle(el_path)
    n, fps = len(e), float(fps)

    # ---- blinks (re-runnable: the raw flag is read back from blink_raw once it exists) ----
    raw = e["blink_raw" if "blink_raw" in e.columns else "blink"].to_numpy(dtype=float) > 0.5
    ok = e["is_valid"].to_numpy(dtype=float) > 0.5
    closed = e["eye_closed"].to_numpy(dtype=float) > 0.5 if "eye_closed" in e.columns else ~ok
    iris_area = e["iris_area"].to_numpy(dtype=float) if "iris_area" in e.columns else None
    params = {"baseline_s": float(args.get("blink_baseline_s", 3.0)), "min_depth": float(args.get("blink_min_depth", 0.08)),
              "depth_sigma": float(args.get("blink_depth_sigma", 6.0)), "gap_ms": float(args.get("blink_gap_ms", 60.0)),
              "min_blink_ms": float(args.get("blink_min_ms", 80.0)), "max_blink_ms": float(args.get("blink_max_ms", 1000.0)),
              "lid_max": float(args.get("blink_lid_max", 0.97))}
    complete_min = float(args.get("blink_complete", 0.5))
    lid = e["lid_overlap"].to_numpy(dtype=float) if "lid_overlap" in e.columns else None
    blink, lost, openness = blink_track(iris_area, closed, fps, ignore=~ok & ~closed, lid_overlap=lid, **params)
    score = np.clip(1.0 - openness, 0.0, 1.0)

    e["blink_raw"] = raw.astype(np.float64)
    e["blink"] = blink.astype(np.float64)
    e["blink_score"] = score
    e["tracking_lost"] = lost.astype(np.float64)
    e.to_pickle(el_path)

    # ---- per-frame table ----
    conf = e["pupil_confidence" if "pupil_confidence" in e.columns else "entpup_conf"].to_numpy(dtype=float)
    valid = ok & ~raw & (conf > PUPIL_CONF_MIN) & ~blink & ~lost
    cols = {"frame": np.arange(n), "time_s": np.arange(n) / fps}
    gaze_path = folder / "gaze.pkl"
    g = pd.read_pickle(gaze_path) if gaze_path.exists() else None
    if g is not None and len(g) == n:
        gaze_vec = g[["gaze_x", "gaze_y", "gaze_z"]].to_numpy(dtype=float)
        valid &= np.isfinite(gaze_vec).all(axis=1) & (np.nan_to_num(np.linalg.norm(gaze_vec, axis=1)) > 0)  # skipped: zeros/NaN
    cols.update({"valid": valid.astype(int), "blink": blink.astype(int), "blink_score": score,
                 "tracking_lost": lost.astype(int)})
    if g is not None and len(g) == n:
        cols["hor_deg"] = np.where(valid, g["hor"].to_numpy(dtype=float), np.nan)
        cols["ver_deg"] = np.where(valid, g["ver"].to_numpy(dtype=float), np.nan)
        if "diameter_3d" in g.columns:                         # pye3d (PL)
            diam = g["diameter_3d"].to_numpy(dtype=float)
        else:                                                   # LeGrand: radius column r_pupil / r_pupil_0
            diam = 2.0 * g["r_pupil" if "r_pupil" in g.columns else "r_pupil_0"].to_numpy(dtype=float)
        cols["pupil_diameter_mm"] = np.where(valid, diam, np.nan)
    tor_path = folder / "torsion.pkl"
    if tor_path.exists():
        t = np.asarray(pd.read_pickle(tor_path), dtype=float)
        if len(t) == n:
            cols["torsion_deg"] = np.where(np.isfinite(t), t, np.nan)
    pd.DataFrame(cols).to_csv(folder / "results.csv", index=False, float_format="%.4f")

    # ---- blinks + summary ----
    starts, ends = runs(blink)
    events = pd.DataFrame({
        "start_frame": starts, "end_frame": ends - 1, "start_s": starts / fps, "end_s": ends / fps,
        "duration_ms": (ends - starts) * 1000.0 / fps,
        "depth": [float(score[a:b].max()) for a, b in zip(starts, ends)],
    })
    events["complete"] = (events["depth"] >= complete_min).astype(int)
    events.to_csv(folder / "blinks.csv", index=False, float_format="%.4f")

    minutes = n / fps / 60.0
    summary = {
        "video": str(args.get("vid_name", "")),
        "n_frames": int(n),
        "fps": fps,
        "duration_s": round(n / fps, 3),
        "valid_fraction": round(float(valid.mean()), 4) if n else float("nan"),
        "n_blinks": int(len(starts)),
        "blink_rate_per_min": round(len(starts) / minutes, 2) if minutes > 0 else float("nan"),
        "n_complete_blinks": int(events["complete"].sum()),
        "complete_blink_rate_per_min": round(int(events["complete"].sum()) / minutes, 2) if minutes > 0 else float("nan"),
        "blink_duration_ms_median": round(float(events["duration_ms"].median()), 1) if len(events) else None,
        "n_tracking_lost": int(len(runs(lost)[0])),
        "blink_parameters": {**params, "complete": complete_min},
    }
    with open(folder / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"Blinks: {summary['n_blinks']} in {summary['duration_s']:.1f} s ({summary['blink_rate_per_min']}/min, "
              f"{summary['n_complete_blinks']} complete); "
              f"valid frames {100 * summary['valid_fraction']:.1f} %; results.csv written")
    return summary
