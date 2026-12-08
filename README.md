# 3DeepVOG (v2.1.0)

**3DeepVOG** is an open-source deep learning framework for real-time 3D monocular eye tracking, estimating horizontal, vertical, and torsional eye movements from standard video-oculography (VOG) recordings. The system is designed for clinical and research applications, providing accurate and robust eye-movement quantification under diverse imaging conditions.

![Gaze demo](gaze_combined_with_3Deye.gif)
---

## Paper

**3DeepVOG: An Open-Source Framework for Real-Time, Accurate 3D Gaze Tracking with Deep Learning**  
*Digital Biomarkers*, 2026  (https://doi.org/10.1159/000549948)

### Citation
Zhao J, Ahmadi S-A, Decker J, Möhwald K, zu Eulenburg P, Zwergal A,
Flanagin VL, Wuehr M.
3DeepVOG: An Open-Source Framework for Real-Time, Accurate 3D Gaze
Tracking with Deep Learning.
Digital Biomarkers. 2026.
https://doi.org/10.1159/000549948


## Paper Abstract

**Objective**: Eye movements are key biomarkers for diagnosing and monitoring neuro-otological, neuro-ophthalmological and neurodegenerative disorders. Apparative video-oculography (VOG) systems afford the detection and quantification of small-amplitude and rapid eye movements, as well as subtle oculomotor pathologies that may not be evident during clinical examination. However, these systems typically require high-quality input data for accurate pupil tracking and often show limited reliability in capturing torsional movements. High system costs further constrain their use in broader clinical and research contexts.

**Methods**: To overcome these limitations, we developed **3DeepVOG**, a deep learning-based framework for **three-dimensional monocular eye tracking** (horizontal, vertical, and torsional rotation) designed to operate robustly across varied imaging conditions, including low-light and noisy environments. The method includes automated framewise segmentation of the pupil and iris from video frames, followed by geometrically interpretable gaze estimation based on a two-sphere anatomical eyeball model incorporating corneal refraction correction. Torsion is tracked in real time using a mini-iris-patch template matching approach. The system was trained on over **24,000 annotated samples** obtained across multiple devices and clinical scenarios. Application was tested against a gold-standard VOG system in healthy controls.

**Results**: 3DeepVOG operates in real time (>300 fps) and achieves mean gaze errors of approximately **0.1°** in all three motion dimensions. Derived oculomotor metrics – such as **saccadic peak velocity**, **smooth pursuit gain**, and **optokinetic nystagmus slow-phase velocity** – show good-to-excellent agreement with results from a clinical gold-standard system.

**Conclusions**: 3DeepVOG enables accurate, quantitative eye movement tracking across three dimensions under diverse conditions. As an open-source framework, it provides an accessible and scalable tool for advancing research and clinical assessment in neurological oculomotor disorders.

---

## Features

- 3D gaze estimation: horizontal, vertical, torsional  
- Deep learning-based segmentation of pupil & iris  
- Real-time processing (>300 fps)  
- Robust to low-light & noisy video  
- Validated against the clinical gold-standard VOG system  
- Open-source & extensible  

---

## What's new in v2.1.0

The previous release, v2.0.0, stays available on the branch [`legacy-v2.0.0`](https://github.com/DSGZ-MotionLab/3DeepVOG/tree/legacy-v2.0.0).

Same inputs, same options, same models and the same gaze / torsion results as v2.0.0; it is faster, writes readable
result tables, and detects blinks correctly.

**About 2x faster.** Predict mode on the patient sample video (11,054 frames, 188x120, RTX 4090, default settings):

| Analysis | v2.0.0 | v2.1.0 |
|---|---|---|
| gaze | 352 fps | ~680 fps |
| gaze + torsion | 220 fps | ~495 fps |
| gaze + torsion + segmentation and fitting videos | 82 fps | ~290 fps |

Ellipses and gaze are identical to v2.0.0 (confidences within 2e-7) and both videos are pixel-identical. Optional
`inference_precision="fp16"` runs the network about 2x faster (~15 % end to end), but moves the iris ellipses by up
to ~1 px.

**Readable results.** Every predict run now also writes `results.csv` (one row per frame: valid, blink, gaze angles,
pupil diameter, torsion), `blinks.csv` (one row per blink) and `summary.json` (blink rate, valid fraction); see
[Output Structure](#output-structure).

**Blink detection.** The per-frame `blink` flag of v2.0.0 was not a blink detector (it fired on partial lid cover and
missed fully closed eyes). Blinks are now detected as events, see [Blinks](#blinks).

**Fixes.**
- `run_3deepvog(mode="fit")` / `mode="predict"` failed (undefined `args`).
- The fitting video lost its last frames.
- The first usable frame of every video was computed before the fitted eyeball model was loaded (one outlier frame).
- `fit` with `max_frame` shorter than the video did not save the eyeball model.

---

## Current Status

- Actively under development
- No user-friendly CLI or GUI yet (script-based usage)
- Tested on:
  - GPU (NVIDIA GeForce RTX 4090)
  - CPU (AMD Ryzen 9 7950X3D)
- Apple Silicon (MPS) not tested
- Developed and tested on Windows 11
- Python version: 3.11
- OS: Windows / Linux

## Installation
```bash
git clone https://github.com/DSGZ-MotionLab/3DeepVOG.git
cd 3DeepVOG

# (optional but recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
All dependencies are listed in requirements.txt.

## How to Run
Currently, the system is configured via script editing.
1) Open run.py
2) Modify the args dictionary:
```bash
args["pred_vid"] = "path/to/your/video.mp4"  # monocular VOG video
args["device"] = "cuda"  # or "cpu" if GPU is not available
```
Optional Calibration: If you have a separate calibration video recorded from the same subject and session (with large eye movements), specify:
```bash
args["fit_vid"] = "path/to/calibration_video.mp4"
```
This typically improves eyeball fitting and gaze estimation accuracy.

## Camera Parameters
- Using known camera intrinsics (focal length, sensor size) is strongly recommended
- Incorrect camera parameters may lead to:
- Wrong eyeball center estimation
- Failure of corneal refraction correction in pye3d
- Manual tuning of focal length may be required if intrinsics are unknown

## Analysis Options
- gaze_tracking_flag     # estimate horizontal & vertical gaze
- torsion_tracking_flag  # estimate torsional eye movements
- seg_video_flag         # visualize segmentation video
- fit_video_flag         # visualize eyeball fitting (slower)
- inference_precision    # "fp32" (default, same arithmetic as before) or "fp16" (network ~2x faster, but the iris
                         # ellipses move by up to ~1 px, which the torsion follows; ~15 % faster end to end)

## Output Structure
```bash
log/                          # next to the video, or args['log_dir']
├── fit/
│   ├── ellipses.pkl          # per-frame ellipses of the calibration pass
│   └── model_params.json     # fitted eyeball model
└── predict/
    ├── results.csv           # one row per frame: valid, blink, blink_score, gaze, pupil, torsion  <- start here
    ├── blinks.csv            # one row per blink: start/end frame and time, duration, depth, complete
    ├── summary.json          # frames, valid fraction, blinks and complete blinks per minute
    ├── ellipses.pkl          # every per-frame ellipse value (raw)
    ├── gaze.pkl              # every per-frame gaze value (raw)
    ├── torsion.pkl           # per-frame torsion (raw)                (torsion_tracking_flag)
    ├── seg_overlay.mp4       # segmentation video                     (seg_video_flag)
    └── fitted_overlay.mp4    # eyeball-model video                    (fit_video_flag)
```
`results.csv` columns: `frame`, `time_s`, `valid` (1 = gaze and pupil usable), `blink` (1 = inside a blink),
`blink_score` (0 = eye open ... 1 = iris fully covered by the lid), `tracking_lost` (1 = closed / lost for > 1 s),
`hor_deg`, `ver_deg`, `pupil_diameter_mm` (empty where `valid` = 0), `torsion_deg`.
You can see how to analyze the raw data (extract gaze information and visualization) under: data_analysis_test.ipynb

## Blinks
A blink is a short dip of the visible iris during which the lid covers the pupil (`threedeepvog/utils/blink.py`):
- `blink_score` = 1 - visible iris area / open-eye iris area (running median of the open-eye frames over 3 s):
  0 = eye open, 1 = iris fully covered.
- An event starts when `blink_score` exceeds 0.08 and ends when it falls back; gaps up to 60 ms are merged.
- It counts as a blink when it is deeper than the signal's own noise, the lid reaches the pupil at some point
  (`lid_overlap` in `ellipses.pkl` < 0.97, or no pupil found), and it lasts 80 ms to 1 s. Longer closures are
  `tracking_lost`. A dip with the pupil fully visible is a gaze shift (iris partly behind the lids), not a blink.
- `complete` in `blinks.csv`: the lid hid at least half of the iris (`blink_complete`, 0.5); the others are partial
  blinks. `summary.json` reports both rates.

The per-frame lid-overlap flag that v2.0.0 wrote as `blink` (it masks gaze and torsion; it is not a blink detector) is
kept in `ellipses.pkl` as `blink_raw`.
Options: `blink_min_depth`, `blink_depth_sigma`, `blink_lid_max`, `blink_complete`, `blink_gap_ms`, `blink_min_ms`,
`blink_max_ms`, `blink_baseline_s`.

## Speed
What makes v2.1.0 faster (no change to the method): a video-reader thread decodes ahead, the MONAI transform chain
around the network is plain tensor code, one GPU transfer per batch replaces a GPU sync per frame, pye3d skips its
model-estimation bookkeeping while the eyeball model is frozen, CLAHE of the torsion polar maps is one histogram per
batch instead of one per tile, and the overlays are drawn and written per batch.

## License
This project is licensed under the Apache License Version 2.0.

## Acknowledgements
Developed at LMU Klinikum
Clinical Open Research Engine (CORE)
Supported by the German Space Agency (DLR) on behalf of the Federal Ministry of Economics and Technology/Energy (50WB2236) and by the German Federal Ministry of Education and Research (13GW0490B).

## Contact
For questions or collaborations:
E-mail: Jingkang.Zhao@med.uni-muenchen.de
