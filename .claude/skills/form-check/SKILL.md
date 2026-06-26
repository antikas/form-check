---
name: form-check
description: Analyse a lift video to check form. Side-on for squats / RDL / deadlift / OHP / bench / rows / pulldown / curls (joint angles, depth, tempo, rep count, ROM trend, bar path for presses); front-on for squats (knee tracking / valgus + left/right symmetry, via back-squat-front). Runs BlazePose pose-estimation for deterministic measurement (no model in the truth path), then gives a coached read. Use when the user shares a lifting clip and asks to check their form, or says "/form-check".
user-invocable: true
---

# form-check

Single-camera lifting form analysis. A **deterministic measurement layer** (BlazePose to joint geometry, no model in the truth path) with a **coaching layer** (rules over the measured numbers, plus your own read) on top.

This file is the instruction set for both Claude Code (as a `/form-check` skill) and a Claude coworking session (point Claude at this repo and a clip). The engine lives in `formcheck/`. Run commands from the repo root.

## What it measures (reliable) vs cannot (honest)

- **Side-on:** trunk lean, hip / knee / elbow angles, squat/hinge depth, depth consistency, rep count, tempo (eccentric/concentric), and the range-trend across the set. For hinges, the hip-vs-trunk trend is the best single-camera proxy for whether extra depth is hip-driven (good) or spine-driven (watch).
- **Presses (OHP/bench), side-on:** sagittal bar path (wrist as the bar proxy): vertical ROM, horizontal drift off vertical, per-rep consistency, plus lockout (elbow at the top) and layback at lockout (trunk at the top).
- **Front-on squat (`back-squat-front`):** knee tracking / valgus (knee-separation vs foot-separation, per-side knee-over-foot), left/right symmetry (shoulder + pelvis tilt, lateral weight shift). Re-rack / non-squat frames are auto-rejected. Depth from the front is foreshortened, so depth defers to the side clip.
- **NOT certifiable from one 2D view** (always say so): thoracic/lumbar spine curvature (no mid-spine landmark). Knee valgus and symmetry need the front-on clip; from a side view alone they are out of plane.

## How to run it

1. **Find the clip.** The user pastes a path or drops a file. Confirm it with `ffprobe` if unsure (resolution, fps, orientation).
2. **Identify the lift AND the camera view.** Ask if not stated. Map it to a key in `formcheck/lifts.json` (back-squat, back-squat-front, rdl, deadlift, goblet-squat, single-leg-deadlift, ohp, bench-press, bent-over-row, lat-pulldown, dumbbell-curl, seated-row, or generic). For a front-on squat use `back-squat-front`. Do not guess silently: mis-IDing the lift or the view changes the metrics and the cues. Verify the view from a frame if unsure.
3. **Run the engine:**
   ```bash
   uv run formcheck/analyze_lift.py "<video>" --lift <key>
   ```
   Optional: `--history history.md` appends a one-row summary; `--archive-dir clips/` saves a compact trimmed+annotated clip plus the report. Outputs land in an `out/` folder next to the video.
4. **QC the tracking before trusting numbers.** Check the printed detect-rate. Pull one annotated frame at a rep bottom (`ffmpeg -ss <t> -i out/<name>_annotated.mp4 -frames:v 1 chk.jpg`) and confirm the skeleton sits on the actual joints. If detect-rate is under 80% or the skeleton is off, say so and treat the numbers as indicative.
5. **Read `out/<name>_report.md` and `out/<name>_results.json`.** Present the coached read: lead with the measured findings, show the annotated frame, then add your own coaching on top of the numbers.
6. **Stay off the truth path.** Never overwrite or "correct" a measured number with a guess. The geometry owns *what happened*; you own *what to do about it*. Always surface the "cannot tell from this view" limits.

## Recording protocol (tell the user for best results)

One lift per clip, filmed side-on (the plane where 2D pose is accurate), whole body in frame, phone at about hip height and steady, good light. Add a separate front-on clip when you want knee tracking or symmetry on a squat. Full guide: `docs/recording-guide.md`.

## Adding a lift

Edit `formcheck/lifts.json`: give it aliases, view, rep_signal + rep_bottom, reliable / not_from_view lists, expect ranges, and cues. No code change for a normal side-on lift. See `docs/adding-a-lift.md`.

## How it's built

Measurement is deterministic geometry over detected joints; the model only locates joints. The report is a pure function of the measured record. See `docs/how-it-works.md`.
