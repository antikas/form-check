# form-check

Check your lifting form from an ordinary phone video. No wearables, no markers, no subscription, no cloud. Point a side-on clip at it and it tells you what actually happened in the set: depth, joint angles, tempo, rep count, bar path, and (filmed front-on) knee tracking and left/right symmetry. You get an annotated video and a plain-English coached read.

It runs locally, it is free, and the measurement is honest. Pose estimation finds your joints; everything after that is plain geometry. No model invents a number.

## What it measures

**Side-on** (squat, RDL, deadlift, OHP, bench, rows, pulldown, curls):

- Depth and joint angles (trunk, hip, knee, elbow) at the bottom of each rep
- Rep count and tempo (eccentric and concentric seconds)
- Range-of-motion trend across the set: is depth holding, or fading as you tire
- Bar path for presses: vertical travel, horizontal drift off vertical, lockout

**Front-on** (back squat, using the `back-squat-front` lift):

- Knee tracking / valgus: do the knees track out over the feet, or cave in
- Left/right symmetry: shoulder and pelvis tilt, lateral weight shift

It also tells you plainly what a single 2D camera *cannot* certify (for example spine curvature, or depth from the front). The report never claims more than the geometry supports.

## How to use it

Three ways, pick whichever fits how you work.

### 1. Command line

```bash
uv run formcheck/analyze_lift.py my-squat.mp4 --lift back-squat
```

That writes an annotated video (skeleton plus live angles), a `report.md`, and a metrics file into an `out/` folder next to your clip. The first run downloads the pose model (~30 MB) once.

Lift keys: `back-squat`, `back-squat-front`, `rdl`, `deadlift`, `goblet-squat`, `single-leg-deadlift`, `ohp`, `bench-press`, `bent-over-row`, `lat-pulldown`, `dumbbell-curl`, `seated-row`.

### 2. With Claude Code

This repo ships as a Claude Code skill. Clone the repo, open it in Claude Code (the skill in `.claude/skills/form-check` is picked up automatically), drop your clip in, and say:

```
/form-check
```

Claude finds your clip, runs the analyzer, checks the tracking quality, and gives you the coached read in plain language. You never touch the command line. (To use it from outside the repo, copy `.claude/skills/form-check` into `~/.claude/skills` and point the run command at your clone's `formcheck/analyze_lift.py`.)

### 3. With Claude (cowork)

In a Claude coworking session (claude.ai with access to your files), point Claude at this repo and your video and ask it to check your form. The same `SKILL.md` that drives Claude Code is the instruction set, so Claude runs the analyzer and reads the result the same way. This is the zero-setup path: you bring a clip, Claude does the rest.

## Recording your clip

A 20-second side-on clip of one set is plenty. Film side-on, whole body in frame, phone at about hip height, steady (lean it on something). For knee tracking and symmetry, add a separate front-on clip. Full guide: [docs/recording-guide.md](docs/recording-guide.md).

## How it works

The squat check is the hook, but the architecture is the point. Measurement is deterministic geometry over detected joints, the model stays out of the truth path, and the coaching rules sit on top of the numbers, never inside them. That is what makes the output auditable instead of a vibe. [docs/how-it-works.md](docs/how-it-works.md).

## Adding a lift

Most new lifts need no code at all, just a new entry in [`formcheck/lifts.json`](formcheck/lifts.json). [docs/adding-a-lift.md](docs/adding-a-lift.md).

## Requirements

- Python 3.12
- [`ffmpeg`](https://ffmpeg.org/) on your PATH (used for trimming and frame extraction)
- [`uv`](https://docs.astral.sh/uv/) recommended (it resolves the Python dependencies for you; `analyze_lift.py` carries inline dependency metadata so `uv run` needs no separate install step)
- On Linux, MediaPipe also needs the system GLES library. On Ubuntu/Debian, install `libgles2` with your system package manager; it is not a Python dependency managed by `uv`.

The first run downloads the pinned BlazePose pose model (~30 MB, Apache-2.0) from Google's MediaPipe storage into `formcheck/models/` (gitignored). The download requires normal HTTPS certificate verification and verifies the model bytes before loading them. If a corporate proxy causes a certificate error, install its trusted CA in the operating system trust store; do not disable certificate checks.

## Example

[`examples/`](examples/) has an anonymised side-on squat clip ([`squat-side.mp4`](examples/squat-side.mp4), the lifter kept sharp with the skeleton and live angles, everything else pixelated) and the exact text report the tool produces ([`expected-output/report.md`](examples/expected-output/report.md)).

## What it is not

A measurement and coaching aid, not a medical or diagnostic device. It reads what the camera can see, from one 2D view. Use it to inform your training. It does not replace a coach or a clinician.

## Licence

MIT. Built by Georgios Antikatzidis. Pose estimation by [MediaPipe BlazePose](https://ai.google.dev/edge/mediapipe) (Apache-2.0).
