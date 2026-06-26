# Contributing

Thanks for looking. A few things worth knowing up front.

## How this repo is maintained

`form-check` is the public, externalised version of a tool that is developed and used
in the author's private setup first, then exported here as periodic clean snapshots.
The public repo is a faithful copy of the working engine, not a separate fork — so the
canonical code lives upstream and snapshots are cut from there.

Practically:
- **Issues and discussion are very welcome** — bug reports, accuracy problems on a
  particular lift or camera angle, feature ideas.
- **PRs are welcome** for clear, self-contained fixes. Larger changes are best raised as
  an issue first, so they can be folded into the upstream engine and flow back on the next
  snapshot rather than diverging.
- **Fork-and-own is encouraged.** If you want to take this in your own direction — a
  different sport, a clinical workflow, a hosted version — clone it and make it yours. The
  MIT licence is there for exactly that.

## The easiest thing to extend: new lifts

Most "add support for X" requests need **no code change** — just a new entry in
[`formcheck/lifts.json`](formcheck/lifts.json). See [docs/adding-a-lift.md](docs/adding-a-lift.md).
Open a PR with the new lift config and a short note on the camera view it expects.

## Design rule (please keep it)

The measurement layer is **deterministic geometry over detected joints — no model writes a
number**. Pose estimation locates the joints; everything downstream (angles, depth, reps,
tracking, symmetry) is plain maths, and the coaching is rule-based. Contributions that keep
the measurement honest and auditable are the ones that fit. See
[docs/how-it-works.md](docs/how-it-works.md).

## Running it locally

```bash
uv run formcheck/analyze_lift.py examples/squat-side.mp4 --lift back-squat
```

First run downloads the BlazePose model (~30 MB) into `formcheck/models/` (gitignored).
