# Examples

## What's here

- [`squat-side.mp4`](squat-side.mp4) — an anonymised side-on back squat: the lifter is kept sharp with the pose skeleton and the live trunk/hip/knee/elbow readout drawn on, while the background (bystanders, gym branding) is pixelated. This is roughly what the annotated output looks like.
- [`expected-output/report.md`](expected-output/report.md) — the coached report the tool produces for that lift. The text output you get back, so you can see the shape of a result before running anything.

## Run it on your own clip

The fastest way to see it work is on your own footage:

```bash
uv run formcheck/analyze_lift.py your-clip.mp4 --lift back-squat
```

That writes an annotated video, the report, and a metrics file into an `out/` folder next to your clip. See [the recording guide](../docs/recording-guide.md) for how to shoot a clip that tracks well.

## A note on the sample video

The sample is anonymised by masking to the lifter (from the pose detection) and pixelating everything outside that mask, so bystanders and any gym branding in the background are obscured while the lift stays clear. If you record your own, only your clip matters; nothing is uploaded anywhere.
