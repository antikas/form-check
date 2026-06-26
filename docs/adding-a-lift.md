# Adding a lift

Most lifts need no code. You add an entry to [`formcheck/lifts.json`](../formcheck/lifts.json) and the engine picks it up. You only touch Python if a lift needs a genuinely new measurement (the front-on squat was one such case; a normal new side-on lift is not).

## The shape of a lift entry

```json
"back-squat": {
  "name": "Back Squat",
  "aliases": ["back squat", "squat", "barbell squat", "high bar", "low bar"],
  "view": "side",
  "rep_signal": "knee",
  "rep_bottom": "min",
  "reliable": ["knee_angle (depth)", "trunk_angle", "hip_angle", "tempo", "rep_count", "depth_consistency"],
  "not_from_view": ["knee valgus (needs front view)", "left-right symmetry (needs front/rear view)"],
  "expect": { "bottom_knee_deg": [60, 110], "bottom_trunk_deg": [20, 55] },
  "cues": {
    "shallow": "Not reaching parallel (knee angle stayed high) - check if depth is intentional.",
    "deep": "Depth is past parallel. Fine if the knees and back are comfortable and the heels stay down.",
    "good": "Consistent depth, controlled tempo."
  },
  "notes": "Side view gives depth, trunk and tempo reliably; valgus needs a front view."
}
```

## The fields

- **`name`** display name in the report.
- **`aliases`** what a user might call it. The CLI and the agent match on these.
- **`view`** `side` (default) or `front`. `front` switches the engine to frontal-plane geometry (knee tracking, symmetry) instead of sagittal angles.
- **`rep_signal`** the channel whose ups and downs define the reps:
  - angle signals: `trunk`, `hip`, `knee`, `elbow`
  - position signals: `bar_y` (a two-handed barbell, detected between the wrists), `wrist_y`, `wrist_x`, `hip_y_center` (used by the front squat)
- **`rep_bottom`** `min` or `max`: is the bottom of a rep a minimum or a maximum of that signal. A squat's knee angle is smallest at the bottom, so `min`. A press's bar height is image-low at the rack, so it depends on the signal; copy a similar existing lift if unsure.
- **`reliable`** / **`not_from_view`** the honesty lists. They are printed verbatim in the report so the reader knows what the view does and does not support. Be conservative.
- **`expect`** optional angle bands the coaching rules check against, for example `bottom_knee_deg`, `bottom_trunk_deg`, `top_elbow_deg`.
- **`cues`** coaching strings keyed by condition. Common keys: `shallow`, `deep`, `good`, `valgus`, `layback`, `short_lockout`, `torso_heave`, `limited`. A rule fires the matching cue when its condition is met.
- **`notes`** a closing line in the report.

## Two flags that switch behaviour

- **`"press": true`** enables the press features: lockout (elbow at the top), layback (trunk at the top), and the sagittal bar path. Used by `ohp` and `bench-press`.
- **`"watch_angle": "trunk"`** (or `"elbow"`) names the joint whose *stability* is the form check, for pull lifts. Rows watch the trunk (are you heaving), curls watch the elbow (are you swinging).

## Workflow

1. Copy the nearest existing lift and adjust the fields.
2. Validate the JSON: `python -c "import json; json.load(open('formcheck/lifts.json'))"`.
3. Run it on a clip: `uv run formcheck/analyze_lift.py myclip.mp4 --lift your-new-key`.
4. Check the annotated video: does the skeleton sit on the joints, and does the rep count match what you did. If yes, you are done.

If your lift needs a measurement that does not exist yet (a new plane, a new body part), that is the code path, and a short issue describing the measurement is the best place to start.
