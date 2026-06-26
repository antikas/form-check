# How it works

The squat check is the hook. The way it is built is the actual idea, and it is worth one page.

## Two layers, and a hard line between them

`form-check` has a measurement layer and a coaching layer, and they are kept strictly apart.

**The measurement layer is deterministic geometry over detected joints.** A pose model (BlazePose) looks at each frame and returns the pixel positions of your joints. That is the only thing a learned model does here, and it does one job: locate joints. Everything after that is plain trigonometry on those points. A knee angle is the angle at the knee between the thigh and the shin. Depth is that angle at the lowest frame of a rep. A rep is a detected turnaround in a signal. Bar path is the wrist point tracked over time. None of these numbers come from a model. They come from maths you could check by hand.

**The coaching layer is rules over those numbers.** "Your knees track at 1.7 times foot width, so they are not caving" is a rule reading a measured ratio. The rules sit *on top of* the numbers, never inside them. They never overwrite a measurement with a guess.

The line between the two is the whole point: the model is kept out of the truth path.

## Why that matters

If you ask a general AI to "look at my squat and tell me how deep it is," it will give you a confident number, and that number is invented. It reads plausibly and it is not measured. You cannot audit it, you cannot reproduce it, and it will quietly drift.

Here the number is geometry. It is the same every time you run it, you can trace exactly where it came from, and when the camera genuinely cannot see something the tool says so instead of bluffing. That is the difference between a measurement and a vibe.

This is a small, friendly example of a general pattern: keep the probabilistic model out of the part of the system that owns what is true. Let it do perception. Let deterministic code own the record and the decision. The same shape applies anywhere correctness and auditability matter more than a confident-sounding answer.

## The pipeline, end to end

1. **Orientation.** Sample a few frames, try the four 90-degree rotations, keep the one where the body tracks best. This is why a clip shot in an odd phone orientation, or a lifter who is horizontal, still works.
2. **Per-frame landmarks.** Run BlazePose over every frame. For side-on work, take the more visible side. For front-on work, take both sides.
3. **Find the working set.** Detect the reps from a signal (a joint angle for most lifts, a position for presses and front squats), and trim the setup, the walk-out, and the re-rack so they do not pollute the numbers. A "rep" at the end with a straight knee is the rack-up, not a squat, and it is dropped.
4. **Per-rep metrics.** At each rep bottom and the adjacent top, compute the angles, depth, tempo, range, bar path, knee tracking, and symmetry that the lift's config asks for.
5. **Trends.** Fit across the reps: is depth holding or fading, is the torso creeping up on a row, do the knees narrow as you tire.
6. **Report.** Rules turn the measured record into a plain-English read, and state the limits of the view.

Every step writes to a structured record (`results.json`). The report is a pure function of that record. Re-running the report never changes a measurement.

## The honesty boundary

A single 2D camera can measure a lot and cannot measure everything, and the tool is built to know the difference.

- **Side-on** is accurate for sagittal-plane things: trunk lean, hip and knee and elbow angles, depth, tempo, and the bar path of a press.
- **Front-on** adds the frontal-plane things a side view physically cannot see: knee tracking and valgus, and left/right symmetry. Depth from the front is foreshortened, so the tool defers depth to the side clip.
- **Out of scope for one 2D view**, and the report says so: thoracic and lumbar spine curvature (there is no mid-spine landmark to measure), and anything needing true 3D.

The report always carries a "what this view cannot tell you" section. The output is allowed to be incomplete. It is not allowed to be wrong.
