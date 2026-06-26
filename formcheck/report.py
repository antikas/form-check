"""
report.py - deterministic coaching report from the structured metrics record.

Pure rules over measured numbers. No model writes here; this is the explanation
layer reading the truth path. build_report() returns markdown; append_history()
adds one row to an optional history log.
"""


def _f(x, d=0):
    return "n/a" if x is None else f"{x:.{d}f}"


def _depth_summary(results):
    """Returns (label, stats-dict) for the rep_signal's bottom values."""
    sig = results["rep_signal"]
    return sig, results["summary"].get(f"{sig}_bottom")


def _consistency(std):
    if std is None:
        return ""
    if std < 3:
        return "metronome-consistent (std < 3 degrees)"
    if std < 6:
        return "consistent (std < 6 degrees)"
    return f"variable (std {std:.1f} degrees) - worth a look"


def _rom_verdict(results, cfg):
    """For hinge lifts: did depth deepen, and is the extra range hip- or spine-driven?"""
    if results["rep_signal"] != "trunk":
        return None
    tv = results["trends"].get("trunk_vs_rep")
    hv = results["trends"].get("hip_vs_rep")
    thc = results["trends"].get("trunk_vs_hip_corr")
    if not tv or abs(tv["slope"]) < 0.3:
        return None  # depth held steady - nothing to explain
    deeper = tv["slope"] > 0
    if not deeper:
        return ("Depth got *shallower* across the set (trunk "
                f"{tv['first']:.0f} -> {tv['last']:.0f} degrees).", None)
    base = (f"Hinge deepened across the set (trunk {tv['first']:.0f} -> {tv['last']:.0f} degrees). ")
    hip_driven = thc is not None and thc < -0.2 and hv is not None and hv["slope"] < 0
    if hip_driven:
        return (base + f"Hip flexion increased to match (hip {hv['first']:.0f} -> {hv['last']:.0f} degrees, "
                f"trunk-vs-hip corr {thc:+.2f}).", cfg.get("cues", {}).get("depth_from_hip"))
    return (base + "Hip flexion did NOT increase to match - the extra range may be coming from the spine.",
            cfg.get("cues", {}).get("depth_from_spine"))


def _knee_check(results, cfg):
    """Knee angle at the bottom vs the lift's expected band.

    Smaller knee angle = more bent = deeper. So:
      - BELOW the band (more bent than expected): for a hinge the knees are
        drifting toward a squat (knee_too_bent); for a squat it is simply depth
        past the band (deep) and not a fault.
      - ABOVE the band (straighter than expected): for a hinge that is near-locked
        (knee_too_straight); for a squat that is shallow.
    Each branch falls back only to the cue that matches its sign - never 'shallow'
    on the deeper branch (the bug that mislabelled a deep squat as short of parallel).
    """
    s = results["summary"].get("knee_bottom")
    exp = cfg.get("expect", {})
    rng = exp.get("knee_deg") or exp.get("bottom_knee_deg")
    if not s or not rng:
        return None
    cues = cfg.get("cues", {})
    lo, hi = rng[0], rng[1]
    if s["mean"] < lo:  # more bent than expected = deeper than the target band
        return cues.get("knee_too_bent") or cues.get("deep") or \
            f"Knee angle at the bottom ({s['mean']:.0f} degrees) is below the expected " \
            f"{lo}-{hi} - deeper than the target band (not a fault for a squat)."
    if s["mean"] > hi:  # straighter than expected = shallower than the target band
        return cues.get("knee_too_straight") or cues.get("shallow") or \
            f"Knee angle at the bottom ({s['mean']:.0f} degrees) is above the expected " \
            f"{lo}-{hi} - shallower than the target band."
    return None


def _tempo_line(results):
    t = results.get("tempo_mean", {})
    ecc = t.get("ecc_s"); con = t.get("con_s")
    if not ecc or not con:
        return None
    line = f"Tempo: ~{ecc['mean']:.1f}s down / ~{con['mean']:.1f}s up."
    if min(ecc["mean"], con["mean"]) < 0.5:
        line += " One phase is quite fast - check it is controlled, not dropped."
    return line


def _press_findings(results, cfg):
    """Findings for press lifts (OHP/bench): lockout, layback at the top, and bar path.
    Bar path is the wrist as a bar proxy (sagittal plane only) - stated as such."""
    out = []
    exp = cfg.get("expect", {})
    cues = cfg.get("cues", {})
    lk = results.get("lockout") or {}

    et = lk.get("elbow_top")
    band = exp.get("top_elbow_deg")
    if et:
        line = (f"- **Lockout:** elbow at the top averaged **{et['mean']:.0f}°** "
                f"(range {et['min']:.0f}-{et['max']:.0f}°, {_consistency(et['std'])}).")
        if band:
            tot = [r for r in results["reps"] if r.get("elbow_top") is not None]
            n_lock = sum(1 for r in tot if r["elbow_top"] >= band[0])
            if tot:
                line += f" **{n_lock}/{len(tot)} reps** reached the {band[0]}°+ lockout band."
                if n_lock < len(tot) and cues.get("short_lockout"):
                    line += f" {cues['short_lockout']}"
        out.append(line)
        out.append("  - Elbow angle at lockout is noisy from an oblique/occluded view; trust it on a clean lateral clip, treat it as indicative otherwise.")

    tt = lk.get("trunk_top")
    if tt:
        stand = results.get("trunk_standing_p5")
        extra = f" (standing ~{stand:.0f}°, so ~{tt['mean']-stand:+.0f}° more at lockout)" if stand is not None else ""
        line = f"- **Layback at lockout:** trunk ~**{tt['mean']:.0f}°** from vertical{extra}, {_consistency(tt['std'])}."
        thr = (exp.get("bottom_trunk_deg") or [0, 20])[1]
        if tt["mean"] > thr and cues.get("layback"):
            line += f" {cues['layback']}"
        else:
            line += " No obvious lean-back creep under load."
        out.append(line)

    bp = results.get("bar_path")
    if bp:
        vr = bp.get("v_rom"); hd = bp.get("h_drift"); eff = bp.get("path_eff")
        if vr:
            out.append(f"- **Bar path — vertical travel:** ~**{vr['mean']:.2f}** torso-lengths/rep (std {vr['std']:.2f}).")
        if hd:
            sgn = bp.get("h_drift_signed_mean")
            net = f", net {sgn:+.2f}" if sgn is not None else ""
            out.append(f"- **Bar path — horizontal drift:** avg **{hd['mean']:.2f}** torso-lengths off vertical{net}. "
                       f"Lower = straighter; a press should travel near-vertical.")
        if eff:
            out.append(f"- **Bar path — efficiency:** path ÷ straight = **{eff['mean']:.2f}** "
                       f"(1.0 = dead vertical, higher = more wander).")
        xt = bp.get("x_top_consistency")
        if xt is not None:
            out.append(f"- **Lockout stacking:** horizontal spread of the top position **{xt:.2f}** torso-lengths (low = reps stack).")
        src = results.get("bar_source") or "wrist"
        cov = results.get("bar_coverage")
        cov_s = f", found on {cov*100:.0f}% of frames" if cov is not None else ""
        out.append(f"  - Bar path is from the **{src}**{cov_s} — the straight edge between your wrists, sagittal plane only; lateral tilt and left/right still need a front view.")
    return out


def _pull_findings(results, cfg):
    """Findings for pull lifts (rows / pulldown / curls): reps, ROM, tempo, and the stability of
    the watch-angle (torso for rows = the heave check; elbow for curls)."""
    out = []
    cues = cfg.get("cues", {})
    rom = results.get("rom_tl")
    if rom:
        out.append(f"- **Range of motion:** ~**{rom['mean']:.2f}** torso-lengths of implement travel per rep "
                   f"(std {rom['std']:.2f}) — consistent travel = consistent ROM.")
    w = results.get("watch") or {}
    ang, ab, tr = w.get("angle"), w.get("at_bottom"), w.get("trend")
    if ab and ang == "trunk":
        line = (f"- **Torso stability (the row's signature check):** trunk held at ~**{ab['mean']:.0f}°** "
                f"from vertical, {_consistency(ab['std'])}.")
        if tr and tr.get("slope", 0) > 0.5:   # trunk angle climbing across the set = heaving the weight up
            line += f" It **rises across the set** ({tr['first']:.0f}→{tr['last']:.0f}°)."
            if cues.get("torso_heave"):
                line += f" {cues['torso_heave']}"
        else:
            line += " It holds across the set — you're rowing the weight, not heaving it."
        out.append(line)
    elif ab and ang == "elbow":
        out.append(f"- **Elbow / ROM:** elbow at the extended bottom averaged **{ab['mean']:.0f}°** "
                   f"({_consistency(ab['std'])}); consistent extension = consistent ROM.")
    ht = results.get("head_travel_tl")
    if ht and ht.get("mean") is not None:
        m = ht["mean"]
        if m > 0.15:
            out.append(f"- **Head:** your head moves **{m:.2f} torso-lengths** relative to the torso each rep — "
                       f"it's reaching toward the bar (pecking) rather than staying neutral with the spine. "
                       f"Keep the head packed, let the bar come to you.")
        else:
            out.append(f"- **Head:** stays put relative to the torso (~{m:.2f} TL/rep) — neutral neck, good.")
    if cues.get("limited"):
        out.append(f"  - {cues['limited']}")
    return out


def _front_findings(results, cfg):
    """Front-on squat findings: knee tracking / valgus and left-right symmetry - the two
    things a side view explicitly can't see. Depth is foreshortened front-on, so it defers
    to the side clip."""
    out = []
    fr = results.get("front") or {}
    s = fr.get("summary") or {}
    cues = cfg.get("cues", {})
    nd = fr.get("n_dropped") or 0
    if nd:
        out.append(f"- **Reps:** {fr.get('n_valid')} clean reps measured here; {nd} end-of-set frame(s) "
                   f"dropped as re-rack / non-squat (the rep detector over-counts the rack-up).")
    kar = s.get("knee_ankle_ratio")
    stand = fr.get("standing_ratio")
    tr = fr.get("ratio_trend")
    if kar:
        line = (f"- **Knee tracking (the front view's headline):** at the bottom your knees sit at "
                f"**{kar['mean']:.2f}× your foot width** (1.0 = knees stacked over feet; higher = driven out; "
                f"below ~0.85 = caving in).")
        if stand and stand.get("mean"):
            line += f" Standing it's {stand['mean']:.2f}×, so under load the bottom moves {kar['mean']-stand['mean']:+.2f}."
        out.append(line)
        if kar["mean"] < 0.85:
            out.append(f"  - {cues.get('valgus') or 'Knees track inside the feet (valgus) — cue knees-out / spread the floor.'}")
        elif kar["mean"] > 1.45:
            out.append("  - Knees drive well outside the feet — only a flag if it rolls you onto the outer foot; otherwise fine.")
        else:
            out.append("  - Knees track over the feet — no cave. Good.")
        if tr and tr["slope"] < -0.03:
            out.append(f"  - Trend to watch: knee width narrows across the set ({tr['first']:.2f}→{tr['last']:.2f}×) — "
                       f"early-fatigue cave, it'll show on the last reps first.")
    lt, rt = s.get("left_track"), s.get("right_track")
    if lt and rt:
        even = abs(lt["mean"] - rt["mean"]) < 0.12
        out.append(f"- **Left vs right knee:** each knee sits ~left {lt['mean']:.2f} / right {rt['mean']:.2f} "
                   f"hip-widths out from its own foot — "
                   + ("even, both sides track the same." if even else "uneven — one knee drifts differently, worth a look."))
    sh, hp, ls = s.get("shoulder_tilt"), s.get("hip_tilt"), s.get("lateral_shift")
    bits = []
    if sh:
        bits.append(f"shoulder/bar line ~{sh['mean']:.1f}° off level")
    if hp:
        bits.append(f"pelvis ~{hp['mean']:.1f}° off level")
    if ls:
        bits.append(f"weight ~{ls['mean']:.2f} hip-widths off-centre")
    if bits:
        level = (not sh or sh["mean"] < 3) and (not hp or hp["mean"] < 3) and (not ls or ls["mean"] < 0.1)
        out.append(f"- **Symmetry:** {', '.join(bits)} — "
                   + ("square and centred, no favoured side." if level
                      else "a bit of asymmetry; if it's consistent across reps, check a side-preference or a mobility gap."))
    out.append("  - Depth from the front is foreshortened — the **side view is the depth source of truth**; "
               "this clip is for knee-tracking and symmetry.")
    return out


def build_report(results, cfg, video_name, plot_name, barpath_name=None):
    sig, depth = _depth_summary(results)
    is_press = results.get("is_press", False)
    track = results.get("detect_rate_window") or results["detect_rate"]
    track_lbl = "in the working set" if results.get("detect_rate_window") else "of frames"
    L = []
    L.append(f"# Form check — {results['lift_name']}  ({results['recorded_date']})")
    L.append("")
    n_reps_disp = results["n_reps"]
    if results.get("view") == "front" and (results.get("front") or {}).get("n_valid") is not None:
        n_reps_disp = results["front"]["n_valid"]   # front: report the clean count, not the re-rack-inflated raw
    L.append(f"**Reps (working set):** {n_reps_disp}  ·  **View:** {results['view']}  ·  "
             f"**Tracking:** {track*100:.0f}% {track_lbl}")
    if track < 0.8:
        L.append("")
        L.append("> Tracking was patchy (under 80%). Treat the numbers as indicative; "
                 "reshoot with the whole body in frame and better light if you want them tighter.")
    L.append("")
    L.append("## What the camera could measure")
    L.append("")
    for r in results.get("reliable", []):
        L.append(f"- {r}")
    L.append("")
    L.append("## Findings")
    L.append("")
    if results.get("view") == "front":
        for line in _front_findings(results, cfg):
            L.append(line)
    elif is_press:
        for line in _press_findings(results, cfg):
            L.append(line)
    elif results.get("is_amplitude"):
        for line in _pull_findings(results, cfg):
            L.append(line)
    else:
        if depth:
            L.append(f"- **Depth / range:** {sig} angle at the bottom averaged "
                     f"**{depth['mean']:.0f} degrees** (range {depth['min']:.0f}-{depth['max']:.0f}), "
                     f"{_consistency(depth['std'])}.")
        rom = _rom_verdict(results, cfg)
        if rom:
            L.append(f"- **Range trend:** {rom[0]}")
            if rom[1]:
                L.append(f"  - {rom[1]}")
        kc = _knee_check(results, cfg)
        if kc:
            L.append(f"- **Knees:** {kc}")
        # squat upright check
        exp = cfg.get("expect", {})
        ts = results["summary"].get("trunk_bottom")
        if ts and exp.get("bottom_trunk_deg") and ts["mean"] > exp["bottom_trunk_deg"][1]:
            tp = cfg.get("cues", {}).get("trunk_pitch") or cfg.get("cues", {}).get("layback")
            if tp:
                L.append(f"- **Torso:** {tp} (measured ~{ts['mean']:.0f} degrees)")
    tl = _tempo_line(results)
    if tl:
        L.append(f"- **{tl}**")
    if cfg.get("cues", {}).get("crop_warning") and results["view"] == "side":
        L.append(f"- **Framing:** {cfg['cues']['crop_warning']}")
    L.append("")
    L.append("## What this view CANNOT tell you")
    L.append("")
    for n in results.get("not_from_view", []):
        L.append(f"- {n}")
    L.append("")
    if cfg.get("notes"):
        L.append(f"_{cfg['notes']}_")
        L.append("")
    L.append("## Artefacts")
    L.append("")
    if results.get("view") == "front":
        annot_note = "(knee line magenta vs ankle line yellow; cave shows as a shorter knee line)"
    elif is_press:
        annot_note = "(bar-path trail drawn on the wrist)"
    else:
        annot_note = "(skeleton + live joint angles)"
    L.append(f"- Annotated video: `{video_name}`  {annot_note}")
    L.append(f"- Signal trace: `{plot_name}`")
    if barpath_name:
        L.append(f"- Bar-path plot: `{barpath_name}`")
    L.append("- Per-frame metrics: `*_metrics.csv`  ·  structured record: `*_results.json`")
    L.append("")
    L.append("---")
    if results.get("view") == "front":
        L.append("_Measurement by BlazePose (deterministic geometry); coaching rules are rule-based. "
                 "Front-on, knee-tracking and left/right symmetry are the reliable axes; **depth and trunk lean are "
                 "foreshortened — read those off the side clip.** Spine curvature still needs a fitted-top reshoot._")
    else:
        L.append("_Measurement by BlazePose (deterministic geometry); coaching rules are rule-based. "
                 "Joint angles are reliable; spine curvature, valgus and symmetry are not certifiable from a single 2D side view._")
    return "\n".join(L)


def _history_note(results, cfg):
    rom = _rom_verdict(results, cfg)
    if rom and "hip-driven" in (rom[1] or "").lower():
        return "deeper, hip-driven (hamstring ROM)"
    if rom and rom[1] and "spine" in rom[1].lower():
        return "deeper - check spine"
    if rom and rom[0].startswith("Depth got *shallower*"):
        return "shallower across set"
    return "depth steady"


HISTORY_HEADER = """# Form Analysis History

Append-only log of lift-form analyses (BlazePose measurement). One row per analysed clip.

| Date | Lift | Reps | Depth (bottom, mean±std) | Range trend | Tracking | Clip / report |
|------|------|------|--------------------------|-------------|----------|---------------|
"""


def append_history(path, results, cfg=None):
    import os
    if results.get("view") == "front":
        fr = results.get("front") or {}
        s = fr.get("summary") or {}
        kar = s.get("knee_ankle_ratio")
        depth_str = f"knee {kar['mean']:.2f}x feet" if kar else "n/a"
        sh, hp = s.get("shoulder_tilt"), s.get("hip_tilt")
        note = (f"symm sh{sh['mean']:.0f}deg/hip{hp['mean']:.0f}deg" if (sh and hp) else "front: knee-track + symmetry")
    elif results.get("is_press"):
        lk = (results.get("lockout") or {}).get("elbow_top")
        depth_str = f"lockout {lk['mean']:.0f}±{lk['std']:.0f}°" if lk else "n/a"
        bp = results.get("bar_path") or {}
        note = f"bar drift {bp['h_drift']['mean']:.2f} TL" if bp.get("h_drift") else "press"
    elif results.get("is_amplitude"):
        rom = results.get("rom_tl")
        depth_str = f"ROM {rom['mean']:.2f}±{rom['std']:.2f} TL" if rom else "n/a"
        w = results.get("watch") or {}
        ab, tr = w.get("at_bottom"), w.get("trend")
        if w.get("angle") == "trunk" and ab:
            note = (f"torso {ab['mean']:.0f}° " + ("RISES (heave)" if tr and tr.get("slope", 0) > 0.5 else "held"))
        elif w.get("angle") == "elbow" and ab:
            note = f"elbow ext {ab['mean']:.0f}°"
        else:
            note = "pull"
    else:
        sig, depth = _depth_summary(results)
        note = _history_note(results, cfg or {"cues": {}, "expect": {}, "rep_signal": results["rep_signal"]})
        depth_str = f"{depth['mean']:.0f}±{depth['std']:.0f}° ({sig})" if depth else "n/a"
    track = results.get("detect_rate_window") or results["detect_rate"]
    rel = results.get("archive_rel")
    link = (f"[clip]({rel}/clip.mp4) · [report]({rel}/report.md)" if rel
            else f"`{os.path.basename(results['video'])}`")
    n_disp = (results.get("front") or {}).get("n_valid") if results.get("view") == "front" else None
    if n_disp is None:
        n_disp = results["n_reps"]
    row = (f"| {results['recorded_date']} | {results['lift_name']} | {n_disp} | "
           f"{depth_str} | {note} | {track*100:.0f}% | {link} |\n")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(HISTORY_HEADER)
    with open(path, "a", encoding="utf-8") as f:
        f.write(row)
