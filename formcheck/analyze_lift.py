# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "mediapipe==0.10.35",
#   "opencv-python",
#   "numpy",
#   "scipy",
#   "matplotlib",
# ]
# ///
"""
analyze_lift.py - single-camera lifting form analysis (deterministic measurement layer).

Runs MediaPipe BlazePose over a side-view lifting clip, measures joint angles per
frame, auto-detects the working set (discarding setup/walking), and writes:
  out/<name>_annotated.mp4  - skeleton + live angles drawn on the video
  out/<name>_metrics.csv    - per-frame measured angles
  out/<name>_trunk.png      - signal trace with detected reps marked
  out/<name>_results.json   - structured metrics record (the SSOT for the report)
  out/<name>_report.md      - written coaching report (deterministic, rule-based)

The truth path is pure geometry over detected joints - no model writes a number.
BlazePose locates the joints; the math and the rules are deterministic.

Usage:
  uv run analyze_lift.py <video> --lift back-squat [--scale 0.5]
         [--history history.md] [--archive-dir clips/] [--out-dir DIR]

"""
import argparse, csv, hashlib, json, math, os, subprocess, sys, tempfile, datetime
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from scipy.signal import find_peaks, savgol_filter

import report  # local module

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "models", "pose_landmarker_heavy.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task")
MODEL_SHA256 = "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"
MODEL_BYTES = 30_664_242

# BlazePose 33-landmark indices
NOSE, L_EAR, R_EAR = 0, 7, 8
L_SHO, R_SHO = 11, 12
L_ELB, R_ELB = 13, 14
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24
L_KNE, R_KNE = 25, 26
L_ANK, R_ANK = 27, 28
L_FOOT, R_FOOT = 31, 32

CONNECTIONS = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
               (23, 25), (25, 27), (27, 29), (29, 31), (27, 31),
               (24, 26), (26, 28), (28, 30), (30, 32), (28, 32), (0, 7), (0, 8)]
KEY_JOINTS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]


def _is_pinned_model(model_path):
    try:
        if os.path.getsize(model_path) != MODEL_BYTES:
            return False
        digest = hashlib.sha256()
        with open(model_path, "rb") as model_file:
            for block in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(block)
    except OSError:
        return False
    return digest.hexdigest() == MODEL_SHA256


def ensure_model():
    if _is_pinned_model(MODEL_PATH):
        return

    temporary_path = None
    try:
        model_dir = os.path.dirname(os.path.abspath(MODEL_PATH))
        os.makedirs(model_dir, exist_ok=True)
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(MODEL_PATH)}.", suffix=".tmp", dir=model_dir)
        os.close(descriptor)
        print("downloading BlazePose model (one-time, ~30 MB)...", flush=True)
        command = [
            "curl", "-q", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "15", "--max-time", "120", "--output", temporary_path, MODEL_URL,
        ]
        environment = os.environ.copy()
        environment.pop("SSLKEYLOGFILE", None)
        result = subprocess.run(command, env=environment)
        if result.returncode != 0 or not _is_pinned_model(temporary_path):
            sys.exit("model download failed - fetch it manually from the URL above (see README).")
        os.replace(temporary_path, MODEL_PATH)
        if not _is_pinned_model(MODEL_PATH):
            sys.exit("model download failed - fetch it manually from the URL above (see README).")
    except OSError:
        sys.exit("model download failed - fetch it manually from the URL above (see README).")
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except OSError:
                pass


ROT_CODES = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def apply_rot(frame, deg):
    code = ROT_CODES.get(deg)
    return frame if code is None else cv2.rotate(frame, code)


def detect_orientation(video, model_path, scale, n=7):
    """Find which way is up. BlazePose is trained on UPRIGHT people, so a bench-press lifter
    (horizontal) or a clip whose rotation metadata OpenCV ignored gets tracked as noise. Sample
    a few frames, try all four 90 deg rotations, and pick the one with the best mean landmark
    presence. General fix: works for any lift and any phone orientation, no per-lift hack."""
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE, min_pose_detection_confidence=0.4)
    lm = vision.PoseLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(int(total * 0.2), int(total * 0.8), n).astype(int)
    score = {0: 0.0, 90: 0.0, 180: 0.0, 270: 0.0}
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        if scale != 1.0:
            fr = cv2.resize(fr, (int(fr.shape[1] * scale), int(fr.shape[0] * scale)))
        for deg in score:
            rgb = np.ascontiguousarray(cv2.cvtColor(apply_rot(fr, deg), cv2.COLOR_BGR2RGB))
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if res.pose_landmarks:
                score[deg] += float(np.mean([p.visibility for p in res.pose_landmarks[0]]))
    cap.release(); lm.close()
    best = max(score, key=score.get)
    # Conservative: 0 deg (no rotation) is the safe default. Only override it when a rotation is
    # CLEARLY better (>=25%), so a near-tie on an upright clip can never wrongly rotate it into noise.
    if best != 0 and score[best] < 1.25 * score.get(0, 0.0):
        best = 0
    return best, {k: round(v, 2) for k, v in score.items()}


def angle_at(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n == 0:
        return np.nan
    return math.degrees(math.acos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0)))


def trunk_from_vertical(shoulder, hip):
    dx, dy = shoulder[0] - hip[0], shoulder[1] - hip[1]
    return math.degrees(math.atan2(abs(dx), -dy))


def pick_side(lm, W, H):
    def vis(idxs):
        return np.mean([lm[i].visibility for i in idxs])
    use_left = vis([L_SHO, L_HIP, L_KNE, L_ANK]) >= vis([R_SHO, R_HIP, R_KNE, R_ANK])
    m = ({"SHOULDER": L_SHO, "ELBOW": L_ELB, "WRIST": L_WRI, "HIP": L_HIP, "KNEE": L_KNE, "ANKLE": L_ANK}
         if use_left else
         {"SHOULDER": R_SHO, "ELBOW": R_ELB, "WRIST": R_WRI, "HIP": R_HIP, "KNEE": R_KNE, "ANKLE": R_ANK})
    return ("LEFT" if use_left else "RIGHT"), {k: np.array([lm[i].x * W, lm[i].y * H]) for k, i in m.items()}


def draw_pose(frame, lm, W, H, thr=0.3):
    pts = [(int(l.x * W), int(l.y * H), l.visibility) for l in lm]
    for i, j in CONNECTIONS:
        if pts[i][2] > thr and pts[j][2] > thr:
            cv2.line(frame, pts[i][:2], pts[j][:2], (245, 245, 245), 2, cv2.LINE_AA)
    for i in KEY_JOINTS:
        if pts[i][2] > thr:
            cv2.circle(frame, pts[i][:2], 4, (0, 200, 255), -1, cv2.LINE_AA)


def draw_trail(frame, trail):
    """Fading bar-path trail (the working-side wrist = the bar proxy). Newer = brighter/thicker."""
    pts = list(trail)
    n = len(pts)
    for k in range(1, n):
        a = k / n  # 0 (oldest) -> 1 (newest)
        cv2.line(frame, pts[k - 1], pts[k], (0, int(80 + 175 * a), 255),  # warm orange, BGR
                 max(1, int(1 + 3 * a)), cv2.LINE_AA)


def stats(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x):
        return None
    return {"min": float(np.min(x)), "max": float(np.max(x)),
            "mean": float(np.mean(x)), "std": float(np.std(x))}


def detect_set(sig, fps, bottom="max"):
    """Return (rep_bottom_idx[], tops_idx[], window=(i0,i1)). Auto-trims to the
    largest regularly-spaced cluster of reps (discards setup/walking)."""
    s = np.array(sig, float)
    if bottom == "max":
        s = np.where(s > 90, np.nan, s)  # torso past parallel is impossible = glitch
    mask = ~np.isnan(s)
    if mask.sum() < 10:
        return [], [], (0, len(s) - 1)
    s = np.interp(np.arange(len(s)), np.where(mask)[0], s[mask])
    win = max(5, int(fps * 0.4) | 1)
    if win < len(s):
        s = savgol_filter(s, win, 2)
    direction = s if bottom == "max" else -s
    prom = max(8.0, 0.3 * (np.percentile(direction, 95) - np.percentile(direction, 5)))
    peaks, _ = find_peaks(direction, prominence=prom, distance=int(fps * 1.0))
    tops, _ = find_peaks(-direction, prominence=prom * 0.6, distance=int(fps * 0.6))
    if len(peaks) < 3:
        return list(peaks), list(tops), (0, len(s) - 1)
    spac = np.diff(peaks); med = np.median(spac)
    # longest contiguous run of peaks separated by <= 1.8*median spacing
    best, cur = [peaks[0]], [peaks[0]]
    for k in range(1, len(peaks)):
        if spac[k - 1] <= 1.8 * med:
            cur.append(peaks[k])
        else:
            best = cur if len(cur) > len(best) else best
            cur = [peaks[k]]
    best = cur if len(cur) > len(best) else best
    # amplitude filter: drop peaks whose depth is an outlier vs the set median (walking/standing junk)
    vals = s[best]; med_v = np.median(vals); mad = np.median(np.abs(vals - med_v))
    thr = max(12.0, 3.5 * mad)
    best = [p for p in best if abs(s[p] - med_v) <= thr]
    if len(best) >= 3:  # re-take the largest spacing-cluster among the survivors
        spac2 = np.diff(best); med = np.median(spac2)
        b2, cur2 = [best[0]], [best[0]]
        for k in range(1, len(best)):
            if spac2[k - 1] <= 1.8 * med:
                cur2.append(best[k])
            else:
                b2 = cur2 if len(cur2) > len(b2) else b2; cur2 = [best[k]]
        best = cur2 if len(cur2) > len(b2) else b2
    i0 = int(max(0, best[0] - 0.6 * med)); i1 = int(min(len(s) - 1, best[-1] + 0.6 * med))
    return best, list(tops), (i0, i1)


def detect_reps_amplitude(sig, fps, bottom="max"):
    """Rep detector for presses, keyed off bar height (the bar going up/down).

    Deliberately does NOT cull by spacing-regularity or amplitude-MAD - those drop
    the slow, ragged FATIGUE reps at the end of a set, which are the ones that matter.
    A rep is anything that moves the bar through real vertical range; we gate only on
    that (prominence vs a ROBUST span), then take first-bottom -> last-bottom as the window.

    Robust to setup spikes: when the hands drop or the bar is unracked the height signal
    flies to outliers that used to blow up the amplitude scale (and got mistaken for the
    only 'reps'). We flatten those to the median BEFORE scaling, so the real reps set the bar."""
    s = np.array(sig, float)
    mask = ~np.isnan(s)
    if mask.sum() < 10:
        return [], [], (0, len(s) - 1)
    s = np.interp(np.arange(len(s)), np.where(mask)[0], s[mask])
    med = np.median(s)
    mad = np.median(np.abs(s - med)) or (np.std(s) or 1.0)
    s = np.where(np.abs(s - med) > 5 * mad, med, s)   # kill setup/unrack spikes (-> baseline, not a peak)
    win = max(5, int(fps * 0.4) | 1)
    if win < len(s):
        s = savgol_filter(s, win, 2)
    direction = s if bottom == "max" else -s          # peaks of `direction` = rep bottoms (rack/chest)
    span = np.percentile(direction, 90) - np.percentile(direction, 10)   # robust span (post-declip)
    prom = max(6.0, 0.28 * max(span, 2 * mad))         # a real rep moves the bar a real fraction of ROM
    bottoms, _ = find_peaks(direction, prominence=prom, distance=int(fps * 0.7))
    tops, _ = find_peaks(-direction, prominence=prom * 0.5, distance=int(fps * 0.5))
    if len(bottoms) == 0:
        return [], list(tops), (0, len(s) - 1)
    # working set = largest contiguous cluster of reps. Cadence is a TRIMMED median of the gaps
    # (ignoring the big setup/re-rack gaps so the threshold is stable, not wobbling with the peak
    # set); keep reps within 3x cadence. This drops the isolated unrack/setup peaks at the start
    # and the re-rack at the end, while KEEPING slow fatigue reps - a long pause before the last
    # grind still counts as in-set. Crucially: NO amplitude cull - that dropped the very reps that matter.
    bottoms = list(bottoms)
    if len(bottoms) >= 3:
        g = np.diff(bottoms).astype(float)
        rhythm = float(np.median(g[g <= np.percentile(g, 60)])) if len(g) else 1.0
        thr = 3.0 * max(rhythm, 1.0)
        best, cur = [bottoms[0]], [bottoms[0]]
        for i in range(1, len(bottoms)):
            if g[i - 1] <= thr:
                cur.append(bottoms[i])
            else:
                if len(cur) > len(best):
                    best = cur
                cur = [bottoms[i]]
        if len(cur) > len(best):
            best = cur
        bottoms = best
    margin = (np.median(np.diff(bottoms)) * 0.6) if len(bottoms) > 1 else fps * 0.6
    i0 = int(max(0, bottoms[0] - margin)); i1 = int(min(len(s) - 1, bottoms[-1] + margin))
    return bottoms, list(tops), (i0, i1)


def _project_point(M, p1, p2):
    """Project point M onto the infinite line through p1->p2 (numpy 2-vectors)."""
    M, p1, p2 = np.array(M, float), np.array(p1, float), np.array(p2, float)
    d = p2 - p1
    dd = float(np.dot(d, d))
    if dd == 0:
        return M
    t = float(np.dot(M - p1, d)) / dd
    return p1 + t * d


def detect_bar(frame, Lw, Rw, torso, ang_tol=14):
    """Find THE BAR: the dominant straight edge running between the two wrists.
    Returns (bx, by, line_or_None). The bar point is the hands' centre snapped onto the
    detected bar line (so x stays anchored at the grip while y locks to the real bar).
    Hough is angle-gated to the wrist-to-wrist direction, so it can't lock onto a vertical
    rack upright. Falls back to the wrist midpoint when no clean line is found."""
    mx, my = (Lw[0] + Rw[0]) / 2.0, (Lw[1] + Rw[1]) / 2.0
    wlen = math.hypot(Rw[0] - Lw[0], Rw[1] - Lw[1])
    if wlen < 6 or torso < 6:
        return mx, my, None
    wrist_ang = math.degrees(math.atan2(Rw[1] - Lw[1], Rw[0] - Lw[0]))
    pad = 0.30 * torso
    H, W = frame.shape[:2]
    x0 = int(max(0, min(Lw[0], Rw[0]) - pad)); x1 = int(min(W, max(Lw[0], Rw[0]) + pad))
    y0 = int(max(0, my - pad)); y1 = int(min(H, my + pad))
    if x1 - x0 < 10 or y1 - y0 < 6:
        return mx, my, None
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=max(15, int(0.35 * wlen)),
                            minLineLength=int(0.5 * wlen), maxLineGap=int(0.25 * wlen))
    best, best_len = None, 0.0
    if lines is not None:
        for lx1, ly1, lx2, ly2 in lines[:, 0]:
            la = math.degrees(math.atan2(ly2 - ly1, lx2 - lx1))
            d = abs(((la - wrist_ang + 90) % 180) - 90)   # smallest angle between the two directions
            if d <= ang_tol:
                L = math.hypot(lx2 - lx1, ly2 - ly1)
                if L > best_len:
                    best_len = L
                    best = (x0 + lx1, y0 + ly1, x0 + lx2, y0 + ly2)
    if best is None:
        return mx, my, None
    bp = _project_point((mx, my), best[:2], best[2:])    # grip centre snapped onto the bar line
    # sanity: the bar is AT the hands. Reject a line whose snapped point strays too far from the
    # wrist midpoint (a parallel ceiling rail / rack rail Hough grabbed) and fall back to midpoint.
    if math.hypot(bp[0] - mx, bp[1] - my) > 0.30 * torso:
        return mx, my, None
    return float(bp[0]), float(bp[1]), best


def _nan_to_none(x, d=3):
    return None if (x is None or (isinstance(x, float) and np.isnan(x))) else round(float(x), d)


def smooth_series(a, fps):
    """Interpolate short gaps + light Savitzky-Golay. Without this, path-length metrics are
    dominated by per-frame tracking jitter, not real bar travel (path_eff blew up to ~6)."""
    a = np.array(a, float)
    m = ~np.isnan(a)
    if m.sum() < 5:
        return a
    ai = np.interp(np.arange(len(a)), np.where(m)[0], a[m])
    win = max(5, int(fps * 0.3) | 1)
    return savgol_filter(ai, win, 2) if win < len(ai) else ai


def bar_path_metrics(WX, WY, bottoms, tops, torso_len, fps):
    """Per-rep and summary bar-path from the wrist trace (the bar proxy), normalised to
    torso lengths so it is scale-free. y is image-down: smaller y = bar higher (lockout).
    Path measured on the press-up (rack -> lockout). Returns (per_rep[list], summary[dict]).
    Honest proxy: wrist != bar exactly; sagittal only."""
    WX = np.array(WX, float); WY = np.array(WY, float)
    TL = torso_len if (torso_len and torso_len > 1) else 1.0
    SX, SY = smooth_series(WX, fps), smooth_series(WY, fps)   # measure on the smoothed path, not raw jitter
    detok = ~np.isnan(WX) & ~np.isnan(WY)                     # frames with a real wrist detection
    per = []   # 1:1 with bottoms; None where this rep has no readable path
    for b in bottoms:
        nxt = min([t for t in tops if t > b], default=None)   # the lockout for this rep
        if nxt is None or detok[b:nxt + 1].sum() < 3:
            per.append(None); continue
        xs, ys = SX[b:nxt + 1], SY[b:nxt + 1]
        v_rom = (np.nanmax(ys) - np.nanmin(ys)) / TL           # vertical travel (torso-lengths)
        h_drift = (xs[-1] - xs[0]) / TL                        # net forward/back, bottom->top (+ = image-right)
        h_wander = (np.nanmax(xs) - np.nanmin(xs)) / TL        # total horizontal excursion
        path_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) / TL
        straight = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0])) / TL
        eff = path_len / straight if straight > 0.05 else None  # 1.0 = dead straight; higher = more wander
        per.append({"x_bottom": float(xs[0] / TL), "x_top": float(xs[-1] / TL),
                    "v_rom": float(v_rom), "h_drift": float(h_drift), "h_wander": float(h_wander),
                    "path_eff": eff})
    valid = [p for p in per if p]
    if not valid:
        return per, None
    def col(k):
        return [p[k] for p in valid if p[k] is not None and not (isinstance(p[k], float) and np.isnan(p[k]))]
    summ = {
        "n_reps_pathed": len(valid),
        "v_rom": stats([p["v_rom"] for p in valid]),
        "h_drift": stats([abs(p["h_drift"]) for p in valid]),     # magnitude of net drift
        "h_drift_signed_mean": _nan_to_none(np.mean(col("h_drift"))),
        "h_wander": stats([p["h_wander"] for p in valid]),
        "path_eff": stats(col("path_eff")),
        "x_top_consistency": _nan_to_none(np.std(col("x_top"))),   # do lockouts stack (low = consistent)
        "x_bottom_consistency": _nan_to_none(np.std(col("x_bottom"))),
    }
    per = [({k: _nan_to_none(v) for k, v in p.items()} if p else None) for p in per]
    return per, summ


def _med_at(arr, i, half=2):
    """Median of a small window around frame i, ignoring nan (noise-robust point sample)."""
    lo, hi = max(0, i - half), min(len(arr), i + half + 1)
    w = arr[lo:hi]
    w = w[~np.isnan(w)]
    return float(np.median(w)) if len(w) else np.nan


def front_metrics(F, bottoms, tops, knee_chan):
    """Frontal-plane squat metrics from BOTH sides' landmarks (image px, y-down).

    F: dict of (N,2) arrays for LSH,RSH,LHIP,RHIP,LKNE,RKNE,LANK,RANK.
    knee_chan: the sagittal knee-angle channel, used to validate that a "rep bottom" is
    actually a squat bottom (knee bent) and not the re-rack / a tracking glitch.
    Deterministic geometry, mirror-safe (uses widths + per-side knee-vs-own-foot offsets, never a
    left/right image assumption):
      - knee tracking: knee-separation / ankle-separation (1.0 = knees stack over feet,
        <1 = caving in / valgus, >1 = pushed out), plus per-side knee-over-own-foot offset.
      - symmetry: shoulder-line tilt (bar proxy), pelvis tilt, lateral weight shift (hip vs stance centre).
    Depth is foreshortened front-on, so it is NOT computed here - the side view owns depth.
    Bottoms whose frame is implausible (knee not bent, or impossible tilt/shift) are dropped so the
    re-rack and tracking glitches never pollute the summary."""
    def frame(i):
        g = lambda key, c: _med_at(F[key][:, c], i)
        LHx, RHx = g("LHIP", 0), g("RHIP", 0)
        LKx, RKx = g("LKNE", 0), g("RKNE", 0)
        LAx, RAx = g("LANK", 0), g("RANK", 0)
        LSx, RSx, LSy, RSy = g("LSH", 0), g("RSH", 0), g("LSH", 1), g("RSH", 1)
        LHy, RHy = g("LHIP", 1), g("RHIP", 1)
        hipw = abs(LHx - RHx)
        if np.isnan(hipw) or hipw < 1e-6:
            return None
        knee_sep, ank_sep = abs(LKx - RKx), abs(LAx - RAx)
        return {
            "knee_ankle_ratio": (knee_sep / ank_sep) if ank_sep > 1e-6 else np.nan,
            "left_track": abs(LKx - LAx) / hipw,      # how far each knee sits horizontally from its OWN foot
            "right_track": abs(RKx - RAx) / hipw,     # (hip-widths); a square set has similar L and R
            "shoulder_tilt": abs(math.degrees(math.atan2(LSy - RSy, abs(LSx - RSx) or 1e-6))),
            "hip_tilt": abs(math.degrees(math.atan2(LHy - RHy, abs(LHx - RHx) or 1e-6))),
            "lateral_shift": abs(((LHx + RHx) / 2.0 - (LAx + RAx) / 2.0) / hipw),
        }

    def plausible(d, kn):
        # a real squat bottom: knee is bent (not the standing re-rack), tilts and shift are physical
        return (d is not None and not np.isnan(d["knee_ankle_ratio"])
                and 0.4 <= d["knee_ankle_ratio"] <= 3.0
                and d["shoulder_tilt"] < 35 and d["hip_tilt"] < 35 and d["lateral_shift"] < 1.5
                and (not np.isnan(kn)) and kn < 130)

    keys = ["knee_ankle_ratio", "left_track", "right_track", "shoulder_tilt", "hip_tilt", "lateral_shift"]
    per = []
    for b in bottoms:
        d = frame(b)
        kn = knee_chan[b] if 0 <= b < len(knee_chan) else np.nan
        if not plausible(d, kn):
            continue
        d["n"] = len(per) + 1
        per.append(d)
    n_total, n_valid = len(bottoms), len(per)
    if not per:
        return {"n_valid": 0, "n_dropped": n_total, "per_rep": [], "summary": {},
                "standing_ratio": None, "ratio_trend": None}
    summ = {k: stats([d[k] for d in per if d.get(k) is not None and not np.isnan(d[k])]) for k in keys}
    sr = [frame(t) for t in tops]
    sr = [x["knee_ankle_ratio"] for x in sr
          if x is not None and not np.isnan(x["knee_ankle_ratio"]) and 0.4 <= x["knee_ankle_ratio"] <= 3.0]
    stand = stats(sr)
    xs = [d["n"] for d in per]
    ys = [d["knee_ankle_ratio"] for d in per]
    rtrend = ({"slope": round(float(np.polyfit(xs, ys, 1)[0]), 3),
               "first": round(ys[0], 2), "last": round(ys[-1], 2)} if len(xs) >= 3 else None)
    per_out = [{k: (round(d[k], 3) if d.get(k) is not None and not np.isnan(d[k]) else None)
                for k in keys + ["n"]} for d in per]
    return {"n_valid": n_valid, "n_dropped": n_total - n_valid,
            "per_rep": per_out, "summary": summ, "standing_ratio": stand, "ratio_trend": rtrend}


def main():
    ap = argparse.ArgumentParser(
        description="Single-camera lifting form analysis (deterministic measurement + coached report). "
                    "Reads a phone clip, writes an annotated video, a metrics record, and a report.")
    ap.add_argument("video", help="path to the lift video (side-on, or front-on for back-squat-front)")
    ap.add_argument("--lift", default="generic", help="lift key from lifts.json (e.g. back-squat, rdl, ohp, bench-press, back-squat-front)")
    ap.add_argument("--scale", type=float, default=0.5, help="downscale factor for processing speed (default 0.5)")
    ap.add_argument("--out-dir", default=None, help="output dir for artefacts (default: <video-dir>/out)")
    ap.add_argument("--history", default=None, help="optional markdown file to append a one-row summary to")
    ap.add_argument("--archive-dir", default=None,
                    help="optional dir to archive a compact trimmed+annotated clip + metrics + report")
    a = ap.parse_args()

    ensure_model()
    lifts = json.load(open(os.path.join(HERE, "lifts.json")))
    key = a.lift.lower()
    if key not in lifts:
        key = next((k for k, c in lifts.items() if key in [x.lower() for x in c.get("aliases", [])]), "generic")
    cfg = lifts[key]
    sig_name = cfg.get("rep_signal", "trunk")
    is_amplitude = sig_name in ("bar_y", "wrist_y", "wrist_x", "hip_y_center")  # position signals -> amplitude detector
    use_bar = sig_name == "bar_y"     # two-handed barbell: detect the bar between the wrists
    is_press = bool(cfg.get("press", False))  # presses get lockout / layback / bar-path; pulls don't
    is_front = cfg.get("view") == "front"     # front-on clip: frontal-plane geometry (valgus, symmetry), not sagittal
    watch_angle = cfg.get("watch_angle")      # the joint angle whose stability matters (trunk for rows, elbow for curls)

    rot_deg, rot_score = detect_orientation(a.video, MODEL_PATH, a.scale)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * a.scale)
    sH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * a.scale)
    W, H = (sH, sW) if rot_deg in (90, 270) else (sW, sH)   # frame dims AFTER upright rotation

    base = os.path.splitext(os.path.basename(a.video))[0]
    out_dir = a.out_dir or os.path.join(os.path.dirname(os.path.abspath(a.video)), "out")
    os.makedirs(out_dir, exist_ok=True)
    paths = {e: os.path.join(out_dir, f"{base}_{e}") for e in
             ["annotated.mp4", "metrics.csv", "trunk.png", "barpath.png", "results.json", "report.md"]}

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    landmarker = vision.PoseLandmarker.create_from_options(options)
    writer = cv2.VideoWriter(paths["annotated.mp4"], cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    times, TR, HP, KN, EL = [], [], [], [], []
    WX, WY, TLEN = [], [], []                     # working-side wrist + torso length (scale ruler)
    BX, BY = [], []                               # the BAR point (grip centre snapped onto the detected bar line)
    HDX, HDY = [], []                             # nose RELATIVE to shoulder = head pose vs torso (head-peck check)
    HCY = []                                      # hip-centre y = the FRONT-view rep signal (squat down = larger y)
    FRONT = {k: [] for k in ("LSH", "RSH", "LHIP", "RHIP", "LKNE", "RKNE", "LANK", "RANK")}  # both-sides frontal landmarks
    bar_hits = bar_attempts = 0                   # how often a real bar line was detected vs midpoint fallback
    from collections import deque
    trail = deque(maxlen=max(6, int(fps * 1.2)))  # ~1.2s fading bar-path trail
    fidx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if a.scale != 1.0:
            frame = cv2.resize(frame, (sW, sH))
        if rot_deg:
            frame = apply_rot(frame, rot_deg)   # upright for BlazePose (handles bench / rotated clips)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                          int(round(fidx * 1000.0 / fps)))
        tr = hp = kn = el = wx = wy = tl = bx = by = hdx = hdy = hcy = np.nan
        bar_line = None
        fpt = None
        if res.pose_landmarks:
            lm = res.pose_landmarks[0]
            _, P = pick_side(lm, W, H)
            if is_front:
                fpt = {k: (lm[i].x * W, lm[i].y * H) for k, i in
                       (("LSH", L_SHO), ("RSH", R_SHO), ("LHIP", L_HIP), ("RHIP", R_HIP),
                        ("LKNE", L_KNE), ("RKNE", R_KNE), ("LANK", L_ANK), ("RANK", R_ANK))}
                hcy = (lm[L_HIP].y + lm[R_HIP].y) / 2.0 * H
            tr = trunk_from_vertical(P["SHOULDER"], P["HIP"])
            hp = angle_at(P["SHOULDER"], P["HIP"], P["KNEE"])
            kn = angle_at(P["HIP"], P["KNEE"], P["ANKLE"])
            el = angle_at(P["SHOULDER"], P["ELBOW"], P["WRIST"])
            wx, wy = float(P["WRIST"][0]), float(P["WRIST"][1])
            tl = float(np.linalg.norm(P["SHOULDER"] - P["HIP"]))   # torso length = scale ruler
            if lm[NOSE].visibility > 0.3:                          # head position relative to the torso anchor
                hdx = float(lm[NOSE].x * W - P["SHOULDER"][0])
                hdy = float(lm[NOSE].y * H - P["SHOULDER"][1])
            if use_bar:
                Lw = (lm[L_WRI].x * W, lm[L_WRI].y * H)
                Rw = (lm[R_WRI].x * W, lm[R_WRI].y * H)
                if min(lm[L_WRI].visibility, lm[R_WRI].visibility) > 0.3:
                    bx, by, bar_line = detect_bar(frame, Lw, Rw, tl)
                    bar_attempts += 1
                    if bar_line is not None:
                        bar_hits += 1
                else:
                    bx, by = wx, wy           # only one wrist visible -> fall back to the working wrist
                trail.append((int(bx), int(by)))
            else:
                trail.append((int(wx), int(wy)))
            draw_pose(frame, lm, W, H)
            cv2.line(frame, tuple(P["SHOULDER"].astype(int)), tuple(P["HIP"].astype(int)), (0, 255, 0), 4, cv2.LINE_AA)
            if bar_line is not None:          # draw the actual detected bar (bold magenta)
                cv2.line(frame, (int(bar_line[0]), int(bar_line[1])), (int(bar_line[2]), int(bar_line[3])),
                         (255, 0, 255), 3, cv2.LINE_AA)
            for lab, val, y in [("trunk", tr, 28), ("hip", hp, 56), ("knee", kn, 84), ("elbow", el, 112)]:
                t = f"{lab}: {val:5.1f}"
                cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, t, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1, cv2.LINE_AA)
            if is_front and fpt is not None:   # knee line (magenta) vs ankle line (yellow): cave shows as a shorter knee line
                la, ra, lk, rk = fpt["LANK"], fpt["RANK"], fpt["LKNE"], fpt["RKNE"]
                cv2.line(frame, (int(la[0]), int(la[1])), (int(ra[0]), int(ra[1])), (0, 255, 255), 2, cv2.LINE_AA)
                cv2.line(frame, (int(lk[0]), int(lk[1])), (int(rk[0]), int(rk[1])), (255, 0, 255), 2, cv2.LINE_AA)
                ksep, asep = abs(lk[0] - rk[0]), abs(la[0] - ra[0])
                if asep > 1:
                    txt = f"knee/foot: {ksep/asep:4.2f}"
                    cv2.putText(frame, txt, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.putText(frame, txt, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 1, cv2.LINE_AA)
        draw_trail(frame, trail)
        writer.write(frame)
        times.append(fidx / fps); TR.append(tr); HP.append(hp); KN.append(kn); EL.append(el)
        WX.append(wx); WY.append(wy); TLEN.append(tl); BX.append(bx); BY.append(by)
        HDX.append(hdx); HDY.append(hdy); HCY.append(hcy)
        if is_front:
            for k in FRONT:
                FRONT[k].append(fpt[k] if fpt is not None else (np.nan, np.nan))
        fidx += 1
    cap.release(); writer.release(); landmarker.close()

    times = np.array(times)
    WX = np.array(WX, float); WY = np.array(WY, float)
    BX = np.array(BX, float); BY = np.array(BY, float)
    HDX = np.array(HDX, float); HDY = np.array(HDY, float)
    chan = {"trunk": np.array(TR), "hip": np.array(HP), "knee": np.array(KN), "elbow": np.array(EL),
            "wrist_y": WY, "wrist_x": WX, "bar_y": BY, "hip_y_center": np.array(HCY, float)}
    Farr = {k: np.array(v, float) for k, v in FRONT.items()} if is_front else None
    torso_len = float(np.nanmedian(TLEN)) if np.any(~np.isnan(np.array(TLEN, float))) else 1.0
    bar_coverage = round(bar_hits / bar_attempts, 2) if bar_attempts else None  # detected bar vs midpoint fallback
    n_detected = int(np.sum(~np.isnan(chan["trunk"])))

    with open(paths["metrics.csv"], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "trunk_deg", "hip_deg", "knee_deg", "elbow_deg", "wrist_x", "wrist_y", "bar_x", "bar_y"])
        for row in zip(times, TR, HP, KN, EL, WX, WY, BX, BY):
            w.writerow([f"{x:.3f}" if not np.isnan(x) else "" for x in row])

    detector = detect_reps_amplitude if is_amplitude else detect_set
    bottoms, tops, (i0, i1) = detector(chan[sig_name], fps, cfg.get("rep_bottom", "max"))
    bottoms = [b for b in bottoms if i0 <= b <= i1]
    tops = [t for t in tops if i0 <= t <= i1]

    reps = []
    for n, b in enumerate(bottoms, 1):
        prev_top = max([t for t in tops if t < b], default=None)
        next_top = min([t for t in tops if t > b], default=None)
        rep = {"n": n, "t_bottom": round(float(times[b]), 2)}
        for ch in ["trunk", "hip", "knee", "elbow"]:
            v = chan[ch][b]
            rep[ch] = None if np.isnan(v) else round(float(v), 1)
        rep["ecc_s"] = round(float(times[b] - times[prev_top]), 2) if prev_top is not None else None
        rep["con_s"] = round(float(times[next_top] - times[b]), 2) if next_top is not None else None
        if is_press and next_top is not None:   # lockout = the top AFTER the rack bottom (press-up)
            te, tt = chan["elbow"][next_top], chan["trunk"][next_top]
            rep["elbow_top"] = None if np.isnan(te) else round(float(te), 1)
            rep["trunk_top"] = None if np.isnan(tt) else round(float(tt), 1)
            rep["t_top"] = round(float(times[next_top]), 2)
        if is_amplitude and torso_len > 1:
            # ROM = the HALF-rep amplitude (bottom -> the further adjacent top), not the noisy whole-segment
            # ptp. A short rep (didn't reach full contraction) reads short here, which ptp masked.
            sigc = chan[sig_name]
            travels = [abs(sigc[b] - sigc[t]) for t in (prev_top, next_top)
                       if t is not None and not np.isnan(sigc[t]) and not np.isnan(sigc[b])]
            rep["rom_tl"] = round(max(travels) / torso_len, 3) if travels else None
            # head-travel: how far the head moves RELATIVE to the torso during the rep (a still head ~0;
            # a head pecking toward the bar swings the nose-vs-shoulder vector). torso-lengths.
            ht = None
            for t in (next_top, prev_top):
                if t is not None and not np.isnan(HDX[b]) and not np.isnan(HDX[t]):
                    ht = float(np.hypot(HDX[t] - HDX[b], HDY[t] - HDY[b]) / torso_len)
                    break
            rep["head_travel_tl"] = round(ht, 3) if ht is not None else None
        reps.append(rep)

    bar_summary, bar_per = None, []
    if is_press and bottoms:
        bar_per, bar_summary = bar_path_metrics(BX, BY, bottoms, tops, torso_len, fps)
        for rep, pp in zip(reps, bar_per):
            rep["path"] = pp

    front = front_metrics(Farr, bottoms, tops, chan["knee"]) if (is_front and bottoms) else None

    def trend(col):
        xs = [r["n"] for r in reps if r[col] is not None]
        ys = [r[col] for r in reps if r[col] is not None]
        if len(xs) < 3:
            return None
        slope = float(np.polyfit(xs, ys, 1)[0]); corr = float(np.corrcoef(xs, ys)[0, 1])
        return {"slope": round(slope, 2), "corr": round(corr, 2), "first": ys[0], "last": ys[-1]}

    tr_vs_hip = None
    pts = [(r["trunk"], r["hip"]) for r in reps if r["trunk"] is not None and r["hip"] is not None]
    if len(pts) >= 3:
        tr_vs_hip = round(float(np.corrcoef([p[0] for p in pts], [p[1] for p in pts])[0, 1]), 2)

    # within-window detect rate on the actual rep signal: honest tracking quality for the
    # working set, not dragged down by the (now-trimmed) setup dead air.
    detect_window = None
    if reps:
        win_sig = chan[sig_name][i0:i1 + 1]
        detect_window = round(float(np.mean(~np.isnan(win_sig))), 2) if len(win_sig) else None
    lockout = None
    if is_press:
        lockout = {"elbow_top": stats([r.get("elbow_top") for r in reps if r.get("elbow_top") is not None]),
                   "trunk_top": stats([r.get("trunk_top") for r in reps if r.get("trunk_top") is not None])}
    rom_summary = stats([r["rom_tl"] for r in reps if r.get("rom_tl") is not None]) if is_amplitude else None
    head_travel = (stats([r["head_travel_tl"] for r in reps if r.get("head_travel_tl") is not None])
                   if is_amplitude else None)
    # watch angle: the joint whose STABILITY is the form check (trunk for rows, elbow for curls)
    watch = None
    if watch_angle:
        watch = {"angle": watch_angle,
                 "at_bottom": stats([r.get(watch_angle) for r in reps if r.get(watch_angle) is not None]),
                 "trend": trend(watch_angle), "standing_p5": round(float(np.nanpercentile(chan[watch_angle], 5)), 1)}

    results = {
        "video": os.path.abspath(a.video),
        "recorded_date": str(datetime.date.fromtimestamp(os.path.getmtime(a.video))),
        "lift_key": key, "lift_name": cfg["name"], "view": cfg.get("view", "side"),
        "fps": round(fps, 2), "orientation_deg": rot_deg,
        "frames_total": len(times), "frames_detected": n_detected,
        "detect_rate": round(n_detected / max(1, len(times)), 2),
        "detect_rate_window": detect_window,
        "rep_signal": sig_name, "is_press": is_press, "is_amplitude": is_amplitude,
        "n_reps": len(reps), "reps": reps,
        "working_window_s": [round(float(times[i0]), 1), round(float(times[i1]), 1)] if reps else None,
        "summary": {ch + "_bottom": stats([r[ch] for r in reps if r.get(ch) is not None])
                    for ch in ["trunk", "hip", "knee", "elbow"]},
        "rom_tl": rom_summary, "head_travel_tl": head_travel, "watch": watch,
        "lockout": lockout,
        "front": front,
        "bar_path": bar_summary,
        "bar_source": (("detected bar line" if (bar_coverage and bar_coverage >= 0.5)
                        else "wrist midpoint (bar line rarely found)") if is_press else None),
        "bar_coverage": bar_coverage,
        "tempo_mean": {"ecc_s": stats([r["ecc_s"] for r in reps if r["ecc_s"]]),
                       "con_s": stats([r["con_s"] for r in reps if r["con_s"]])},
        "trunk_standing_p5": round(float(np.nanpercentile(chan["trunk"], 5)), 1),
        "trends": {"trunk_vs_rep": trend("trunk"), "hip_vs_rep": trend("hip"),
                   "knee_vs_rep": trend("knee"), "trunk_vs_hip_corr": tr_vs_hip},
        "reliable": cfg.get("reliable", []), "not_from_view": cfg.get("not_from_view", []),
    }
    archive_folder = f"{results['recorded_date']}_{key}_{base}" if (a.archive_dir and reps) else None
    if archive_folder:
        results["archive_rel"] = f"form-archive/{archive_folder}"
    json.dump(results, open(paths["results.json"], "w"), indent=2)

    # signal trace plot
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        sig = chan[sig_name]
        vertical_pos = sig_name in ("bar_y", "wrist_y")     # image-down position signals
        ylab = ("implement height (px, image-down)" if vertical_pos
                else "implement horizontal (px)" if sig_name == "wrist_x"
                else f"{sig_name} angle (deg)")
        plt.figure(figsize=(11, 4))
        plt.plot(times, sig, lw=1, alpha=0.4, label=f"{sig_name} (raw)")
        if reps:
            plt.axvspan(times[i0], times[i1], color="green", alpha=0.07, label="working set")
            for b in bottoms:
                plt.axvline(times[b], color="r", ls="--", alpha=0.5)
        if vertical_pos:
            plt.gca().invert_yaxis()  # implement up = up
        plt.xlabel("time (s)"); plt.ylabel(ylab)
        plt.title(f"{base} [{cfg['name']}]: {len(reps)} reps in the working set")
        plt.legend(loc="upper right"); plt.tight_layout(); plt.savefig(paths["trunk.png"], dpi=110)
    except Exception as e:
        print("plot skipped:", e)

    # bar-path plot (presses): the detected-bar trace in space, one line per rep, reps overlaid
    if is_press and reps:
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            TL = torso_len if torso_len > 1 else 1.0
            SBX, SBY = smooth_series(BX, fps), smooth_series(BY, fps)   # same smoothing as the metrics
            x0 = float(np.nanmean(SBX[bottoms]))   # centre on the mean rack position
            plt.figure(figsize=(5, 7)); npath = 0
            for b in bottoms:
                nxt = min([t for t in tops if t > b], default=None)
                if nxt is None:
                    continue
                xs, ys = SBX[b:nxt + 1], SBY[b:nxt + 1]
                g = ~np.isnan(xs) & ~np.isnan(ys)
                if g.sum() < 3:
                    continue
                plt.plot((xs[g] - x0) / TL, ys[g] / TL, lw=1.5, alpha=0.6); npath += 1
            plt.gca().invert_yaxis()  # image y is down -> bar going up shows up
            plt.axhline(0, color="0.8", lw=0.5)
            plt.xlabel("horizontal drift (torso-lengths)")
            plt.ylabel("bar height (torso-lengths)")
            plt.title(f"{base}: bar path, {npath} reps overlaid")
            plt.gca().set_aspect("equal", "box"); plt.tight_layout(); plt.savefig(paths["barpath.png"], dpi=110)
        except Exception as e:
            print("barpath plot skipped:", e)

    barpath_name = (os.path.basename(paths["barpath.png"])
                    if (is_press and os.path.exists(paths["barpath.png"])) else None)
    md = report.build_report(results, cfg, os.path.basename(paths["annotated.mp4"]),
                             os.path.basename(paths["trunk.png"]), barpath_name)
    open(paths["report.md"], "w", encoding="utf-8").write(md)

    # archive a compact trimmed+annotated clip + metrics into the archive dir
    if archive_folder:
        import shutil
        adir = os.path.join(a.archive_dir, archive_folder)
        os.makedirs(adir, exist_ok=True)
        shutil.copy(paths["report.md"], os.path.join(adir, "report.md"))
        shutil.copy(paths["results.json"], os.path.join(adir, "results.json"))
        shutil.copy(paths["trunk.png"], os.path.join(adir, "trace.png"))
        if is_press and os.path.exists(paths["barpath.png"]):
            shutil.copy(paths["barpath.png"], os.path.join(adir, "barpath.png"))
        w0, w1 = results["working_window_s"]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(w0), "-to", str(w1),
                        "-i", paths["annotated.mp4"], "-vf", "scale=-2:640",
                        "-c:v", "libx264", "-crf", "30", "-an", os.path.join(adir, "clip.mp4")])
        print(f"archived         : {adir}")

    if a.history and reps:
        report.append_history(a.history, results, cfg)

    print(f"lift             : {cfg['name']}  (signal: {sig_name})")
    print(f"orientation      : upright-rotated {rot_deg} deg  (scores {rot_score})")
    print(f"frames           : {len(times)}  ({n_detected} detected, {results['detect_rate']*100:.0f}%)")
    print(f"reps (working)   : {len(reps)}  window {results['working_window_s']}")
    print(f"report           : {paths['report.md']}")
    print(f"annotated video  : {paths['annotated.mp4']}")


if __name__ == "__main__":
    main()
