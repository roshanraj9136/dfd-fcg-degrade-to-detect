"""Numerical and tracking checks shared by the live inference pipeline.

Invalid or missing evidence is an analysis error, never a REAL prediction.
These helpers need only NumPy and can be tested without downloading models.
"""
import numpy as np


class InvalidScores(ValueError):
    """The detector did not produce a complete, finite set of scores."""


def finite_array(value, name="scores", ndim=None):
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidScores(f"{name} must be numeric") from exc
    if not a.size or not np.isfinite(a).all():
        raise InvalidScores(f"{name} must be nonempty and finite")
    if ndim is not None and a.ndim != ndim:
        raise InvalidScores(f"{name} must have {ndim} dimensions")
    return a


def sigmoid(logits):
    """Stable at large finite logits; reject NaN/Inf instead of propagating them."""
    z = finite_array(logits, "logits")
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def probability(value):
    p = finite_array(value, "probability", ndim=0)
    if not 0.0 <= float(p) <= 1.0:
        raise InvalidScores("probability must lie in [0, 1]")
    return float(p)


def logit(value):
    p = probability(value)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.log(p) - np.log1p(-p))


def mean_probability(logits):
    return probability(sigmoid(logits).mean())


def validate_readout(cfg, outputs, features):
    """Validate the saved ridge read-out before any video is accepted."""
    try:
        mu, scale, coef, intercept = (
            finite_array(cfg[k], f"readout {k}") for k in ("mean", "scale", "coef", "intercept")
        )
    except (KeyError, TypeError) as exc:
        raise InvalidScores("incomplete calibration readout") from exc
    expected = ((features,), (features,), (outputs, features), (outputs,))
    if tuple(a.shape for a in (mu, scale, coef, intercept)) != expected:
        raise InvalidScores("calibration readout dimensions do not match the detector")
    if (scale <= 0).any():
        raise InvalidScores("calibration scales must be positive")
    return mu, scale, coef, intercept


def readout_shift(features, mu, scale, coef, intercept):
    y = finite_array(features, "features", ndim=2)
    if y.shape[1] != mu.size:
        raise InvalidScores("feature dimensions do not match the calibration readout")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        shift = ((y - mu) / scale) @ coef.T + intercept
    return finite_array(shift, "calibration correction", ndim=2)


def validate_fusion(cfg):
    if not isinstance(cfg, dict):
        raise InvalidScores("fusion must be an object")
    members = cfg.get("members")
    if (not isinstance(members, list) or not members
            or any(not isinstance(m, str) or not m for m in members)
            or len(set(members)) != len(members)):
        raise InvalidScores("fusion members must be unique nonempty names")
    coef = finite_array(cfg.get("coef"), "fusion coefficients", ndim=1)
    if coef.shape != (len(members),):
        raise InvalidScores("one fusion coefficient is required for each member")
    finite_array(cfg.get("intercept"), "fusion intercept", ndim=0)
    detectors = cfg.get("detectors", {})
    if not isinstance(detectors, dict):
        raise InvalidScores("fusion detectors must be an object")
    for member in members:
        if member != "dfd" and not isinstance(detectors.get(member), dict):
            raise InvalidScores(f"missing detector configuration: {member}")
    return cfg


def fusion_logit(cfg, member_logits):
    """Require every configured member; never silently downgrade the ensemble."""
    validate_fusion(cfg)
    missing = set(cfg["members"]) - member_logits.keys()
    if missing:
        raise InvalidScores(f"missing detector scores: {', '.join(sorted(missing))}")
    x = finite_array([member_logits[m] for m in cfg["members"]], "member logits", ndim=1)
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.dot(cfg["coef"], x) + cfg["intercept"]
    return float(finite_array(z, "fusion logit", ndim=0))


def valid_box(box):
    b = np.asarray(box, dtype=float)
    return bool(b.shape == (4,) and np.isfinite(b).all() and b[2] > b[0] and b[3] > b[1])


def track_candidate(candidates, previous):
    """Largest initial face, then nearest face within one previous face width.

    Apply the same displacement gate to the main and secondary tracks. This
    prevents a disappearing main face from jumping to a distant bystander.
    It is a geometric gate, not an identity recognizer.
    """
    indices = [i for i, b in enumerate(candidates) if valid_box(b)]
    if not indices:
        return None
    if previous is None:
        return max(indices, key=lambda i: (candidates[i][2] - candidates[i][0])
                   * (candidates[i][3] - candidates[i][1]))
    if not valid_box(previous):
        return None
    prev = np.asarray(previous, dtype=float)
    centre = (prev[:2] + prev[2:]) / 2
    width = max(prev[2] - prev[0], prev[3] - prev[1])
    distances = {i: np.linalg.norm((np.asarray(candidates[i])[:2] + np.asarray(candidates[i])[2:]) / 2 - centre)
                 for i in indices}
    nearest = min(indices, key=distances.get)
    return nearest if distances[nearest] <= width else None


def _box_width(box):
    return float(max(box[2] - box[0], box[3] - box[1]))


def _extract_track(pool, det_frames):
    boxes, prev = {}, None
    for i in det_frames:
        cand = pool.get(i)
        if not cand:
            continue
        j = track_candidate(cand, prev)
        if j is None:
            continue
        boxes[i] = cand.pop(j)
        prev = boxes[i]
    return boxes


def _covers_frames(boxes, frames, det_every):
    if not boxes:
        return False
    keys = np.asarray(sorted(boxes), dtype=int)
    return not any(np.abs(keys - int(x)).min() > det_every for x in frames)


def _valid_clips_for_track(boxes, candidate_layout, det_every, last_det):
    """Clips inside one geometrically contiguous track; this does not verify identity across scene cuts."""
    if not boxes:
        return []
    keys = sorted(int(k) for k in boxes)
    runs, cur = [], [keys[0]]
    for k in keys[1:]:
        if k - cur[-1] <= 2 * det_every:
            cur.append(k)
        else:
            runs.append(cur)
            cur = [k]
    runs.append(cur)
    valid = []
    for clip in candidate_layout:
        c = np.asarray(clip, dtype=int)
        for run in runs:
            rk = np.asarray(run, dtype=int)
            lo = run[0] - (det_every if run[0] == 0 else 0)
            hi = run[-1] + (det_every if run[-1] >= last_det else 0)
            if c[0] >= lo and c[-1] <= hi and all(np.abs(rk - int(x)).min() <= det_every for x in c):
                valid.append(c)
                break
    return valid


def select_face_tracks(free, det_frames, needed, layout=None, candidate_layout=None,
                       det_every=12, max_faces=2, second_presence=0.8, second_size=0.5):
    """Select tracked faces and (optionally) recover valid clips on edited/cut videos.

    Preserves exact greedy tracking whenever the initial primary track covers `needed`.
    Falls back to multi-track / partial-window recovery only when the greedy pass would fail.
    Returns `(faces, chosen_layout, failure_reason)`; `faces` is empty on failure.
    """
    det_frames = [int(i) for i in det_frames]
    needed_arr = np.asarray(needed, dtype=int)
    if not det_frames:
        return [], layout, "no clear face could be followed through most of the video"

    # 1. Exact original greedy path: zero change on every video that already succeeded.
    pool = {int(i): list(v) for i, v in free.items()}
    first = _extract_track(pool, det_frames)
    if len(first) >= 0.6 * len(det_frames) and _covers_frames(first, needed_arr, det_every):
        faces = [first]
        main_w = float(np.median([_box_width(b) for b in first.values()]))
        for _ in range(max_faces - 1):
            boxes = _extract_track(pool, det_frames)
            if len(boxes) < second_presence * len(det_frames):
                continue
            if float(np.median([_box_width(b) for b in boxes.values()])) < second_size * main_w:
                continue
            if not _covers_frames(boxes, needed_arr, det_every):
                continue
            faces.append(boxes)
        return faces, layout, None

    # 2. Multi-track extraction across all detections (handles transient frame-0 distractors).
    pool2 = {int(i): list(v) for i, v in free.items()}
    tracks = []
    while True:
        boxes = _extract_track(pool2, det_frames)
        if not boxes:
            break
        med_w = float(np.median([_box_width(b) for b in boxes.values()]))
        tracks.append((boxes, med_w))

    full_tracks = [(i, b, w) for i, (b, w) in enumerate(tracks)
                   if len(b) >= 0.6 * len(det_frames) and _covers_frames(b, needed_arr, det_every)]
    if full_tracks:
        idx0, prim, main_w = max(full_tracks, key=lambda t: len(t[1]) * t[2])
        faces = [prim]
        for i, (b, w) in enumerate(tracks):
            if len(faces) >= max_faces:
                break
            if i == idx0 or len(b) < second_presence * len(det_frames) or w < second_size * main_w:
                continue
            if _covers_frames(b, needed_arr, det_every):
                faces.append(b)
        return faces, layout, None

    # 3. Partial-window clip recovery on edited/cut videos (requires >=35% presence and >=1 complete clip).
    if candidate_layout is not None and layout is not None:
        min_det = max(4, int(np.ceil(0.35 * len(det_frames))))
        last_det = det_frames[-1]
        scored = []
        for i, (b, w) in enumerate(tracks):
            if len(b) < min_det:
                continue
            valid = _valid_clips_for_track(b, candidate_layout, det_every, last_det)
            if valid:
                scored.append((len(valid), len(b) * w, i, b, w, valid))
        if scored:
            _, _, idx0, prim, main_w, valid = max(scored, key=lambda t: (t[0], t[1]))
            pick = np.unique(np.linspace(0, len(valid) - 1, min(len(layout), len(valid))).round().astype(int))
            chosen_layout = np.stack([valid[j] for j in pick])
            chosen_needed = np.unique(chosen_layout)
            # Do not silently omit another substantial face/shot just because it
            # needs a different time window. All model faces currently share one
            # layout, so such a video requires separate continuous-shot uploads.
            important = [(i, b, w) for i, (b, w) in enumerate(tracks)
                         if i != idx0 and len(b) >= min_det and w >= second_size * main_w
                         and _valid_clips_for_track(b, candidate_layout, det_every, last_det)]
            if len(important) >= max_faces or any(not _covers_frames(b, chosen_needed, det_every)
                                                  for _, b, _ in important):
                return [], layout, "different face segments need separate checks; upload one continuous shot at a time"
            faces = [prim] + [b for _, b, _ in important]
            selected = {idx0} | {i for i, _, _ in important}
            for i, (b, w) in enumerate(tracks):
                if len(faces) >= max_faces:
                    break
                if i in selected or len(b) < second_presence * len(prim) or w < second_size * main_w:
                    continue
                if _covers_frames(b, chosen_needed, det_every):
                    faces.append(b)
            return faces, chosen_layout, None

    max_len = max((len(b) for b, _ in tracks), default=0)
    reason = ("no clear face could be followed through most of the video"
              if max_len < 0.6 * len(det_frames) else "the main face was lost in part of the clips")
    return [], layout, reason
