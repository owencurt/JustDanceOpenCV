"""Group reference poses into movements and judge each movement once."""
from bisect import bisect_left
import json
import math
from statistics import median

from scoring_engine import tier_of

# Relative bone directions are invariant to the dancer's location and distance.
BONES = ((11, 13), (12, 14), (13, 15), (14, 16), (11, 23), (12, 24),
         (23, 25), (24, 26), (25, 27), (26, 28))
WEIGHTS = (1, 1, 1, 1, .35, .35, .7, .7, .6, .6)
MAX_SCORE = 12000
RATING_THRESHOLDS = {"perfect": 94, "great": 79, "good": 65, "ok": 47}
# Allow extra time to react to the coach, using one offset for the entire move.
EARLY_MS, LATE_MS = 240, 360
STEP_MS = 40
OFFSETS = range(-EARLY_MS, LATE_MS + 1, STEP_MS)
FRAME_TOLERANCE_MS = 220


def directions(points, aspect):
    angles = []
    for a, b in BONES:
        p, q = points.get(str(a)), points.get(str(b))
        if p is None or q is None:
            angles.append(None)
        else:
            angles.append(math.degrees(math.atan2(q[1] - p[1], (q[0] - p[0]) * aspect)))
    return angles


def live_directions(landmarks, aspect):
    # Mirror across the screen AND exchange anatomical sides for a facing coach.
    points = {}
    for i in (*range(11, 17), *range(23, 29)):
        p = landmarks[i]
        if p.visibility >= .4:
            points[str(i + (1 if i % 2 else -1))] = [1 - p.x, p.y]
    return directions(points, aspect)


def delta(a, b):
    return (a - b + 180) % 360 - 180


def distance(a, b):
    errors = [(abs(delta(x, y)), weight) for x, y, weight in zip(a, b, WEIGHTS)
              if x is not None and y is not None]
    if not errors:
        return 0
    return sum(d * w for d, w in errors) / sum(w for _, w in errors)


def sections(samples, bpm, generated):
    """Prefer cuts at local motion minima and keep authored beat grids intact."""
    times = [t for t, _ in samples]
    gaps = [b - a for a, b in zip(times, times[1:])]
    step = min(500, int(median(gaps))) if gaps else 400
    target = 1850
    if bpm:
        beat = 60000 / bpm
        target = max(1, round(target / beat)) * beat

    motion = [0] + [distance(a[1], b[1]) for a, b in zip(samples, samples[1:])]
    boundaries = [i + 1 for i, gap in enumerate(gaps) if gap > (650 if generated else 1250)]
    start = 0
    groups = []
    for stop in [*boundaries, len(samples)]:
        if generated and stop - start < 4:
            start = stop
            continue
        while start < stop:
            first = times[start]
            end = stop
            if times[stop - 1] + step - first > target * 1.5:
                # Avoid splitting a sweeping motion or leaving a tiny final group.
                candidates = [i for i in range(bisect_left(times, first + target * .7, start, stop),
                                                bisect_left(times, first + target * 1.35, start, stop))
                              if times[stop - 1] + step - times[i] >= 800]
                if candidates:
                    end = min(candidates, key=lambda i: abs(times[i] - first - target) / target
                              + (min(motion[i], 40) / 90 if generated else 0))
            last = times[end] if end < stop else times[end - 1] + step
            # Show the most distinctive pose of the move, even when it begins in neutral.
            peak = max(range(start, end), key=lambda i: distance(samples[start][1], samples[i][1]))
            groups.append({"start_ms": first, "end_ms": last, "first": start, "stop": end,
                           "preview": peak, "bonus": False,
                           "energy": sum(motion[start + 1:end]) / max(1, end - start - 1)})
            start = end
    # A few widely spaced, high-motion phrases carry double weight.
    chosen = []
    for g in sorted(groups, key=lambda group: -group["energy"]):
        if len(chosen) >= len(groups) // 12 or g["energy"] < 5:
            break
        if all(abs(g["start_ms"] - t) > 12000 for t in chosen):
            g["bonus"] = True
            chosen.append(g["start_ms"])
    return groups


def read_routine(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    # Keep the last edit at each time (the dense sample chart has duplicate zeroes).
    unique = {int(m["start_ms"]): m for m in data["moves"] if m.get("pose", {}).get("norm_xy")}
    moves = [unique[t] for t in sorted(unique)]
    aspect = data.get("aspect_ratio", 16 / 9)
    samples = [(m["start_ms"], directions(m["pose"]["norm_xy"], aspect)) for m in moves]
    groups = sections(samples, data.get("bpm"), data.get("generated", False))
    if not groups:
        raise ValueError("No continuous dance moves found. Try a clearer view of the dancer.")
    return {**data, "moves": moves, "groups": groups, "aspect_ratio": aspect}, samples


def pose_at(samples, times, ms, *, max_gap=650, edge=250):
    """Interpolate along the short arc, including across the -180/180 seam."""
    i = bisect_left(times, ms)
    if i < len(times) and times[i] == ms:
        return samples[i][1]
    if 0 < i < len(times):
        before, after = samples[i - 1], samples[i]
        gap = after[0] - before[0]
        if gap <= max_gap:
            mix = (ms - before[0]) / gap
            return [a + delta(b, a) * mix if a is not None and b is not None else
                    (a if mix < .5 else b) for a, b in zip(before[1], after[1])]
    # Bridge a brief dropout at either edge, never a long absence.
    if not times:
        return None
    nearest = min((max(0, i - 1), min(len(times) - 1, i)), key=lambda j: abs(times[j] - ms))
    if abs(times[nearest] - ms) <= edge:
        return samples[nearest][1]
    return None


def pose_quality(reference, live):
    if reference is None or live is None:
        return None
    weight = visible = earned = 0
    for a, b, w in zip(reference, live, WEIGHTS):
        if a is None:
            continue
        weight += w
        if b is None:
            continue
        visible += w
        error = max(0, abs(delta(a, b)) - 18)
        earned += w * max(0, 1 - error / 85)
    if not visible:
        return None
    return earned / max(.65 * weight, visible + .25 * (weight - visible))


def match(reference, live):
    """Compare positions and the direction of travel over overlapping 160 ms spans."""
    form = count = travel = followed = 0
    for i, (target, actual) in enumerate(zip(reference, live)):
        quality = pose_quality(target, actual)
        if quality is None:
            continue
        form += quality
        count += 1
        if i < 4 or reference[i - 4] is None or live[i - 4] is None:
            continue
        for a, b, x, y, w in zip(reference[i - 4], target, live[i - 4], actual, WEIGHTS):
            if None in (a, b, x, y):
                continue
            expected = delta(b, a)
            if abs(expected) < 14:
                continue
            # Weight moving limbs over a quiet torso. Opposite motion earns no credit.
            amount = min(80, abs(expected)) * w
            observed = delta(y, x)
            travel += amount
            followed += amount * max(0, min(1, observed / (.65 * expected)))
    if not count:
        return 0
    # Forgive short tracking gaps. Still poses only require form and coverage.
    expected_count = len(reference) - reference.count(None)
    score = form / max(count, .8 * expected_count)
    if travel > 10 * expected_count:
        score *= .38 + .62 * min(1, followed / (.74 * travel))
    return 100 * score


def score_movement(samples, frames, start, end):
    # Use the same time grid at every camera frame rate. Resample once, then
    # slide the whole movement together to allow a consistent reaction delay.
    if len(frames) < 2 or frames[0][0] > end + LATE_MS:
        return 0
    times = [t for t, _ in samples]
    # Old authored charts sometimes have just one observation per beat.
    # Only bridge longer frame gaps when the reference is also that sparse.
    gaps = [b - a for a, b in zip(times, times[1:])]
    max_gap = max(220, min(500, median(gaps) + 10)) if gaps else 220
    reference = [pose_at(samples, times, t, max_gap=max_gap, edge=90)
                 for t in range(start, end, STEP_MS)]
    captured = [t for t, _ in frames]
    live = [pose_at(frames, captured, t, max_gap=max_gap, edge=90)
            for t in range(start - EARLY_MS, end + LATE_MS, STEP_MS)]
    best = 0
    for i, offset in enumerate(OFFSETS):
        score = match(reference, live[i:i + len(reference)])
        timing_penalty = max(0, abs(offset) - 120) * .02
        best = max(best, score - timing_penalty)
    return 100 if best >= 99.9 else best


class RoutineScorer:
    def __init__(self, routine, samples, guide=None):
        self.groups = routine["groups"]
        self.samples = samples
        # Keep authored group boundaries and bonuses, but follow the more detailed
        # choreography between beats when it belongs to the same recording.
        if guide:
            data, dense = guide
            if (routine.get("media_path") and data.get("media_path") == routine["media_path"]
                    and len(dense) > len(samples) and dense[0][0] <= samples[0][0]
                    and dense[-1][0] >= samples[-1][0]):
                self.samples = dense
        self.times = [t for t, _ in self.samples]
        self.weight = sum(1 + g["bonus"] for g in self.groups)
        self.reset()

    def reset(self):
        self.index = 0
        self.frames = []
        self.earned = 0
        self.points = self.streak = self.best_streak = self.hits = self.perfect = 0
        self.feedback = None
        self.form = None
        self.last_seen = None

    def update(self, ms, live=None, finish=False):
        if self.feedback and ms >= self.feedback["show_until_ms"]:
            self.feedback = None
        if self.index == len(self.groups):
            self.form = None
            return
        if live is not None and ms >= self.groups[self.index]["start_ms"] - EARLY_MS - FRAME_TOLERANCE_MS:
            self.frames.append((ms, live))
        # This responsive meter is provisional. Only complete moves award points.
        target_ms = ms - 160
        quality = pose_quality(pose_at(self.samples, self.times, target_ms), live)
        if quality is not None and target_ms >= self.groups[self.index]["start_ms"]:
            mix = 1 if self.form is None else 1 - math.exp(-(ms - self.last_seen) / 140)
            self.form = quality if self.form is None else self.form + mix * (quality - self.form)
            self.last_seen = ms
        elif self.last_seen is None or ms - self.last_seen > 220:
            self.form = None
        while self.index < len(self.groups):
            group = self.groups[self.index]
            if ms < group["end_ms"] + 180 and not finish:
                break
            if finish and ms < group["start_ms"]:
                break
            start, end = group["start_ms"], group["end_ms"]
            first = max(0, bisect_left(self.times, start) - 1)
            stop = bisect_left(self.times, end) + 1
            score = score_movement(self.samples[first:stop], self.frames, start, end)
            tier = tier_of(score, RATING_THRESHOLDS)
            hit = tier != "miss"
            self.streak = self.streak + 1 if hit else 0
            self.best_streak = max(self.best_streak, self.streak)
            self.hits += hit
            self.perfect += tier == "perfect"
            old = self.points
            if hit:
                self.earned += score * (1 + group["bonus"])
                self.points = round(self.earned * MAX_SCORE / (100 * self.weight))
            if ms - group["end_ms"] < 1100:
                self.feedback = {"tier": tier, "bonus": group["bonus"], "move_score": self.points - old,
                                 "show_until_ms": ms + 950}
            self.index += 1
            cutoff = group["end_ms"] - EARLY_MS - FRAME_TOLERANCE_MS
            self.frames = [(t, a) for t, a in self.frames if t >= cutoff]

    def summary(self):
        return {"total_points": self.points, "streak": self.streak, "best_streak": self.best_streak,
                "hits": self.hits, "perfect": self.perfect, "feedback": self.feedback,
                "form": round(100 * self.form) if self.form is not None else None}
