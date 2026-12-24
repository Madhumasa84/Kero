"""Order-preserving association of ray observations into ring tracks (v2.1).

The input is, for every ray about a reference point, the sorted subpixel
radii of ridge maxima. Rings do not cross, so along each ray their radial
order is fixed; associating observations ray by ray is an order-preserving
partial matching, solved exactly by dynamic programming (as in v1.5.0).

Differences from the v1.5.0 tracker, each addressing a measured failure:

* **Local step limit.** v1.5.0 allows one global radial step (a fraction of
  the median spacing). Elliptical, eccentric and distorted patterns have
  radial spacing that varies around the ring, so where rings are close the
  global limit lets a track jump to the neighbour. Here every track's limit
  is a fraction of the spacing between the candidates around its own
  prediction on that ray.
* **Slope-aware prediction.** The expected radius follows the track's own
  recent radial slope (eccentric rings change radius steadily with angle);
  across a gap, the motion of the nearest neighbouring tracks is used when
  they stayed visible (as in v1.5.0).
* **Global fragment merging.** Track fragments (including across the 0/360
  seam) are joined by a cost-ordered greedy graph merge: angularly disjoint,
  radially continuous after extrapolation over the gap, and keeping radial
  order with every other track. A merge never creates an observation.
* **Step splitting.** Any remaining step larger than the local limit,
  including across gaps and the seam, splits the track, so a track never
  carries two rings.

Missing angles stay missing (NaN). Nothing here fits a circle or ellipse or
assumes a ring count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_SKIP_COST = 0.8


@dataclass(frozen=True)
class AssociationParameters:
    # Gaps the ray-by-ray matching may continue a track across. Longer gaps
    # are bridged only by the global fragment merge, which checks radial
    # order against every other track and rejects ambiguous choices.
    max_dp_gap_samples: int = 6
    max_gap_samples: int = 45
    step_spacing_fraction: float = 0.4
    # A merge is ambiguous when another option is within this cost margin.
    merge_ambiguity_margin: float = 0.5
    # Without a ring observed continuously across the gap, fragments are
    # merged by extrapolation only across gaps up to this many samples.
    unreferenced_gap_samples: int = 12
    slope_window: int = 6
    min_observations: int = 12
    # Largest change of ridge direction (relative to the local polar frame)
    # between consecutive observations of one track.
    max_orientation_change_deg: float = 25.0


def _match(
    predicted: np.ndarray,
    limits: np.ndarray,
    candidates: np.ndarray,
    allowed: np.ndarray | None = None,
):
    """Minimum-cost order-preserving partial matching (vectorised DP rows).

    cost[i, j] = min(cost[i-1, j] + skip, cost[i, j-1] + skip,
                     cost[i-1, j-1] + 0.5 * |d| / limit)
    The left-move recurrence is a running minimum, so each row is vectorised.
    """

    rows, columns = len(predicted), len(candidates)
    if not rows or not columns:
        return []
    difference = np.abs(predicted[:, None] - candidates[None, :])
    feasible = difference <= limits[:, None]
    if allowed is not None:
        feasible &= allowed
    match_cost = np.where(feasible, 0.5 * difference / limits[:, None], np.inf)
    cost = np.empty((rows + 1, columns + 1))
    move = np.zeros((rows + 1, columns + 1), np.int8)  # 0 diag, 1 up, 2 left
    index = np.arange(columns + 1)
    cost[0] = _SKIP_COST * index
    move[0, 1:] = 2
    for i in range(1, rows + 1):
        up = cost[i - 1] + _SKIP_COST
        diagonal = np.full(columns + 1, np.inf)
        diagonal[1:] = cost[i - 1, :-1] + match_cost[i - 1]
        source = np.minimum(up, diagonal)
        source_move = np.where(diagonal < up, 0, 1)
        shifted = source - _SKIP_COST * index
        running = np.minimum.accumulate(shifted)
        cost[i] = running + _SKIP_COST * index
        from_left = running < shifted
        move[i] = np.where(from_left, 2, source_move)
    matches = []
    i, j = rows, columns
    while i > 0 or j > 0:
        step = move[i, j] if i > 0 else 2
        if step == 0:
            matches.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return matches[::-1]


def _local_spacing(candidates: np.ndarray, radius: float, fallback: float) -> float:
    if len(candidates) < 2:
        return fallback
    k = int(np.argmin(np.abs(candidates - radius)))
    gaps = []
    if k > 0:
        gaps.append(candidates[k] - candidates[k - 1])
    if k + 1 < len(candidates):
        gaps.append(candidates[k + 1] - candidates[k])
    return float(np.clip(min(gaps), 0.25 * fallback, 2.0 * fallback))


def _slope(radii: np.ndarray, last: int, window: int) -> float:
    lo = max(0, last - window)
    idx = np.flatnonzero(~np.isnan(radii[lo : last + 1])) + lo
    if len(idx) < 3:
        return 0.0
    return float(np.polyfit(idx, radii[idx], 1)[0])


def _angle_difference_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Difference of undirected line angles (degrees, result in [0, 90])."""

    d = np.abs((np.asarray(a) - np.asarray(b) + 90.0) % 180.0 - 90.0)
    return d


def associate(
    candidates: list[np.ndarray],
    period: float,
    params: AssociationParameters,
    orientations: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Tracks as a (T, A) array of radii, NaN where a ring was not observed.

    ``orientations`` (optional) gives, per candidate, the ridge direction
    relative to the local polar frame in degrees (0 = perpendicular to the
    ray, as for a ring centred on the reference). A track continues only onto
    a candidate whose direction differs from the track's last observed one by
    at most ``max_orientation_change_deg``, so a different ridge crossing the
    rings (lash, distractor, hair) cannot carry a track to another ring.
    """

    count = len(candidates)
    tracks: list[np.ndarray] = []
    last_index: list[int] = []
    last_phi: list[float] = []
    for a in range(count):
        row = np.asarray(candidates[a], float)
        phi_row = (
            np.asarray(orientations[a], float)
            if orientations is not None
            else np.zeros(len(row))
        )
        active = [
            t
            for t in range(len(tracks))
            if a - last_index[t] - 1 <= params.max_dp_gap_samples
        ]
        predicted, limits = [], []
        for t in active:
            radii, last = tracks[t], last_index[t]
            gap = a - last
            estimate = radii[last] + _slope(radii, last, params.slope_window) * gap
            if gap > 1:
                # Motion of neighbours seen on both sides of this track's gap.
                shifts = [
                    tracks[o][a - 1] - tracks[o][last]
                    for o in active
                    if o != t
                    and last_index[o] == a - 1
                    and not np.isnan(tracks[o][last])
                ]
                if shifts:
                    ref = sorted(
                        (abs(tracks[o][last] - radii[last]), o)
                        for o in active
                        if o != t
                        and last_index[o] == a - 1
                        and not np.isnan(tracks[o][last])
                    )[:2]
                    estimate = radii[last] + float(
                        np.mean([tracks[o][a - 1] - tracks[o][last] for _, o in ref])
                    )
            predicted.append(estimate)
            limits.append(
                params.step_spacing_fraction * _local_spacing(row, estimate, period)
            )
        order = np.argsort(predicted) if active else np.array([], int)
        allowed = None
        if orientations is not None and active:
            track_phi = np.array([last_phi[active[int(k)]] for k in order])
            allowed = (
                _angle_difference_deg(track_phi[:, None], phi_row[None, :])
                <= params.max_orientation_change_deg
            )
        matches = _match(
            np.asarray(predicted, float)[order],
            np.asarray(limits, float)[order],
            row,
            allowed,
        )
        matched = set()
        for i, j in matches:
            t = active[int(order[i])]
            tracks[t][a] = row[j]
            last_index[t] = a
            last_phi[t] = float(phi_row[j])
            matched.add(j)
        for j, radius in enumerate(row):
            if j not in matched:
                radii = np.full(count, np.nan)
                radii[a] = radius
                tracks.append(radii)
                last_index.append(a)
                last_phi.append(float(phi_row[j]))
    if not tracks:
        return np.zeros((0, count))
    array = np.array(tracks)
    array = merge_fragments(array, candidates, period, params)
    array = split_steps(array, candidates, period, params)
    keep = np.count_nonzero(~np.isnan(array), axis=1) >= params.min_observations
    return array[keep]


def order_consistent(candidate: np.ndarray, others: np.ndarray) -> bool:
    """True when ``candidate`` stays on one radial side of every other track."""

    if not len(others):
        return True
    shared = ~np.isnan(candidate)[None, :] & ~np.isnan(others)
    below = shared & (candidate[None, :] < others)
    above = shared & (candidate[None, :] > others)
    return not np.any(below.any(axis=1) & above.any(axis=1))


def _ends(radii: np.ndarray):
    """First and last observed index of a track, circularly (largest gap cut)."""

    idx = np.flatnonzero(~np.isnan(radii))
    if len(idx) == len(radii):
        return None
    count = len(radii)
    gaps = np.diff(np.append(idx, idx[0] + count))
    widest = int(np.argmax(gaps))
    last = int(idx[widest])
    first = int(idx[(widest + 1) % len(idx)])
    return first, last


def _end_extrapolation(radii: np.ndarray, end: int, direction: int, window: int):
    count = len(radii)
    picks = [(end - direction * k) % count for k in range(window + 1)]
    values = [(k, radii[p]) for k, p in enumerate(picks) if not np.isnan(radii[p])]
    if len(values) < 3:
        return radii[end], 0.0
    k, r = np.array(values).T
    return radii[end], -float(np.polyfit(k, r, 1)[0])  # slope per sample outward


def _gap_reference(
    tracks: np.ndarray, track: int, last: int, first: int, period: float
) -> float | None:
    """Median relative radial change, across a gap, of continuous neighbours.

    Neighbours are tracks observed at every sample from ``last`` to ``first``
    (circularly) within three periods of ``track``'s radius at ``last``. None
    when there is no such track or the neighbours disagree.
    """

    count = tracks.shape[1]
    span = np.arange(last, last + ((first - last) % count) + 1) % count
    continuous = np.flatnonzero(~np.isnan(tracks[:, span]).any(axis=1))
    continuous = continuous[continuous != track]
    radius = tracks[track, last]
    near = continuous[np.abs(tracks[continuous, last] - radius) <= 3 * period]
    if not len(near):
        return None
    change = (tracks[near, first] - tracks[near, last]) / tracks[near, last]
    if (change.max() - change.min()) * radius > 0.5 * period:
        return None
    return float(np.median(change))


def merge_fragments(
    tracks: np.ndarray,
    candidates: list[np.ndarray],
    period: float,
    params: AssociationParameters,
) -> np.ndarray:
    """Greedy cost-ordered merge of angularly disjoint, continuous fragments."""

    count = tracks.shape[1]
    alive = list(range(len(tracks)))
    tracks = tracks.copy()
    changed = True
    while changed:
        changed = False
        options = []
        # Open tracks (a full circle has no ends) and their end states.
        ended = [(t, _ends(tracks[t])) for t in alive]
        ended = [(t, e) for t, e in ended if e is not None]
        if not ended:
            break
        index = np.array([t for t, _ in ended])
        first = np.array([e[0] for _, e in ended])
        last = np.array([e[1] for _, e in ended])
        tail = [
            _end_extrapolation(tracks[t], end, 1, params.slope_window)
            for t, end in zip(index, last, strict=True)
        ]
        head = [
            _end_extrapolation(tracks[t], end, -1, params.slope_window)
            for t, end in zip(index, first, strict=True)
        ]
        r_end, slope_end = np.array(tail).T
        r_start, slope_start = np.array(head).T
        tail_spacing = np.array(
            [
                _local_spacing(np.asarray(candidates[end], float), r, period)
                for end, r in zip(last, r_end, strict=True)
            ]
        )
        head_spacing = np.array(
            [
                _local_spacing(np.asarray(candidates[end], float), r, period)
                for end, r in zip(first, r_start, strict=True)
            ]
        )
        # Every pair (tail of row, head of column) at once; only the few
        # pairs passing the gap, overlap and continuity tests are examined
        # one by one below.
        gap = (first[None, :] - last[:, None]) % count
        error = 0.5 * (
            np.abs(r_end[:, None] + slope_end[:, None] * gap - r_start[None, :])
            + np.abs(r_start[None, :] - slope_start[None, :] * gap - r_end[:, None])
        )
        limit = params.step_spacing_fraction * np.minimum(
            tail_spacing[:, None], head_spacing[None, :]
        )
        observed = (~np.isnan(tracks[index])).astype(np.float32)
        possible = (
            (gap > 0)
            & (gap - 1 <= params.max_gap_samples)
            & (error <= limit)
            & (observed @ observed.T == 0)
        )
        np.fill_diagonal(possible, False)
        for i, j in np.argwhere(possible):
            a, b = int(index[i]), int(index[j])
            pair_error, pair_limit = float(error[i, j]), float(limit[i, j])
            pair_gap = int(gap[i, j])
            reference = _gap_reference(tracks, a, int(last[i]), int(first[j]), period)
            if reference is not None:
                # Rings observed continuously across the gap give the
                # radial change to expect.
                deviation = (
                    abs((r_start[j] - r_end[i]) / r_end[i] - reference) * r_end[i]
                )
                if deviation > pair_limit:
                    continue
                pair_error = max(pair_error, float(deviation))
            elif pair_gap > params.unreferenced_gap_samples:
                # Linear extrapolation over a long gap with no reference
                # ring cannot separate neighbouring rings: ambiguous.
                continue
            cost = pair_error / pair_limit + pair_gap / max(params.max_gap_samples, 1)
            options.append((cost, a, b))
        best_for_tail: dict[int, list[float]] = {}
        best_for_head: dict[int, list[float]] = {}
        for cost, a, b in options:
            best_for_tail.setdefault(a, []).append(cost)
            best_for_head.setdefault(b, []).append(cost)

        def ambiguous(costs: list[float], cost: float) -> bool:
            others = sorted(costs)
            others.remove(cost)
            return bool(others) and others[0] - cost < params.merge_ambiguity_margin

        used_heads, used_tails = set(), set()
        for cost, a, b in sorted(options):
            if a in used_tails or b in used_heads or a not in alive or b not in alive:
                continue
            if ambiguous(best_for_tail[a], cost) or ambiguous(best_for_head[b], cost):
                continue
            merged = np.where(np.isnan(tracks[a]), tracks[b], tracks[a])
            others = tracks[[k for k in alive if k not in (a, b)]]
            if not order_consistent(merged, others.reshape(-1, count)):
                continue
            tracks[a] = merged
            alive.remove(b)
            used_tails.add(a)
            used_heads.add(b)
            changed = True
    return tracks[alive]


def split_steps(
    tracks: np.ndarray,
    candidates: list[np.ndarray],
    period: float,
    params: AssociationParameters,
) -> np.ndarray:
    """Split tracks at observed-to-observed steps larger than the local limit.

    Steps across gaps (and across the seam) are judged after the slope
    extrapolation, so a track that comes back on a neighbouring ring after an
    occlusion is cut there rather than carrying two rings.
    """

    count = tracks.shape[1]
    out = []
    for radii in tracks:
        idx = np.flatnonzero(~np.isnan(radii))
        if len(idx) < 2:
            out.append(radii)
            continue
        cuts = []
        pairs = list(zip(idx[:-1], idx[1:], strict=True))
        full_circle = (idx[0] + count - idx[-1]) - 1 <= params.max_gap_samples
        if full_circle:
            pairs.append((idx[-1], idx[0]))
        for before, after in pairs:
            gap = (after - before) % count
            r_before, slope = _end_extrapolation(radii, before, 1, params.slope_window)
            expected = r_before + slope * gap
            spacing = _local_spacing(
                np.asarray(candidates[after], float), radii[after], period
            )
            if abs(radii[after] - expected) > params.step_spacing_fraction * spacing:
                cuts.append(after)
        out.extend(cut_track(radii, cuts, params.max_gap_samples))
    return np.array(out).reshape(-1, count)


def cut_track(radii: np.ndarray, cuts, max_gap_samples: int) -> list[np.ndarray]:
    """Split a circular track so that each index in ``cuts`` starts a new piece.

    A track whose first and last observations are within ``max_gap_samples``
    across the seam is treated as circular, so a single cut only opens it.
    """

    count = len(radii)
    idx = np.flatnonzero(~np.isnan(radii))
    cuts = sorted(set(int(c) for c in cuts))
    if not cuts or len(idx) < 2:
        return [radii]
    circular = (idx[0] + count - idx[-1]) - 1 <= max_gap_samples
    boundaries = cuts if circular else sorted(set(cuts) | {int(idx[0])})
    pieces = []
    for k, start in enumerate(boundaries):
        stop = boundaries[(k + 1) % len(boundaries)]
        piece = np.full(count, np.nan)
        position = start
        while True:
            piece[position] = radii[position]
            position = (position + 1) % count
            if position == stop or (not circular and position == idx[0]):
                break
        pieces.append(piece)
    return pieces


def drift_outliers(
    tracks: np.ndarray,
    period: float,
    windows: tuple[int, ...] = (3, 10),
    max_drift_periods: float = 0.5,
    reach_periods: float = 3.0,
) -> np.ndarray:
    """Observations that drift radially relative to the neighbouring rings.

    Neighbouring Placido rings run locally parallel: over a short arc the
    relative radial change ``(r(a + w) - r(a - w)) / r(a)`` is about the same
    for rings a few periods apart (exactly so for any family of scaled
    curves, e.g. concentric ellipses). For each window ``w`` and angle, a
    track is compared with the other tracks observed there within
    ``reach_periods`` periods (up to two on each side). When at least two of
    them agree with each other (spread within the limit) and the track's
    change differs from their median by more than ``max_drift_periods``
    periods, the observation is an outlier: typically a track following a
    crossing structure (lash, distractor) or drifting across dense, blurred
    rings. Without agreeing neighbours no decision is made.
    """

    count = tracks.shape[1]
    limit = max_drift_periods * period
    reach = reach_periods * period
    outliers = np.zeros(tracks.shape, bool)
    for window in windows:
        with np.errstate(invalid="ignore", divide="ignore"):
            relative = (
                np.roll(tracks, -window, axis=1) - np.roll(tracks, window, axis=1)
            ) / tracks
        for a in range(count):
            column, rel = tracks[:, a], relative[:, a]
            rows = np.flatnonzero(~np.isnan(column) & ~np.isnan(rel))
            if len(rows) < 3:
                continue
            rows = rows[np.argsort(column[rows])]
            r, d = column[rows], rel[rows]
            for k in range(len(rows)):
                inner = [
                    j for j in range(k - 1, max(-1, k - 3), -1) if r[k] - r[j] <= reach
                ]
                outer = [
                    j
                    for j in range(k + 1, min(len(rows), k + 3))
                    if r[j] - r[k] <= reach
                ]
                neighbours = d[inner + outer]
                if len(neighbours) < 2:
                    continue
                scale = r[k]
                if (neighbours.max() - neighbours.min()) * scale > limit:
                    continue
                if abs(d[k] - np.median(neighbours)) * scale > limit:
                    outliers[rows[k], a] = True
    return outliers


def remove_and_cut(
    tracks: np.ndarray, remove: np.ndarray, max_gap_samples: int
) -> np.ndarray:
    """Remove observations and cut each track where a removed run was."""

    count = tracks.shape[1]
    out: list[np.ndarray] = []
    for row, gone in zip(tracks, remove, strict=True):
        if not gone.any():
            out.append(row)
            continue
        kept = np.where(gone, np.nan, row)
        cuts = []
        for a in np.flatnonzero(gone):
            nxt = (a + 1) % count
            if not gone[nxt]:
                cuts.append(nxt)
        # A cut index must be an observation: move each to the next observed.
        observed = np.flatnonzero(~np.isnan(kept))
        if not len(observed):
            continue
        starts = []
        for c in cuts:
            later = observed[observed >= c]
            starts.append(int(later[0] if len(later) else observed[0]))
        out.extend(cut_track(kept, starts, max_gap_samples))
    return np.array(out).reshape(-1, count)


def gap_cuts(
    tracks: np.ndarray,
    period: float,
    max_drift_periods: float = 0.5,
    reach_periods: float = 3.0,
    min_gap: int = 2,
) -> tuple[np.ndarray, int]:
    """Cut tracks whose association across a gap disagrees with neighbours.

    For each gap (at least ``min_gap`` missing samples) between consecutive
    observations of a track, the tracks observed *continuously* from one end
    of the gap to the other within ``reach_periods`` periods are reference
    rings. When they agree with each other, and the track's relative radial
    change across the gap differs from theirs by more than
    ``max_drift_periods`` periods, the two sides are not one ring: the track
    is cut there. Without such a reference the association is kept.
    """

    count = tracks.shape[1]
    limit = max_drift_periods * period
    reach = reach_periods * period
    observed = ~np.isnan(tracks)
    out: list[np.ndarray] = []
    cuts_made = 0
    for t, row in enumerate(tracks):
        idx = np.flatnonzero(observed[t])
        if len(idx) < 2:
            out.append(row)
            continue
        pairs = list(zip(idx[:-1], idx[1:], strict=True))
        pairs.append((idx[-1], idx[0] + count))
        cuts = []
        for before, after in pairs:
            gap = after - before - 1
            if gap < min_gap or gap >= count - 1:
                continue
            span = np.arange(before, after + 1) % count
            a0, a1 = before % count, after % count
            continuous = np.flatnonzero(observed[:, span].all(axis=1))
            continuous = continuous[continuous != t]
            near = continuous[np.abs(tracks[continuous, a0] - row[a0]) <= reach]
            if not len(near):
                continue
            reference = (tracks[near, a1] - tracks[near, a0]) / tracks[near, a0]
            if (reference.max() - reference.min()) * row[a0] > limit:
                continue
            change = (row[a1] - row[a0]) / row[a0]
            if abs(change - np.median(reference)) * row[a0] > limit:
                cuts.append(int(a1))
        cuts_made += len(cuts)
        out.extend(cut_track(row, cuts, count) if cuts else [row])
    return np.array(out).reshape(-1, count), cuts_made


# ---------------------------------------------------------------------------
# ring-level consolidation


def _ordered_outward(tracks: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``rows`` from the innermost outward, compared at shared samples."""

    sub = tracks[rows]
    medians = np.nanmedian(sub, axis=1)
    rank = np.zeros(len(rows), int)
    for i in range(len(rows)):
        diff = sub[i][None, :] - sub
        shared = np.count_nonzero(~np.isnan(diff), axis=1)
        outside = np.count_nonzero(diff > 0, axis=1) * 2 > shared
        outside = np.where(shared > 0, outside, medians[i] > medians)
        rank[i] = int(np.count_nonzero(outside))
    return rows[np.argsort(rank, kind="stable")]


def ring_positions(
    tracks: np.ndarray,
    anchors: np.ndarray,
    reach: float = 1.5,
    min_fraction: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where every track lies among the ``anchors``, in anchor-index units.

    ``anchors`` are rows of ``tracks`` ordered from the innermost outward. At
    each sample a track's radius is placed between the nearest anchors
    observed on that ray (linear in index, so an anchor missing there is
    interpolated across), or up to ``reach`` anchor spacings beyond the
    outermost or innermost of them. The position of a track is the median
    over its samples. Returned with it: the local anchor spacing (px per
    index) and the spread of the per-sample positions (half the 10th to 90th
    percentile range, px). Tracks placed on fewer than ``min_fraction`` of their
    samples get NaN. Nothing is fitted: positions only compare measured radii
    on the same ray.
    """

    anchor_radii = tracks[anchors]
    count_anchors, count = anchor_radii.shape
    position = np.full(len(tracks), np.nan)
    scale = np.full(len(tracks), np.nan)
    spread = np.full(len(tracks), np.nan)
    position[anchors] = np.arange(count_anchors)
    spread[anchors] = 0.0
    seen = ~np.isnan(anchor_radii)
    index = np.arange(count_anchors)[:, None]
    columns = np.arange(count)
    is_anchor = np.zeros(len(tracks), bool)
    is_anchor[anchors] = True

    def nearest(mask: np.ndarray, from_end: bool) -> np.ndarray:
        if from_end:
            found = count_anchors - 1 - np.argmax(mask[::-1], axis=0)
        else:
            found = np.argmax(mask, axis=0)
        return np.where(mask.any(axis=0), found, -1)

    def radius(k: np.ndarray) -> np.ndarray:
        return np.where(k >= 0, anchor_radii[np.clip(k, 0, None), columns], np.nan)

    for t in np.flatnonzero(~is_anchor):
        row = tracks[t]
        observed = int(np.count_nonzero(~np.isnan(row)))
        if not observed:
            continue
        inner = seen & (anchor_radii < row[None, :])
        outer = seen & (anchor_radii > row[None, :])
        i1 = nearest(inner, True)
        o1 = nearest(outer, False)
        i2 = nearest(inner & (index < i1[None, :]), True)
        o2 = nearest(outer & (index > o1[None, :]), False)
        ri1, ro1, ri2, ro2 = radius(i1), radius(o1), radius(i2), radius(o2)
        with np.errstate(invalid="ignore", divide="ignore"):
            step_between = (ro1 - ri1) / (o1 - i1)
            step_beyond = (ri1 - ri2) / (i1 - i2)
            step_inside = (ro2 - ro1) / (o2 - o1)
            p_between = i1 + (row - ri1) / step_between
            p_beyond = i1 + (row - ri1) / step_beyond
            p_inside = o1 - (ro1 - row) / step_inside
        between = (i1 >= 0) & (o1 >= 0)
        beyond = (i1 >= 0) & (o1 < 0) & (i2 >= 0) & (p_beyond - i1 <= reach)
        inside = (o1 >= 0) & (i1 < 0) & (o2 >= 0) & (o1 - p_inside <= reach)
        p = np.where(
            between,
            p_between,
            np.where(beyond, p_beyond, np.where(inside, p_inside, np.nan)),
        )
        step = np.where(
            between,
            step_between,
            np.where(beyond, step_beyond, np.where(inside, step_inside, np.nan)),
        )
        valid = np.isfinite(p) & np.isfinite(step)
        if np.count_nonzero(valid) < max(5, min_fraction * observed):
            continue
        position[t] = float(np.median(p[valid]))
        scale[t] = float(np.median(step[valid]))
        low, high = np.percentile(p[valid], [10, 90])
        spread[t] = float(0.5 * (high - low) * scale[t])
    return position, scale, spread


def group_ring_fragments(
    tracks: np.ndarray,
    period: float,
    *,
    anchor_coverage: float = 0.6,
    tolerance_periods: float = 0.3,
    max_spread_periods: float = 0.3,
    reach: float = 1.5,
) -> list[list[int]]:
    """Rows of ``tracks`` that are arcs of the same ring, as index groups.

    The ray-by-ray association and the fragment merge join observations
    across gaps of limited width. An occluder wider than that (a lid, a band
    of lashes, a washed-out sector) leaves one ring as several tracks. Rings
    run locally parallel, so arcs of one ring keep the same place between
    the neighbouring rings: tracks observed on at least ``anchor_coverage``
    of the rays are anchors, every other track is positioned among them
    (``ring_positions``), and angularly disjoint tracks whose positions agree
    within ``tolerance_periods`` periods are one ring. A track that does not
    run parallel to the anchors (position spread above the tolerance) is
    left alone. Grouped rings that reach the anchor coverage become anchors
    in turn, so the grouping proceeds outward one ring spacing at a time.
    Grouping joins tracks; it never creates an observation.
    """

    tracks = tracks.copy()
    groups = [[i] for i in range(len(tracks))]
    alive = list(range(len(tracks)))
    limit = tolerance_periods * period
    while True:
        rows = tracks[alive]
        observed = ~np.isnan(rows)
        anchors = np.flatnonzero(observed.mean(axis=1) >= anchor_coverage)
        if len(anchors) < 2:
            break
        anchors = _ordered_outward(rows, anchors)
        position, scale, spread = ring_positions(rows, anchors, reach)
        usable = np.flatnonzero(
            np.isfinite(position) & (spread <= max_spread_periods * period)
        )
        order = usable[np.argsort(position[usable], kind="stable")]
        merged: list[tuple[int, int]] = []
        taken: set[int] = set()
        for a, b in zip(order[:-1], order[1:], strict=True):
            if a in taken or b in taken:
                continue
            steps = [v for v in (scale[a], scale[b]) if np.isfinite(v)]
            if not steps:
                continue  # two anchors
            step = float(np.mean(steps))
            if abs(position[b] - position[a]) * step > limit:
                continue
            if np.any(observed[a] & observed[b]):
                continue
            joined = np.where(observed[a], rows[a], rows[b])
            others = np.delete(rows, [a, b], axis=0)
            if not order_consistent(joined, others):
                continue
            merged.append((int(a), int(b)))
            taken.update((int(a), int(b)))
        if not merged:
            break
        removed = []
        for a, b in merged:
            keep, drop = alive[a], alive[b]
            tracks[keep] = np.where(np.isnan(tracks[keep]), tracks[drop], tracks[keep])
            groups[keep] = groups[keep] + groups[drop]
            removed.append(drop)
        alive = [t for t in alive if t not in removed]
    return [groups[t] for t in alive]


def isolated_tracks(
    tracks: np.ndarray,
    period: float,
    *,
    ring_coverage: float = 0.45,
    min_rings: int = 3,
    max_gap_periods: float = 4.0,
) -> np.ndarray:
    """Short tracks radially detached from the ring pattern (boolean mask).

    Tracks observed on at least ``ring_coverage`` of the rays are the
    pattern. A shorter track belongs to it when, on the rays they share, it
    lies inside the pattern's outer envelope or within ``max_gap_periods``
    periods beyond it; tracks accepted this way extend the envelope. A short
    track measured to lie further out (a lid margin, skin texture, a second
    reflection) is isolated. Tracks sharing no ray with the pattern cannot be
    judged and are kept, as is everything when fewer than ``min_rings``
    tracks reach ``ring_coverage`` (one or two long tracks may themselves be
    a lid margin, and are no reference for what belongs to the pattern).
    """

    observed = ~np.isnan(tracks)
    supported = observed.mean(axis=1) >= ring_coverage
    judged = np.zeros(len(tracks), bool)
    if np.count_nonzero(supported) < min_rings:
        return judged
    changed = True
    while changed:
        changed = False
        envelope = np.fmax.reduce(tracks[supported], axis=0)
        for t in np.flatnonzero(~supported):
            gap = tracks[t] - envelope
            valid = ~np.isnan(gap)
            if not valid.any():
                continue
            judged[t] = True
            if np.median(gap[valid]) <= max_gap_periods * period:
                supported[t] = True
                changed = True
    return judged & ~supported
