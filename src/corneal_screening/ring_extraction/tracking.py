"""Centre-independent assembly of ridge chains into ring tracks.

No ring centre, circle, ellipse or ring count is assumed while extracting.
Chains are linked end-to-end only when the gap is consistent with the local
curvature of both ends, does not cross another ridge, and is not ambiguous
between two candidates. A gap that is bridged is recorded as an *inferred*
link; it is never used as a measurement. Ends that could not be linked
because two candidates were similarly plausible are reported as ambiguous.

A pattern "core" (weighted median of per-ring curvature centres) is computed
only after extraction, to order rings and to report angular coverage. It
never constrains the ring shapes. Ordered indices do not establish physical
Placido ring identity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .ridge import RidgeChain


@dataclass(frozen=True)
class TrackingParameters:
    """Engineering settings, expressed relative to the measured ring period."""

    max_gap_periods: float = 3.5
    max_lateral_fraction: float = 0.35
    max_link_angle_deg: float = 50.0
    ambiguity_margin: float = 0.25
    min_ring_length_periods: float = 2.0
    min_pattern_chains: int = 3
    min_pattern_length_periods: float = 12.0
    spacing_search_px: float = 30.0
    min_spacing_px: float = 2.0
    max_neighbour_angle_deg: float = 35.0


@dataclass
class Link:
    """An inferred bridge between two observed segments (not a measurement)."""

    start_xy: tuple[float, float]
    end_xy: tuple[float, float]
    gap_px: float
    lateral_px: float
    cost: float
    # Optional display path of the bridge (v2.1 polar association follows the
    # ring's interpolated radius between the two ends). Never a measurement.
    path_xy: np.ndarray | None = None


@dataclass
class RingTrack:
    ordered_index: int
    segments: list[np.ndarray]  # observed subpixel points, in path order
    segment_probability: list[np.ndarray]
    segment_uncertainty: list[np.ndarray]
    links: list[Link]
    closed: bool
    mean_distance_from_core_px: float | None = None
    angular_coverage_fraction: float | None = None
    local_spacing_px: list[float] = field(default_factory=list)
    # How the segments were associated into this track: "local_linking"
    # (v2.0 centre-free end linking), "polar_ordered" (v2.1 ordered ray
    # association) or "local_arc" (v2.1 arc kept from local linking only).
    association: str = "local_linking"
    # Per observed point, the evidence that located it (v2.1): 0 = network
    # ridge probability, 1 = intensity ridge of the photograph only. Empty
    # when every point is from the network (v2.0).
    segment_sources: list[np.ndarray] = field(default_factory=list)

    @property
    def visible_length_px(self) -> float:
        return float(
            sum(
                np.sum(np.hypot(*np.diff(s, axis=0).T))
                for s in self.segments
                if len(s) > 1
            )
        )

    @property
    def inferred_length_px(self) -> float:
        return float(sum(link.gap_px for link in self.links))

    @property
    def all_points(self) -> np.ndarray:
        return np.vstack(self.segments) if self.segments else np.zeros((0, 2))

    @property
    def mean_probability(self) -> float:
        values = np.concatenate(self.segment_probability) if self.segments else []
        return float(np.mean(values)) if len(values) else 0.0

    @property
    def mean_uncertainty(self) -> float:
        values = np.concatenate(self.segment_uncertainty) if self.segments else []
        return float(np.mean(values)) if len(values) else 0.0


@dataclass
class RingExtraction:
    pattern_found: bool
    rings: list[RingTrack]
    rejected_chains: list[np.ndarray]
    ambiguous_ends_xy: list[tuple[float, float]]
    rejected_links: list[Link]
    core_xy: tuple[float, float] | None
    period_px: float | None
    pattern_bbox_xyxy: tuple[float, float, float, float] | None
    failure_reason: str | None = None
    diagnostics: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# geometry helpers


def _end_state(points: np.ndarray, at_tail: bool, span_px: float = 8.0):
    """Position, outward unit tangent and signed curvature at a chain end."""

    pts = points if at_tail else points[::-1]
    steps = np.hypot(*np.diff(pts, axis=0).T)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    arc = arc[-1] - arc  # distance back from the end
    end = pts[-1]
    near = np.flatnonzero(arc <= span_px)
    first = pts[near[0]] if len(near) else pts[0]
    tangent = end - first
    norm = np.linalg.norm(tangent)
    tangent = tangent / norm if norm > 1e-9 else np.array([1.0, 0.0])
    curvature = 0.0
    if len(near) >= 5:
        middle = pts[near[len(near) // 2]]
        curvature = _three_point_curvature(first, middle, end)
    return end, tangent, curvature


def _three_point_curvature(a, b, c) -> float:
    ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
    cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    denominator = ab * bc * ca
    return float(2.0 * cross / denominator) if denominator > 1e-9 else 0.0


def _predict(end, tangent, curvature, distance):
    left = np.array([-tangent[1], tangent[0]])
    if abs(curvature) < 1e-6:
        return end + tangent * distance
    angle = curvature * distance
    return (
        end
        + tangent * (np.sin(angle) / curvature)
        + left * ((1 - np.cos(angle)) / curvature)
    )


def _segments_cross(p1, p2, q1, q2) -> bool:
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    return (
        orient(p1, p2, q1) * orient(p1, p2, q2) < 0
        and orient(q1, q2, p1) * orient(q1, q2, p2) < 0
    )


def _fit_circle(points: np.ndarray):
    """Algebraic circle fit, used only to order rings after extraction."""

    if len(points) < 5:
        return None
    x, y = points[:, 0], points[:, 1]
    design = np.stack([x, y, np.ones_like(x)], axis=1)
    target = x * x + y * y
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    cx, cy = solution[0] / 2, solution[1] / 2
    radius_sq = solution[2] + cx * cx + cy * cy
    if not np.isfinite(radius_sq) or radius_sq <= 0:
        return None
    return float(cx), float(cy), float(np.sqrt(radius_sq))


# ---------------------------------------------------------------------------
# spacing and neighbour graph


def _label_image(chains: list[RidgeChain], shape) -> np.ndarray:
    labels = np.zeros(shape, np.int32)
    for index, chain in enumerate(chains):
        pts = np.round(chain.points_xy).astype(int)
        ok = (
            (pts[:, 0] >= 0)
            & (pts[:, 0] < shape[1])
            & (pts[:, 1] >= 0)
            & (pts[:, 1] < shape[0])
        )
        labels[pts[ok, 1], pts[ok, 0]] = index + 1
    # Close 8-connected diagonal gaps so rays cannot slip between pixels.
    dilated = cv2.dilate(labels.astype(np.float32), np.ones((2, 2), np.uint8))
    return np.where(labels > 0, labels, dilated.astype(np.int32))


def _neighbour_hits(
    chains: list[RidgeChain], labels: np.ndarray, search_px: float, stride: int = 3
):
    """For sampled chain points, the nearest other chain along each normal.

    Returns rows (chain_index, neighbour_index, distance, sample_index, side,
    parallelism), where parallelism is |cos| of the angle between the two
    chains' tangents at the probe and at the hit.
    """

    rows = []
    steps = np.arange(1.0, search_px, 0.5)
    tangents = [_tangents(chain.points_xy) for chain in chains]
    for index, chain in enumerate(chains):
        pts = chain.points_xy
        if len(pts) < 3:
            continue
        sample = np.arange(1, len(pts) - 1, stride)
        tangent = tangents[index][sample]
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        for side in (-1.0, 1.0):
            probe = (
                pts[sample][:, None, :]
                + side * normal[:, None, :] * steps[None, :, None]
            )
            px = np.round(probe[..., 0]).astype(int)
            py = np.round(probe[..., 1]).astype(int)
            inside = (
                (px >= 0) & (px < labels.shape[1]) & (py >= 0) & (py < labels.shape[0])
            )
            hit = np.zeros(px.shape, np.int32)
            hit[inside] = labels[py[inside], px[inside]]
            other = (hit > 0) & (hit != index + 1)
            # Ignore the chain itself right next to the start point.
            first = np.where(other.any(axis=1), other.argmax(axis=1), -1)
            for row, column in enumerate(first):
                if column < 0:
                    continue
                other_index = int(hit[row, column]) - 1
                other_points = chains[other_index].points_xy
                nearest = int(
                    np.argmin(np.sum((other_points - probe[row, column]) ** 2, axis=1))
                )
                parallelism = abs(
                    float(np.dot(tangent[row], tangents[other_index][nearest]))
                )
                rows.append(
                    (
                        index,
                        other_index,
                        float(steps[column]),
                        int(sample[row]),
                        side,
                        parallelism,
                    )
                )
    if not rows:
        return np.zeros((0, 6))
    return np.array(rows, dtype=np.float64)


def _tangents(points: np.ndarray, span: int = 3) -> np.ndarray:
    """Unit tangents from points ``span`` steps ahead and behind."""

    if len(points) < 2:
        return np.tile([1.0, 0.0], (len(points), 1))
    span = min(span, len(points) - 1)
    index = np.arange(len(points))
    ahead = points[np.minimum(index + span, len(points) - 1)]
    behind = points[np.maximum(index - span, 0)]
    tangent = ahead - behind
    return tangent / (np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9)


def _select_pattern(chains, hits, params: TrackingParameters, period: float):
    """Largest group of mutually parallel chains with ring-like spacing."""

    count = len(chains)
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if len(hits):
        pairs: dict[tuple[int, int], int] = {}
        for chain_index, other, distance, *_ in hits:
            if distance <= 2.0 * period:
                key = (int(min(chain_index, other)), int(max(chain_index, other)))
                pairs[key] = pairs.get(key, 0) + 1
        for (a, b), support in pairs.items():
            samples = min(len(chains[a].points_xy), len(chains[b].points_xy)) / 3
            if support >= max(3, 0.25 * samples):
                parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for index in range(count):
        groups.setdefault(root(index), []).append(index)
    curved = [_curved_length(chain, period) for chain in chains]
    best, best_score = None, 0.0
    ring_like = []
    for members in groups.values():
        concentration = _curvature_concentration([chains[i] for i in members], period)
        regularity = _spacing_regularity(hits, members)
        if concentration >= 0.5 and regularity >= 0.5:
            ring_like.append(members)
        length = sum(chains[i].length_px for i in members)
        if length < params.min_pattern_length_periods * period:
            continue
        probability = np.mean(np.concatenate([chains[i].probability for i in members]))
        score = sum(curved[i] for i in members) * probability * concentration
        score *= regularity**2
        if score > best_score:
            best, best_score = members, score
    if best is None:
        return []
    best = _absorb_nested_groups(chains, best, ring_like, period)
    length = sum(chains[i].length_px for i in best)
    if (
        len(best) < params.min_pattern_chains
        or length < params.min_pattern_length_periods * period
    ):
        return []
    return sorted(best)


def _absorb_nested_groups(chains, best, ring_like, period: float) -> list[int]:
    """Add ring-like groups that nest around the selected pattern's core.

    A band of missing, glared or merged ridges can split one reflection into
    separate neighbour groups (no chain on one side finds a partner on the
    other within the probe range). A group that is itself ring-like (nested,
    regularly spaced) and whose arcs bend around the selected group's core,
    with radii no larger than 1.5 times the selected group's largest arc, is
    part of the same pattern. The radius bound keeps eyelid margins, whose
    large arcs can also centre near the eye, out.
    """

    arcs = _judged_arcs([chains[i] for i in best], period)
    if len(arcs) < 2:
        return best
    core, largest = _arc_core(arcs), float(arcs[:, 2].max())
    merged = list(best)
    for members in ring_like:
        if members is best:
            continue
        others = _judged_arcs([chains[i] for i in members], period)
        if (
            len(others) >= 2
            and others[:, 2].max() <= 1.5 * largest
            and _nested_fraction(others, core, period) >= 0.5
        ):
            merged.extend(members)
    return merged


def _net_turning_rad(points: np.ndarray, step_px: float) -> float:
    """Absolute net rotation of the tangent from one end of a chain to the other.

    Wiggles cancel; a steadily bending arc accumulates its full turn.
    """

    if len(points) < 3:
        return 0.0
    steps = np.hypot(*np.diff(points, axis=0).T)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    if arc[-1] < 2 * step_px:
        return 0.0
    samples = np.arange(0.0, arc[-1] + 1e-9, step_px)
    x = np.interp(samples, arc, points[:, 0])
    y = np.interp(samples, arc, points[:, 1])
    angles = np.arctan2(np.diff(y), np.diff(x))
    return float(abs(np.angle(np.exp(1j * np.diff(angles))).sum()))


def _curved_length(chain: RidgeChain, period: float) -> float:
    """Chain length weighted by how much it bends (saturating at 60 degrees).

    Placido reflections are long ridges that keep turning in one direction,
    whatever their shape; hairs, lashes and skin folds are short and nearly
    straight or wiggly. No radius, ring count or circularity is assumed.
    """

    turning = _net_turning_rad(chain.points_xy, max(2.0, 0.5 * period))
    return chain.length_px * min(1.0, turning / (np.pi / 3)) ** 2


def _spacing_regularity(hits: np.ndarray, members: list[int]) -> float:
    """Fraction of neighbour distances consistent with a local period.

    A Placido reflection is periodic *locally*: the distance from a ring to
    the next is similar along that ring, although the period changes slowly
    across the pattern (ring spacing varies from centre to periphery and with
    distortion). A chain's local period is the smaller of the median
    distances to its neighbours on either side (the other side may be two
    periods away where a ridge is missing). A distance is consistent when it
    is within 30% of that period or of twice it. Hair and skin texture give
    irregular distances along a chain.
    """

    inside = hits[np.isin(hits[:, 0], members) & np.isin(hits[:, 1], members)]
    if len(inside) < 10:
        return 0.1
    group_period = float(np.median(inside[:, 2]))
    consistent = 0
    for index in np.unique(inside[:, 0]):
        own = inside[inside[:, 0] == index]
        side_periods = [
            float(np.median(own[own[:, 4] == side, 2]))
            for side in (-1.0, 1.0)
            if np.count_nonzero(own[:, 4] == side) >= 3
        ]
        period = min(side_periods) if side_periods else group_period
        ratio = own[:, 2] / period
        consistent += int(
            np.sum((np.abs(ratio - 1.0) <= 0.3) | (np.abs(ratio - 2.0) <= 0.3))
        )
    return consistent / len(inside)


def _judged_arcs(group: list[RidgeChain], period: float):
    """Curvature centre, radius and length of each chain long and bent enough.

    Chains too short or too flat for a reliable centre (an arc subtending less
    than ~0.5 rad) are left out.
    """

    rows = []
    for chain in group:
        if chain.length_px < 3 * period:
            continue
        fit = _fit_circle(chain.points_xy)
        if fit is None or fit[2] > 2.0 * chain.length_px:
            continue
        rows.append((fit[0], fit[1], fit[2], chain.length_px))
    return np.array(rows, dtype=np.float64).reshape(-1, 4)


def _arc_core(arcs: np.ndarray) -> np.ndarray:
    """Length-weighted median of the arcs' curvature centres."""

    repeats = np.ceil(arcs[:, 3]).astype(int)
    return np.array([np.median(np.repeat(arcs[:, k], repeats)) for k in (0, 1)])


def _nested_fraction(arcs: np.ndarray, core: np.ndarray, period: float) -> float:
    """Length fraction of arcs whose centre is near ``core`` for their radius."""

    close = np.hypot(*(arcs[:, :2] - core).T) <= 0.5 * arcs[:, 2] + period
    return float(arcs[close, 3].sum() / arcs[:, 3].sum())


def _curvature_concentration(group: list[RidgeChain], period: float) -> float:
    """Fraction of a group's judgeable arcs that bend around one shared region.

    Placido rings, even when distorted or decentred, are nested: each arc's
    curvature centre lies near the pattern interior, close relative to that
    arc's own radius. Curved hairs and skin folds have curvature centres that
    are scattered relative to their radii. Each chain is judged against its own
    radius, so the test needs no ring count, radius or circularity. Chains too
    short or too flat for a reliable centre are not judged either way (the
    bending-length term of the score already discounts straight chains); a
    group with fewer than two judgeable arcs gets the floor value.
    """

    arcs = _judged_arcs(group, period)
    if len(arcs) < 2:
        return 0.05
    return max(0.05, _nested_fraction(arcs, _arc_core(arcs), period))


# ---------------------------------------------------------------------------
# linking


def _link_candidates(chains, members, labels, local_spacing, params, period):
    ends = []
    for index in members:
        pts = chains[index].points_xy
        if len(pts) < 2:
            continue
        for at_tail in (False, True):
            position, tangent, curvature = _end_state(pts, at_tail)
            ends.append((index, at_tail, position, tangent, curvature))
    candidates = []
    for a in range(len(ends)):
        ia, ta_tail, pa, ta, ka = ends[a]
        spacing = local_spacing.get(ia, period)
        max_gap = params.max_gap_periods * spacing
        for b in range(a + 1, len(ends)):
            ib, tb_tail, pb, tb, kb = ends[b]
            if ia == ib and (len(chains[ia].points_xy) < 20):
                continue
            gap = pb - pa
            distance = float(np.linalg.norm(gap))
            if distance > max_gap or distance < 1e-6:
                continue
            if np.dot(gap, ta) <= 0 or np.dot(-gap, tb) <= 0:
                continue
            cos = float(np.dot(ta, -tb))
            if cos < np.cos(np.radians(params.max_link_angle_deg)):
                continue
            lateral = 0.5 * (
                np.linalg.norm(pb - _predict(pa, ta, ka, distance))
                + np.linalg.norm(pa - _predict(pb, tb, kb, distance))
            )
            spacing_ab = min(spacing, local_spacing.get(ib, period))
            if lateral > params.max_lateral_fraction * spacing_ab + 0.5:
                continue
            # The bridge must not pass over another chain's ridge.
            samples = np.linspace(0.15, 0.85, max(3, int(distance)))
            probe = pa[None, :] + samples[:, None] * gap[None, :]
            px = np.round(probe[:, 0]).astype(int)
            py = np.round(probe[:, 1]).astype(int)
            ok = (px >= 0) & (px < labels.shape[1]) & (py >= 0) & (py < labels.shape[0])
            crossed = labels[py[ok], px[ok]]
            if np.any((crossed > 0) & (crossed != ia + 1) & (crossed != ib + 1)):
                continue
            cost = lateral / spacing_ab + 0.5 * (1 - cos) + 0.15 * distance / spacing_ab
            candidates.append((cost, a, b, distance, lateral))
    return ends, candidates


def _choose_links(ends, candidates, params):
    """Mutual-best links; ends with two near-equal options stay unlinked."""

    options: dict[int, list[tuple[float, int]]] = {}
    for cost, a, b, _, _ in candidates:
        options.setdefault(a, []).append((cost, b))
        options.setdefault(b, []).append((cost, a))
    ambiguous = set()
    best = {}
    for end, choices in options.items():
        choices.sort()
        best[end] = choices[0][1]
        if len(choices) > 1:
            other_chain = ends[choices[1][1]][0] != ends[choices[0][1]][0]
            if other_chain and choices[1][0] - choices[0][0] < params.ambiguity_margin:
                ambiguous.add(end)
    chosen, rejected = [], []
    for cost, a, b, distance, lateral in sorted(candidates):
        link = (cost, a, b, distance, lateral)
        if best.get(a) == b and best.get(b) == a:
            if a in ambiguous or b in ambiguous:
                rejected.append(link)
            else:
                chosen.append(link)
    return chosen, rejected, ambiguous


def _assemble(chains, members, ends, chosen):
    """Walk chains joined by links into ordered rings."""

    end_partner: dict[tuple[int, bool], tuple[int, bool, tuple]] = {}
    for cost, a, b, distance, lateral in chosen:
        ia, ta_tail, pa, _, _ = ends[a]
        ib, tb_tail, pb, _, _ = ends[b]
        link = Link(
            tuple(map(float, pa)), tuple(map(float, pb)), distance, lateral, cost
        )
        end_partner[(ia, ta_tail)] = (ib, tb_tail, link)
        end_partner[(ib, tb_tail)] = (ia, ta_tail, link)
    used: set[int] = set()
    rings = []
    for start in members:
        if start in used:
            continue
        # Walk backwards to an open end (or detect a loop).
        current, entered_at_tail = start, True
        seen = {start}
        while True:
            partner = end_partner.get((current, not entered_at_tail))
            if partner is None:
                break
            nxt, nxt_tail, _ = partner
            if nxt in seen:
                break
            seen.add(nxt)
            current, entered_at_tail = nxt, not nxt_tail
        # ``current`` traversed from its (not entered_at_tail) end forwards.
        segments, probs, uncs, links = [], [], [], []
        closed = False
        chain, forward = current, entered_at_tail
        visited = []
        while True:
            visited.append(chain)
            used.add(chain)
            pts = chains[chain].points_xy
            prob, unc = chains[chain].probability, chains[chain].uncertainty
            if not forward:
                pts, prob, unc = pts[::-1], prob[::-1], unc[::-1]
            segments.append(pts)
            probs.append(prob)
            uncs.append(unc)
            exit_tail = forward
            partner = end_partner.get((chain, exit_tail))
            if partner is None:
                break
            nxt, nxt_tail, link = partner
            if nxt in visited:
                closed = nxt == visited[0]
                if closed:
                    links.append(link)
                break
            links.append(link)
            chain, forward = nxt, not nxt_tail
        rings.append((segments, probs, uncs, links, closed))
    return rings


def _remove_crossing_links(rings, rejected_links):
    """Inferred bridges of different rings must not cross; drop the costlier."""

    flat = [
        (r, k, link) for r, ring in enumerate(rings) for k, link in enumerate(ring[3])
    ]
    drop = set()
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            ri, ki, li = flat[i]
            rj, kj, lj = flat[j]
            if ri == rj:
                continue
            if _segments_cross(li.start_xy, li.end_xy, lj.start_xy, lj.end_xy):
                drop.add((ri, ki) if li.cost >= lj.cost else (rj, kj))
    if not drop:
        return rings
    rebuilt = []
    for r, (segments, probs, uncs, links, closed) in enumerate(rings):
        if not any((r, k) in drop for k in range(len(links))):
            rebuilt.append((segments, probs, uncs, links, closed))
            continue
        # Split the ring at dropped links; a closed ring opens.
        pieces, current = [], ([segments[0]], [probs[0]], [uncs[0]], [])
        for k, link in enumerate(links):
            nxt = k + 1
            if (r, k) in drop:
                rejected_links.append(link)
                pieces.append(current)
                if nxt < len(segments):
                    current = ([segments[nxt]], [probs[nxt]], [uncs[nxt]], [])
                else:
                    current = None
            elif nxt < len(segments):
                current[0].append(segments[nxt])
                current[1].append(probs[nxt])
                current[2].append(uncs[nxt])
                current[3].append(link)
        if current is not None:
            pieces.append(current)
        rebuilt.extend((*piece, False) for piece in pieces)
    return rebuilt


# ---------------------------------------------------------------------------
# public entry point


def assemble_rings(
    chains: list[RidgeChain],
    image_shape: tuple[int, int],
    params: TrackingParameters | None = None,
) -> RingExtraction:
    params = params or TrackingParameters()
    if not chains:
        return RingExtraction(False, [], [], [], [], None, None, None, "NO_RIDGES")
    labels = _label_image(chains, image_shape)
    hits = _neighbour_hits(chains, labels, params.spacing_search_px)
    # Neighbouring rings run side by side: a probe that lands on a chain
    # crossing at an angle (a lash over the pattern) is not a neighbour.
    plausible = (
        hits[
            (hits[:, 2] >= params.min_spacing_px)
            & (hits[:, 5] >= np.cos(np.radians(params.max_neighbour_angle_deg)))
        ]
        if len(hits)
        else hits
    )
    if not len(plausible):
        return RingExtraction(
            False,
            [],
            [c.points_xy for c in chains],
            [],
            [],
            None,
            None,
            None,
            "NO_PARALLEL_RIDGES",
        )
    period = float(np.median(plausible[:, 2]))
    members = _select_pattern(chains, plausible, params, period)
    member_set = set(members)
    outside = [c.points_xy for i, c in enumerate(chains) if i not in member_set]
    if not members:
        return RingExtraction(
            False, [], outside, [], [], None, period, None, "PATTERN_NOT_FOUND"
        )
    in_pattern = plausible[
        np.isin(plausible[:, 0], members) & np.isin(plausible[:, 1], members)
    ]
    period = float(np.median(in_pattern[:, 2])) if len(in_pattern) else period
    local_spacing = {}
    for index in members:
        own = in_pattern[in_pattern[:, 0] == index, 2] if len(in_pattern) else []
        own = [d for d in own if d <= 2.0 * period]
        local_spacing[index] = float(np.median(own)) if len(own) >= 3 else period
    member_labels = np.where(np.isin(labels - 1, members), labels, 0)
    ends, candidates = _link_candidates(
        chains, members, member_labels, local_spacing, params, period
    )
    chosen, refused, ambiguous = _choose_links(ends, candidates, params)
    raw_rings = _assemble(chains, members, ends, chosen)
    rejected_links: list[Link] = []
    raw_rings = _remove_crossing_links(raw_rings, rejected_links)
    minimum = params.min_ring_length_periods * period
    rings: list[RingTrack] = []
    rejected = list(outside)
    for segments, probs, uncs, links, closed in raw_rings:
        track = RingTrack(0, segments, probs, uncs, links, closed)
        if track.visible_length_px < minimum:
            rejected.extend(segments)
            continue
        rings.append(track)
    if not rings:
        return RingExtraction(
            False, [], rejected, [], [], None, period, None, "NO_RING_TRACKS"
        )
    core = _pattern_core(rings)
    _order_and_measure(rings, core, labels, period)
    points = np.vstack([ring.all_points for ring in rings])
    bbox = tuple(float(v) for v in (*points.min(axis=0), *points.max(axis=0)))
    ambiguous_xy = [tuple(map(float, ends[e][2])) for e in sorted(ambiguous)]
    for cost, a, b, distance, lateral in refused:
        rejected_links.append(
            Link(
                tuple(map(float, ends[a][2])),
                tuple(map(float, ends[b][2])),
                distance,
                lateral,
                cost,
            )
        )
    return RingExtraction(
        True,
        rings,
        rejected,
        ambiguous_xy,
        rejected_links,
        core,
        period,
        bbox,
        None,
        {
            "chain_count": len(chains),
            "pattern_chain_count": len(members),
            "link_candidates": len(candidates),
            "links_accepted": len(chosen),
            "ambiguous_ends": len(ambiguous),
        },
    )


def _pattern_core(rings: list[RingTrack]) -> tuple[float, float] | None:
    centres, weights = [], []
    for ring in rings:
        fit = _fit_circle(ring.all_points)
        if fit is None:
            continue
        extent = np.ptp(ring.all_points, axis=0).max()
        # Nearly straight fragments give unstable centres.
        if fit[2] > 4 * max(extent, 1.0):
            continue
        centres.append(fit[:2])
        weights.append(ring.visible_length_px)
    if not centres:
        return None
    centres = np.array(centres)
    weights = np.array(weights)

    def weighted_median(values):
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order])
        return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])

    return weighted_median(centres[:, 0]), weighted_median(centres[:, 1])


def _order_and_measure(rings, core, labels, period):
    if core is not None:
        for ring in rings:
            pts = ring.all_points
            offsets = pts - np.array(core)
            ring.mean_distance_from_core_px = float(np.mean(np.hypot(*offsets.T)))
            angles = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0])) % 360
            ring.angular_coverage_fraction = float(
                len(np.unique(np.floor(angles).astype(int))) / 360.0
            )
        rings.sort(key=lambda ring: ring.mean_distance_from_core_px)
    else:
        rings.sort(key=lambda ring: -ring.visible_length_px)
    for number, ring in enumerate(rings, 1):
        ring.ordered_index = number
    # Local spacing to the next outer ring, measured along each point's normal.
    ring_labels = np.zeros(labels.shape, np.int32)
    for ring in rings:
        pts = np.round(ring.all_points).astype(int)
        ok = (
            (pts[:, 0] >= 0)
            & (pts[:, 0] < labels.shape[1])
            & (pts[:, 1] >= 0)
            & (pts[:, 1] < labels.shape[0])
        )
        ring_labels[pts[ok, 1], pts[ok, 0]] = ring.ordered_index
    ring_labels = np.where(
        ring_labels > 0,
        ring_labels,
        cv2.dilate(ring_labels.astype(np.float32), np.ones((2, 2), np.uint8)).astype(
            np.int32
        ),
    )
    steps = np.arange(1.0, 2.5 * period, 0.25)
    for ring in rings:
        spacing = []
        for pts in ring.segments:
            if len(pts) < 3:
                continue
            index = np.arange(1, len(pts) - 1, 2)
            tangent = pts[index + 1] - pts[index - 1]
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
            normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
            if core is not None:
                outward = np.sign(
                    np.sum((pts[index] - np.array(core)) * normal, axis=1)
                )
                normal *= np.where(outward == 0, 1, outward)[:, None]
            probe = pts[index][:, None, :] + normal[:, None, :] * steps[None, :, None]
            px = np.round(probe[..., 0]).astype(int)
            py = np.round(probe[..., 1]).astype(int)
            ok = (px >= 0) & (px < labels.shape[1]) & (py >= 0) & (py < labels.shape[0])
            hit = np.zeros(px.shape, np.int32)
            hit[ok] = ring_labels[py[ok], px[ok]]
            target = hit == ring.ordered_index + 1
            first = np.where(target.any(axis=1), target.argmax(axis=1), -1)
            # Only accept if no other ring is met first (no skipping a ring).
            other = (
                (hit > 0)
                & (hit != ring.ordered_index)
                & (hit != ring.ordered_index + 1)
            )
            first_other = np.where(other.any(axis=1), other.argmax(axis=1), 10**9)
            valid = (first >= 0) & (first < first_other)
            spacing.extend(steps[first[valid]].tolist())
        ring.local_spacing_px = spacing
