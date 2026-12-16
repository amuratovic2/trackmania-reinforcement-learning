"""Choose virtual checkpoint positions from prepared track geometry."""
import numpy as np

from map_processing.prepared_route import route_legs


MIN_SPACING = 200.0
CANDIDATE_STEP = 5.0
TURN_WINDOW = 10.0
CURVE_CLEARANCE = 35.0
JUMP_CLEARANCE = 20.0
CROSS_SECTION_SEAM_TOLERANCE = 0.05


def find_virtual_checkpoints(root, *, by_leg=False):
    legs, rejected = [], {}
    route_offset = 0.0
    for points, _, jump_indices in route_legs(root):
        accepted = []
        distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        length = distance[-1]
        if length >= 2 * MIN_SPACING:
            jump_spans = [(distance[i], distance[i + 1])
                          for i in jump_indices]
            select_on_leg(points, distance, jump_spans, route_offset, accepted, rejected)
        route_offset += length
        legs.append(accepted)
    return (legs if by_leg else [gate for leg in legs for gate in leg]), rejected


def select_on_leg(points, distance, jump_spans, route_offset, accepted, rejected):
    length = distance[-1]
    samples = np.arange(0.0, length, CANDIDATE_STEP)

    def point_at(values):
        return np.stack([np.interp(values, distance, axis) for axis in points.T], axis=-1)

    before = point_at(samples) - point_at(samples - TURN_WINDOW)
    after = point_at(samples + TURN_WINDOW) - point_at(samples)
    headings_before = np.arctan2(before[:, 2], before[:, 0])
    headings_after = np.arctan2(after[:, 2], after[:, 0])
    turn = np.abs(np.rad2deg(np.arctan2(
        np.sin(headings_after - headings_before), np.cos(headings_after - headings_before)
    )))
    pitch_before = np.arctan2(before[:, 1], np.hypot(before[:, 0], before[:, 2]))
    pitch_after = np.arctan2(after[:, 1], np.hypot(after[:, 0], after[:, 2]))
    pitch_change = np.abs(np.rad2deg(pitch_after - pitch_before))

    last = 0.0
    for s in samples[(samples >= MIN_SPACING) & (samples <= length - MIN_SPACING)]:
        if s - last < MIN_SPACING:
            reason = "Spacing Below 200 m"
        elif any(takeoff - JUMP_CLEARANCE <= s <= landing + JUMP_CLEARANCE
                 for takeoff, landing in jump_spans):
            reason = "Near a Jump"
        elif np.any((np.abs(samples - s) <= 20.0) & ((turn > 18.0) | (pitch_change > 10.0))):
            reason = "Unstable Heading or Grade"
        elif np.any((samples > s + 20.0) & (samples <= s + CURVE_CLEARANCE) & (turn > 23.0)):
            reason = "Sharp Turn Ahead"
        else:
            direction = point_at(s + TURN_WINDOW) - point_at(s - TURN_WINDOW)
            accepted.append((route_offset + s, point_at(s), direction))
            last = s
            continue
        rejected.setdefault(reason, []).append(point_at(s))


def gate_edges(root, gates):
    """Intersect each timing plane with the nearby drivable surface."""
    if not any(gates):
        return [[] for _ in gates]
    with np.load(root / "geometry_enriched.npz") as mesh:
        triangles = mesh["triangles"][mesh["drivable_candidate"]]
    return [[road_cross_section(triangles, gate[:5]) for gate in leg] for leg in gates]


def road_cross_section(triangles, gate):
    x, y, z, dx, dz = gate
    relative = triangles - (x, y, z)
    forward = relative[..., 0] * dx + relative[..., 2] * dz
    intersects = (forward.min(axis=1) <= 0) & (forward.max(axis=1) >= 0)
    points = relative[intersects]
    forward = forward[intersects]
    intervals = []
    for triangle, distances in zip(points, forward):
        hits = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            a, b = distances[i], distances[j]
            if abs(a) < 1e-7:
                hits.append(triangle[i])
            if a * b < 0:
                hits.append(triangle[i] + a / (a - b) * (triangle[j] - triangle[i]))
        if len(hits) < 2 or min(abs(point[1]) for point in hits) > 5:
            continue
        offsets = [point[2] * dx - point[0] * dz for point in hits]
        intervals.append((min(offsets), max(offsets)))

    spans = []
    for left, right in sorted(intervals):
        # Adjacent road pieces can have centimetre-wide seams at the plane.
        if spans and left <= spans[-1][1] + CROSS_SECTION_SEAM_TOLERANCE:
            spans[-1] = (spans[-1][0], max(right, spans[-1][1]))
        else:
            spans.append((left, right))
    if not spans:
        raise ValueError(f"No drivable surface intersects timing gate at {(x, y, z)}")
    return min(spans, key=lambda span: max(span[0], -span[1], 0))
