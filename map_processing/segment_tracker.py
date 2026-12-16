import json
from pathlib import Path
from collections import deque

from shapely import prepare, intersects_xy
from shapely.geometry import shape


HIGH_FLIGHT_CLEARANCE = 50.0
NORMAL_CLEARANCE = 30.0
MAX_RECOVERY_LINKS = 5


class SegmentTracker:

    def __init__(
        self,
        track_directory,
        forward_depth=5,
        backward_depth=5
    ):
        root = Path(track_directory)

        data = json.loads(
            (root / "segment_graph.json").read_text()
        )

        self.segments = sorted(
            data["segments"],
            key=lambda s: s["id"]
        )

        self.start_segment = data["start_segment"]
        jump_links = set(map(tuple, data.get("jump_links", ())))

        self.forward_depth = forward_depth
        self.backward_depth = backward_depth

        self.polygons = []
        self.bounds = []
        self.y_bounds = []
        self.forward = []
        self.backward = []

        for segment in self.segments:
            polygon = shape(segment["geometry"])

            prepare(polygon)

            self.polygons.append(polygon)
            self.bounds.append(tuple(segment["bounds"]))

            self.y_bounds.append((
                segment["y_min"] - 3.0,
                segment["y_max"] + NORMAL_CLEARANCE
            ))

            self.forward.append(tuple(segment["next"]))
            self.backward.append(tuple(segment["previous"]))

        # A side segment on the launch rim can lead to the same landing.
        # That shortcut does not make the high-flight route a genuine fork.
        self.flight_forward = [
            tuple(target for target in successors
                  if (source, target) not in jump_links
                  or not any((other, target) in jump_links for other in successors))
            for source, successors in enumerate(self.forward)
        ]
        self.reset()

    def reset(self, segment_id=None):
        self.current_segment = (
            self.start_segment
            if segment_id is None
            else segment_id
        )

        self.localized = False
        self.missed_updates = 0
        self.last_checks = 0

    def contains(self, segment_id, x, y, z, *, extra_height=0.0):
        self.last_checks += 1

        min_x, min_z, max_x, max_z = (
            self.bounds[segment_id]
        )

        if not (
            min_x <= x <= max_x
            and min_z <= z <= max_z
        ):
            return False

        min_y, max_y = self.y_bounds[segment_id]

        if not min_y <= y <= max_y + extra_height:
            return False

        return bool(intersects_xy(
            self.polygons[segment_id], x, z
        ))

    def search(self, origin, x, y, z, links, max_depth):
        if max_depth <= 0:
            return None

        visited = {origin}
        queue = deque([(origin, 0)])

        while queue:
            segment_id, depth = queue.popleft()

            for candidate in links[segment_id]:
                if candidate in visited:
                    continue

                visited.add(candidate)

                if self.contains(candidate, x, y, z):
                    return candidate

                if depth + 1 < max_depth:
                    queue.append((candidate, depth + 1))

        return None

    def search_high_flight(self, origin, x, y, z, max_depth):
        extra_height = HIGH_FLIGHT_CLEARANCE - NORMAL_CLEARANCE
        candidate = origin
        visited = set()
        for _ in range(max_depth + 1):
            if candidate in visited:
                break
            visited.add(candidate)
            if self.contains(candidate, x, y, z, extra_height=extra_height):
                return candidate
            successors = self.flight_forward[candidate]
            if len(successors) != 1:
                # At height, a footprint alone cannot identify which branch the car takes.
                break
            candidate = successors[0]
        return None

    def record_match(self, candidate):
        self.localized = candidate is not None
        if self.localized:
            self.current_segment = candidate
            self.missed_updates = 0
        else:
            self.missed_updates = min(self.missed_updates + 1, MAX_RECOVERY_LINKS)
        return candidate

    def update(self, position, *, airborne=False):
        x, y, z = position

        self.last_checks = 0
        origin = self.current_segment
        forward_depth = self.forward_depth
        if forward_depth > 0:
            forward_depth += self.missed_updates

        if airborne and y > self.y_bounds[origin][1]:
            candidate = self.search_high_flight(origin, x, y, z, forward_depth)
            return self.record_match(candidate)

        # Fast path: still inside the same segment.
        if self.contains(origin, x, y, z):
            return self.record_match(origin)

        # Search forward first.
        candidate = self.search(
            origin, x, y, z,
            self.forward,
            forward_depth
        )

        # Search backward if necessary.
        if candidate is None:
            candidate = self.search(
                origin, x, y, z,
                self.backward,
                self.backward_depth
            )

        return self.record_match(candidate)
