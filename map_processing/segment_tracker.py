import json
from pathlib import Path
from collections import deque

from shapely import prepare, intersects_xy
from shapely.geometry import shape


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

        self.forward_depth = forward_depth
        self.backward_depth = backward_depth

        self.polygons = []
        self.bounds = []
        self.forward = []
        self.backward = []

        for segment in self.segments:
            polygon = shape(segment["geometry"])

            prepare(polygon)

            self.polygons.append(polygon)
            self.bounds.append(tuple(segment["bounds"]))

            self.forward.append(tuple(segment["next"]))
            self.backward.append(tuple(segment["previous"]))

        self.reset()

    def reset(self, segment_id=None):
        self.current_segment = (
            self.start_segment
            if segment_id is None
            else segment_id
        )

        self.localized = False
        self.last_checks = 0

    def contains(self, segment_id, x, z):
        self.last_checks += 1

        min_x, min_z, max_x, max_z = (
            self.bounds[segment_id]
        )

        if not (
            min_x <= x <= max_x
            and min_z <= z <= max_z
        ):
            return False

        return bool(intersects_xy(
            self.polygons[segment_id], x, z
        ))

    def search(self, origin, x, z, links, max_depth):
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

                if self.contains(candidate, x, z):
                    return candidate

                if depth + 1 < max_depth:
                    queue.append((candidate, depth + 1))

        return None

    def update(self, position):
        x, _, z = position

        self.last_checks = 0
        origin = self.current_segment

        # Fast path: still inside the same segment.
        if self.contains(origin, x, z):
            self.localized = True
            return origin

        # Search forward first.
        candidate = self.search(
            origin, x, z,
            self.forward,
            self.forward_depth
        )

        # Search backward if necessary.
        if candidate is None:
            candidate = self.search(
                origin, x, z,
                self.backward,
                self.backward_depth
            )

        # Outside all known nearby segments.
        if candidate is None:
            self.localized = False
            return None

        self.current_segment = candidate
        self.localized = True

        return candidate
