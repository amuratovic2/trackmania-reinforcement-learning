"""Compare geometric cues against airborne intervals in a telemetry recording."""

import argparse
import json
from collections import deque
from itertools import groupby
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from shapely import intersects_xy
from shapely.geometry import Point

from map_processing.collision_query import CollisionWorld
from map_processing.respawn_tracker import RespawnTracker
from map_processing.segment_tracker import SegmentTracker


PROBE_SPACING = 8.0
SPARSE_PROBE_SPACING = 24.0
JUMP_LOOKAHEAD_HOPS = 12
AFTER_JUMP_HOPS = 20
APPROACH_SECONDS = 3.0
MATCH_RADIUS = 40.0
LATERAL_OFFSETS = (-8.0, 0.0, 8.0)
FAN_ANGLES = np.deg2rad(np.linspace(-60, 60, 9))


def read_steps(path):
    with path.open() as stream:
        records = (json.loads(line) for line in stream)
        return [
            row for row in records
            if row["type"] == "step"
            and row["race_time_ms"] >= 0
            and all(name in row for name in ("dynamics", "race", "wheels"))
            and not row["race"]["finished"]
        ]


def local_cues(world, position, rotation, velocity, spacing=PROBE_SPACING):
    forward = rotation[:, 2].copy()
    forward[1] = 0
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        return [], 0
    forward /= norm
    lateral = np.cross([0, 1, 0], forward)
    horizon = np.clip(4 * np.linalg.norm(velocity[[0, 2]]), 64, 480)
    origin = position + [0, 1, 0]
    for angle in FAN_ANGLES:
        direction = np.cos(angle) * forward + np.sin(angle) * lateral
        world.raycast(origin, origin + 70 * direction)

    distances = np.arange(0, horizon + 1, spacing)
    candidates = []
    for lane in LATERAL_OFFSETS:
        misses = 0
        previous_ground = None
        for distance in distances:
            point = position + distance * forward + lane * lateral
            hit = world.raycast(point + [0, 35, 0], point - [0, 70, 0])
            if hit is None or hit.normal[1] < 0.5:
                misses += 1
                continue
            if previous_ground is not None and misses >= 2:
                candidates.append((previous_ground, hit.position))
            previous_ground = hit.position
            misses = 0
        if previous_ground is not None and misses >= 2:
            candidates.append((previous_ground, None))

    return candidates, len(FAN_ANGLES) + len(distances) * len(LATERAL_OFFSETS)


class GraphLookahead:
    def __init__(self, root):
        self.tracker = SegmentTracker(root)
        self.respawns = RespawnTracker(self.tracker)
        graph = json.loads((root / "segment_graph.json").read_text())
        jump_links = {tuple(link) for link in graph["jump_links"]}
        labels = [segment["component_id"] for segment in self.tracker.segments]
        jumps = json.loads((root / "forward_jumps.json").read_text())
        with np.load(root / "navigation_samples.npz") as samples:
            positions = samples["positions"]
            spacing = float(samples["spacing"])
        with np.load(root / "exploration_graph.npz") as exploration:
            components = exploration["component_ids"]

        surface_points = []
        for segment, polygon in zip(self.tracker.segments, self.tracker.polygons):
            points = positions[components == segment["component_id"]]
            within_height = (
                (points[:, 1] >= segment["y_min"] - 1e-3)
                & (points[:, 1] <= segment["y_max"] + 1e-3)
            )
            points = points[within_height & intersects_xy(polygon, points[:, 0], points[:, 2])]
            if len(points) == 0:
                surface_points.append(None)
                continue

            center = polygon.representative_point()
            index = np.argmin((points[:, 0] - center.x)**2 + (points[:, 2] - center.y)**2)
            surface_points.append(points[index])

        links_by_source = {}
        surfaces_by_source = {}
        self.mapped_links = 0
        for source, target in sorted(jump_links):
            pairs = [
                (np.asarray(jump["takeoff"]), np.asarray(jump["landing"]))
                for jump in jumps
                if (jump["source_component"], jump["target_component"])
                == (labels[source], labels[target])
                and self.tracker.polygons[source].distance(
                    self.point_xz(positions[jump["source_node"]])
                ) <= spacing
                and self.tracker.polygons[target].distance(
                    self.point_xz(positions[jump["target_node"]])
                ) <= spacing
            ]
            self.mapped_links += bool(pairs)
            links_by_source.setdefault(source, []).extend(pairs)
            # A jump link gives us an entry into another surface component.
            # Include the entry and its ground successors across all branches.
            destinations = [
                surface_points[segment]
                for segment in self.ground_successors(target, AFTER_JUMP_HOPS, jump_links)
                if surface_points[segment] is not None
            ]
            if pairs:
                # Several ballistic trials can share a launch point.
                launches = np.unique([edge for edge, _ in pairs], axis=0)
                surfaces_by_source.setdefault(source, []).extend(
                    (edge, point) for edge in launches for point in destinations
                )

        self.total_links = len(jump_links)
        self.lookahead = []
        self.surface_lookahead = []
        for segment in range(len(labels)):
            sources = list(self.ground_successors(segment, JUMP_LOOKAHEAD_HOPS, jump_links))
            self.lookahead.append([pair for source in sources for pair in links_by_source.get(source, ())])
            self.surface_lookahead.append([
                pair for source in sources for pair in surfaces_by_source.get(source, ())
            ])

    def ground_successors(self, start, max_depth, jump_links):
        queue = deque([(start, 0)])
        visited = {start}
        while queue:
            source, depth = queue.popleft()
            yield source
            if depth == max_depth:
                continue
            for target in self.tracker.forward[source]:
                if target not in visited and (source, target) not in jump_links:
                    visited.add(target)
                    queue.append((target, depth + 1))

    @staticmethod
    def point_xz(position):
        return Point(position[0], position[2])

    def cues(self, row, position):
        race = row["race"]
        telemetry = {
            "min_respawns": race["respawns"],
            "cur_checkpoint": race["checkpoint"],
        }
        self.respawns.before_update(telemetry)
        segment = self.tracker.update(position)
        self.respawns.after_update(telemetry, segment)
        if segment is None:
            return [], []
        return self.lookahead[segment], self.surface_lookahead[segment]


def evaluate(rows, observations):
    print("For each flight: earliest matching cue before takeoff, then closest landing error.")
    keyed_rows = enumerate(rows)
    previous = None
    for airborne, group in groupby(
        keyed_rows, lambda item: not any(w["ground_contact"] for w in item[1]["wheels"])
    ):
        group = list(group)
        start, takeoff = group[0]
        end, last = group[-1]
        if airborne and len(group) >= 5 and previous is not None and end + 1 < len(rows):
            landing = rows[end + 1]
            if takeoff["race"]["respawns"] == landing["race"]["respawns"]:
                report_flight(rows, observations, previous, start, last, landing)
        previous = end


def report_flight(rows, observations, previous, start, last, landing):
    takeoff_ms = rows[start]["race_time_ms"]
    launch = np.asarray(rows[previous]["dynamics"]["position"])
    destination = np.asarray(landing["dynamics"]["position"])
    print(f"\nFlight {takeoff_ms / 1000:.2f}–{last['race_time_ms'] / 1000:.2f} s, "
          f"landing {landing['race_time_ms'] / 1000:.2f} s")
    for method, frames in observations.items():
        gap_leads = []
        pairs = []
        for row, candidates in zip(rows[:start], frames[:start]):
            lead = (takeoff_ms - row["race_time_ms"]) / 1000
            if not 0 < lead <= APPROACH_SECONDS:
                continue
            if row["race"]["respawns"] != landing["race"]["respawns"]:
                continue
            for edge, ground in candidates:
                if np.linalg.norm(edge - launch) > MATCH_RADIUS:
                    continue
                gap_leads.append(lead)
                if ground is not None:
                    pairs.append((lead, float(np.linalg.norm(ground - destination))))
        edge_text = f"{max(gap_leads):.2f} s" if gap_leads else "none"
        match = max((lead for lead, error in pairs if error <= MATCH_RADIUS), default=None)
        landing_text = f"{match:.2f} s" if match is not None else "none"
        closest = f"{min(error for _, error in pairs):.1f} m" if pairs else "none"
        print(f"  {method:14} edge lead {edge_text:>6} | landing lead {landing_text:>6} | closest landing {closest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--track-dir", type=Path, default=Path("data/tracks/A01"))
    parser.add_argument("--include-environment", action="store_true")
    args = parser.parse_args()
    rows = read_steps(args.recording)
    if not rows:
        parser.error("Recording has no active race snapshots with dynamics and wheel data")
    if any(right["race_time_ms"] <= left["race_time_ms"] for left, right in zip(rows, rows[1:])):
        parser.error("Supply a recording from a single race with increasing active race times")

    world = CollisionWorld(
        args.track_dir / "geometry_enriched.npz",
        include_environment=args.include_environment,
    )
    graph = GraphLookahead(args.track_dir)
    observations = {name: [] for name in ("local", "sparse", "graph", "surfaces", "sparse+surface")}
    times = {name: [] for name in observations}
    ray_counts = []
    sparse_counts = []
    localized = 0
    for row in rows:
        dyna = row["dynamics"]
        position = np.asarray(dyna["position"])
        velocity = np.asarray(dyna["world_velocity"])
        rotation = np.asarray(dyna["rotation"])

        start = perf_counter_ns()
        local, ray_count = local_cues(world, position, rotation, velocity)
        after_local = perf_counter_ns()
        sparse, sparse_count = local_cues(world, position, rotation, velocity, SPARSE_PROBE_SPACING)
        after_sparse = perf_counter_ns()
        upcoming, surfaces = graph.cues(row, position)
        after_graph = perf_counter_ns()
        hybrid = sparse + surfaces
        after_hybrid = perf_counter_ns()
        for name, candidates, elapsed in (
            ("local", local, after_local - start),
            ("sparse", sparse, after_sparse - after_local),
            ("graph", upcoming, after_graph - after_sparse),
            ("surfaces", surfaces, after_graph - after_sparse),
            ("sparse+surface", hybrid, after_hybrid - after_local),
        ):
            observations[name].append(candidates)
            times[name].append(elapsed / 1000)
        ray_counts.append(ray_count)
        sparse_counts.append(sparse_count)
        localized += graph.tracker.localized

    print(f"{len(rows)} active snapshots, {localized} localized, "
          f"{graph.mapped_links}/{graph.total_links} graph links mapped to candidate endpoints")
    print(f"Rays per frame: median {np.median(ray_counts):.0f}, max {max(ray_counts)}")
    print(f"Sparse rays: median {np.median(sparse_counts):.0f}, max {max(sparse_counts)}")
    print(f"Max endpoint candidates: {max(map(len, observations['graph']))}; "
          f"max surface candidates: {max(map(len, observations['surfaces']))}.")
    print(f"Approach window {APPROACH_SECONDS:.0f} s, 3D matching radius {MATCH_RADIUS:.0f} m; "
          "raw timings exclude state decoding and I/O.")
    for name, elapsed in times.items():
        median, p95 = np.percentile(elapsed, [50, 95])
        print(f"{name:14} median {median:8.1f} us, p95 {p95:8.1f} us")
    evaluate(rows, observations)


if __name__ == "__main__":
    main()
