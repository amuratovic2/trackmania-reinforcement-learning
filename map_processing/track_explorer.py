import argparse
import json
import time
from pathlib import Path
from collections import defaultdict, deque, Counter

import numpy as np
from scipy.spatial import cKDTree

from map_processing.collision_query import CollisionWorld
from map_processing.surface_boundary import inspect_direction


DIRECTIONS = [
    (1, 0), (-1, 0),
    (0, 1), (0, -1),
    (1, 1), (1, -1),
    (-1, 1), (-1, -1)
]


class TrackExplorer:

    def __init__(self, root):
        self.root = Path(root)

        self.world = CollisionWorld(
            self.root / "geometry_enriched.npz"
        )

        with np.load(
            self.root / "exploration_graph.npz"
        ) as data:
            self.positions = data["positions"]
            self.edges = data["edges"]
            self.labels = data["component_ids"]
            self.sizes = data["component_sizes"]
            self.spacing = float(data["spacing"])

        with np.load(
            self.root / "navigation_samples.npz"
        ) as data:
            self.grid = data["grid_coords"]
            self.normals = data["normals"]

        self.waypoints = json.loads(
            (self.root / "waypoints.json").read_text()
        )

        self.tree = cKDTree(self.positions)

        self.component_nodes = defaultdict(list)

        for i, component in enumerate(self.labels):
            self.component_nodes[int(component)].append(i)

        self.connections = [
            set() for _ in self.positions
        ]

        for i, j in self.edges:
            delta = tuple(self.grid[j] - self.grid[i])

            self.connections[i].add(delta)
            self.connections[j].add(
                tuple(-v for v in delta)
            )

        self.boundary_cache = {}

        self.start_node = self.find_start_node()
        self.start_component = int(
            self.labels[self.start_node]
        )

    def find_start_node(self):
        start = next(
            w for w in self.waypoints
            if w["type"] == "Start"
        )

        distance, index = self.tree.query(
            start["spawn_position"]
        )

        if distance > self.spacing:
            raise RuntimeError(
                f"Start too far from graph: {distance:.2f} m"
            )

        return int(index)

    def find_boundaries(self, component):
        if component in self.boundary_cache:
            return self.boundary_cache[component]

        records = []

        for node_id in self.component_nodes[component]:
            position = self.positions[node_id].astype(float)
            normal = self.normals[node_id]

            for dx, dz in DIRECTIONS:

                if (dx, dz) in self.connections[node_id]:
                    continue

                direction = np.array(
                    [dx, 0, dz], dtype=float
                )

                direction /= np.linalg.norm(direction)

                distance = (
                    self.spacing * np.hypot(dx, dz)
                )

                result = inspect_direction(
                    self.world,
                    position,
                    normal,
                    direction,
                    distance
                )

                if result is None:
                    continue

                records.append({
                    "node_id": node_id,
                    "component_id": component,
                    "position": result["edge_position"],
                    "unsupported": result["first_unsupported"],
                    "direction": direction,
                    "normal": normal,
                    "blocked": result["blocked"]
                })

        self.boundary_cache[component] = records

        return records



def estimate_jump(world, start, end, normal):
    delta = end - start
    horizontal = np.linalg.norm(delta[[0, 2]])

    if horizontal < 4:
        return None

    direction = delta.copy()
    direction[1] = 0
    direction /= horizontal

    slope = -np.dot(
        normal[[0, 2]],
        direction[[0, 2]]
    ) / max(float(normal[1]), 0.1)

    base_angle = np.arctan(slope)
    gravity = 9.81

    for adjustment in (0, 5, -5):
        angle = base_angle + np.radians(adjustment)

        if abs(angle) >= np.radians(75):
            continue

        denominator = (
            horizontal * np.tan(angle) - delta[1]
        )

        if denominator <= 0:
            continue

        horizontal_speed = np.sqrt(
            gravity * horizontal**2 /
            (2 * denominator)
        )

        speed = horizontal_speed / np.cos(angle)

        if not 5 <= speed <= 100:
            continue

        duration = horizontal / horizontal_speed

        velocity = direction * horizontal_speed
        velocity[1] = horizontal_speed * np.tan(angle)

        if velocity[1] - gravity * duration >= 0:
            continue

        times = np.linspace(
            0,
            duration,
            max(5, int(np.ceil(horizontal / 2))) + 1
        )

        points = (
            start[None, :]
            + times[:, None] * velocity[None, :]
        )

        points[:, 1] -= 0.5 * gravity * times**2

        # Approximate vehicle clearance along flight.
        clear = True

        for height in (0.5, 1.5):
            shifted = points + [0, height, 0]

            for a, b in zip(shifted, shifted[1:]):
                if not world.segment_clear(a, b):
                    clear = False
                    break

            if not clear:
                break

        if clear:
            return {
                "speed_kmh": float(speed * 3.6),
                "duration": float(duration),
                "trajectory": points.tolist()
            }

    return None


def explore_jumps(explorer, max_distance=80.0):
    begin = time.perf_counter()

    positions = explorer.positions
    labels = explorer.labels

    tree = cKDTree(positions[:, [0, 2]])

    queue = deque([explorer.start_component])
    discovered = {explorer.start_component}

    corridors = {}
    statistics = Counter()

    cos_limit = np.cos(np.radians(45))

    while queue:
        component = queue.popleft()

        boundaries = explorer.find_boundaries(component)

        open_boundaries = [
            b for b in boundaries if not b["blocked"]
        ]

        print(
            f"Exploring component {component} | "
            f"{len(open_boundaries)} open boundaries",
            flush=True
        )

        for boundary in open_boundaries:
            source = boundary["node_id"]

            takeoff = boundary["position"].astype(float)
            forward = boundary["direction"]
            normal = boundary["normal"]

            nearby = tree.query_ball_point(
                takeoff[[0, 2]], max_distance
            )

            candidates = np.asarray(
                nearby, dtype=np.int32
            )

            if not len(candidates):
                continue

            delta = positions[candidates] - takeoff

            distances = np.linalg.norm(
                delta[:, [0, 2]], axis=1
            )

            alignment = (
                delta @ forward /
                np.maximum(distances, 1e-6)
            )

            mask = (
                (distances >= 4)
                & (alignment >= cos_limit)
                & (labels[candidates] != component)
            )

            candidates = candidates[mask]
            distances = distances[mask]
            alignment = alignment[mask]

            statistics["geometric_candidates"] += len(
                candidates
            )

            score = distances + (1 - alignment) * 30

            for idx in np.argsort(score):
                target = int(candidates[idx])
                target_component = int(labels[target])

                landing = positions[target].astype(float)

                # Group nearby takeoffs and landings.
                takeoff_cell = tuple(
                    np.floor(takeoff / 8).astype(int)
                )

                landing_cell = tuple(
                    np.floor(landing / 8).astype(int)
                )

                key = (
                    component,
                    target_component,
                    takeoff_cell,
                    landing_cell
                )

                if key in corridors:
                    continue

                statistics["tested_jumps"] += 1

                result = estimate_jump(
                    explorer.world,
                    takeoff,
                    landing,
                    normal
                )

                if result is None:
                    statistics["rejected_jumps"] += 1
                    continue

                corridors[key] = {
                    "source_node": int(source),
                    "target_node": target,
                    "source_component": component,
                    "target_component": target_component,
                    "takeoff": takeoff.tolist(),
                    "landing": landing.tolist(),
                    "distance": float(distances[idx]),
                    **result,
                    "status": "geometric_candidate"
                }

                if target_component not in discovered:
                    discovered.add(target_component)
                    queue.append(target_component)

                    print(
                        f"  Discovered component "
                        f"{target_component}",
                        flush=True
                    )

    jumps = list(corridors.values())

    reachable = np.isin(
        labels, list(discovered)
    )

    pairs = Counter(
        (j["source_component"], j["target_component"])
        for j in jumps
    )

    report = {
        "start_component": explorer.start_component,
        "reachable_components": len(discovered),
        "reachable_nodes": int(reachable.sum()),
        "unreachable_nodes": int((~reachable).sum()),
        "jump_corridors": len(jumps),
        "component_transitions": len(pairs),
        "statistics": dict(statistics),
        "processing_seconds": round(
            time.perf_counter() - begin, 3
        )
    }

    np.savez_compressed(
        explorer.root / "reachability.npz",
        reachable_nodes=reachable,
        reachable_components=np.array(
            sorted(discovered), dtype=np.int32
        )
    )

    (explorer.root / "jump_corridors.json").write_text(
        json.dumps(jumps, indent=2)
    )

    (explorer.root / "exploration_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\\nExploration summary:")
    print(json.dumps(report, indent=2))

    print("\\nTop transitions:")

    for (a, b), count in pairs.most_common(20):
        print(f"  {a} -> {b}: {count}")

    print("\\nDirect start-to-finish component transition:")

    finish = next(
        w for w in explorer.waypoints
        if w["type"] == "Finish"
    )

    _, index = explorer.tree.query(
        finish["spawn_position"]
    )

    finish_component = int(labels[index])

    print("Finish component:", finish_component)
    print("Finish reachable:", finish_component in discovered)
    print(
        "Direct jump corridors:",
        pairs[(explorer.start_component, finish_component)]
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()

    begin = time.perf_counter()

    explorer = TrackExplorer(args.track_directory)

    component = explorer.start_component

    print("Total nodes:", len(explorer.positions))
    print("Total components:", len(explorer.sizes))
    print("Start node:", explorer.start_node)
    print("Start component:", component)
    print("Start component nodes:", explorer.sizes[component])

    boundaries = explorer.find_boundaries(component)

    blocked = sum(
        b["blocked"] for b in boundaries
    )

    print("\nStart component analysis:")
    print("Total boundaries:", len(boundaries))
    print("Open boundaries:", len(boundaries) - blocked)
    print("Blocked boundaries:", blocked)
    print("Analyzed components:", len(explorer.boundary_cache))

    print(
        f"\nProcessing time: "
        f"{time.perf_counter() - begin:.3f} s"
    )

    explore_jumps(explorer)


if __name__ == "__main__":
    main()
