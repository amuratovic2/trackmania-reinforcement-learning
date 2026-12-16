import argparse
import json
import time
from collections import defaultdict

from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


GATE_SPACING = 15.0
GATE_HEIGHT = 30.0


def load_track(root):
    with np.load(root / "exploration_graph.npz") as data:
        positions = data["positions"].astype(float)
        edges = data["edges"]
        labels = data["component_ids"]
        spacing = float(data["spacing"])

    with np.load(root / "navigation_samples.npz") as data:
        grid = data["grid_coords"]

    with np.load(root / "forward_reachability.npz") as data:
        reachable = data["reachable_nodes"]

    jumps = json.loads(
        (root / "forward_jumps.json").read_text()
    )

    waypoints = json.loads(
        (root / "waypoints.json").read_text()
    )

    edges = edges[
        reachable[edges[:, 0]]
        & reachable[edges[:, 1]]
    ]

    return (
        positions, edges, labels, grid,
        reachable, jumps, waypoints, spacing
    )


def build_graph(positions, edges):
    a, b = edges.T

    lengths = np.linalg.norm(
        positions[a] - positions[b],
        axis=1
    )

    graph = coo_matrix(
        (
            np.concatenate([lengths, lengths]),
            (
                np.concatenate([a, b]),
                np.concatenate([b, a])
            )
        ),
        shape=(len(positions), len(positions))
    ).tocsr()

    return graph


def build_adjacency(edges, count):
    adjacency = [set() for _ in range(count)]

    for a, b in edges:
        adjacency[a].add(int(b))
        adjacency[b].add(int(a))

    return adjacency


def find_entry_nodes(
    positions, labels, adjacency,
    jumps, waypoints, spacing
):
    entries = defaultdict(set)

    start = next(
        w for w in waypoints
        if w["type"] == "Start"
    )

    tree = cKDTree(positions)

    origin = np.asarray(
        start["spawn_position"], dtype=float
    )

    _, start_node = tree.query(origin)
    start_node = int(start_node)

    start_component = int(labels[start_node])

    forward = np.asarray(
        start["forward_candidate"], dtype=float
    )

    forward[1] = 0
    forward /= np.linalg.norm(forward)

    # Build a transverse start front instead of
    # propagating from a single point.
    entries[start_component].add(start_node)
    queue = [start_node]

    while queue:
        node = queue.pop()

        for other in adjacency[node]:
            if other in entries[start_component]:
                continue

            if labels[other] != start_component:
                continue

            delta = positions[other] - origin

            if abs(np.dot(delta, forward)) > spacing:
                continue

            if np.linalg.norm(delta) > 40:
                continue

            if abs(delta[1]) > 4:
                continue

            entries[start_component].add(other)
            queue.append(other)

    # Landing positions act as entry points
    # into disconnected driving surfaces.
    for jump in jumps:
        component = int(jump["target_component"])
        node = int(jump["target_node"])

        entries[component].add(node)

    return entries


def build_surface_triangles(
    edges, grid, adjacency
):
    triangles = []

    # Reconstruct small surface triangles from
    # actual connected navigation nodes.
    for a, b in edges:
        a, b = int(a), int(b)

        delta = grid[b] - grid[a]

        if not np.all(np.abs(delta) == 1):
            continue

        common = adjacency[a] & adjacency[b]

        corners = []

        for c in common:
            da = np.abs(grid[c] - grid[a])
            db = np.abs(grid[c] - grid[b])

            if da.sum() != 1 or db.sum() != 1:
                continue

            corners.append(c)

        # Avoid overlapping triangulations when
        # both diagonals of a grid cell exist.
        if delta[0] * delta[1] < 0:
            overlapping = set()

            for c in corners:
                for d in corners:
                    if c == d:
                        continue

                    opposite = np.abs(
                        grid[d] - grid[c]
                    )

                    if (
                        np.all(opposite == 1)
                        and d in adjacency[c]
                    ):
                        overlapping.add(c)
                        overlapping.add(d)

            corners = [
                c for c in corners
                if c not in overlapping
            ]

        for c in corners:
            triangles.append((a, b, c))

    return np.asarray(
        triangles, dtype=np.int32
    ).reshape(-1, 3)


def interpolate_edge(
    a, b, level, positions, distance
):
    da = distance[a]
    db = distance[b]

    t = (level - da) / (db - da)

    return (
        positions[a]
        + t * (positions[b] - positions[a])
    )


def extract_segments(
    triangles, positions, distance,
    labels, spacing
):
    segments = defaultdict(list)

    for triangle in triangles:
        values = distance[triangle]

        if not np.all(np.isfinite(values)):
            continue

        low = values.min()
        high = values.max()

        first = max(
            1, int(np.floor(low / spacing)) + 1
        )

        last = int(np.floor(high / spacing))

        if first > last:
            continue

        component = int(labels[triangle[0]])

        # Estimate local forward direction.
        xyz = positions[triangle]

        vectors = xyz[1:] - xyz[0]
        differences = values[1:] - values[0]

        gradient = np.linalg.lstsq(
            vectors,
            differences,
            rcond=None
        )[0]

        magnitude = np.linalg.norm(gradient)

        if magnitude < 1e-8:
            continue

        direction = gradient / magnitude

        for level_id in range(first, last + 1):
            level = level_id * spacing

            points = []

            for a, b in (
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0])
            ):
                da, db = distance[a], distance[b]

                if not (
                    min(da, db) < level <= max(da, db)
                ):
                    continue

                point = interpolate_edge(
                    a, b, level,
                    positions, distance
                )

                points.append(point)

            if len(points) != 2:
                continue

            if np.linalg.norm(
                points[1] - points[0]
            ) < 1e-6:
                continue

            segments[
                (component, level_id)
            ].append({
                "points": np.asarray(points),
                "direction": direction
            })

    return segments


def group_segments(segments):
    # Only join segments whose endpoints touch.
    # Spatially disconnected branches remain
    # independent gates.
    parent = list(range(len(segments)))
    endpoints = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]

        return i

    def union(a, b):
        a, b = find(a), find(b)

        if a != b:
            parent[b] = a

    for i, segment in enumerate(segments):
        for point in segment["points"]:
            key = tuple(np.round(point, 4))

            if key in endpoints:
                union(i, endpoints[key])
            else:
                endpoints[key] = i

    groups = defaultdict(list)

    for i, segment in enumerate(segments):
        groups[find(i)].append(segment)

    return list(groups.values())


def generate(root, gate_spacing):
    begin = time.perf_counter()

    (
        positions, edges, labels, grid,
        reachable, jumps, waypoints,
        sample_spacing
    ) = load_track(root)

    graph = build_graph(positions, edges)

    adjacency = build_adjacency(
        edges, len(positions)
    )

    entries = find_entry_nodes(
        positions, labels, adjacency,
        jumps, waypoints, sample_spacing
    )

    distance = np.full(
        len(positions), np.inf
    )

    # Independent distance field for every
    # reachable surface component.
    for component in np.unique(labels[reachable]):
        sources = sorted(entries[int(component)])

        if not sources:
            raise RuntimeError(
                f"No entry for component {component}"
            )

        values = dijkstra(
            graph,
            directed=False,
            indices=sources,
            min_only=True
        )

        mask = reachable & (labels == component)

        distance[mask] = values[mask]

    triangles = build_surface_triangles(
        edges, grid, adjacency
    )

    segments = extract_segments(
        triangles, positions, distance,
        labels, gate_spacing
    )

    gates = []

    for component, level_id in sorted(segments):
        groups = group_segments(
            segments[(component, level_id)]
        )

        for group in groups:
            geometry = np.asarray([
                segment["points"]
                for segment in group
            ])

            directions = np.asarray([
                segment["direction"]
                for segment in group
            ])

            lengths = np.linalg.norm(
                geometry[:, 1] - geometry[:, 0],
                axis=1
            )

            direction = np.average(
                directions,
                axis=0,
                weights=lengths
            )

            norm = np.linalg.norm(direction)

            if norm > 1e-8:
                direction /= norm

            center = np.average(
                geometry.mean(axis=1),
                axis=0,
                weights=lengths
            )

            gates.append({
                "gate_id": len(gates),
                "component_id": component,
                "level": level_id,
                "local_distance": (
                    level_id * gate_spacing
                ),
                "center": center.tolist(),
                "forward": direction.tolist(),
                "width": float(lengths.sum()),
                "height": GATE_HEIGHT,
                "segments": geometry.tolist(),
                "segment_directions": (
                    directions.tolist()
                )
            })

    (root / "reward_gates.json").write_text(
        json.dumps(gates, indent=2)
    )

    np.savez_compressed(
        root / "gate_distance_field.npz",
        distance=distance.astype(np.float32),
        reachable_nodes=reachable
    )

    print(f"Gate spacing: {gate_spacing} m")
    print(f"Surface triangles: {len(triangles)}")
    print(f"Total gates: {len(gates)}")
    print()

    print(
        f"{'Component':>12} "
        f"{'Entries':>8} "
        f"{'Gates':>8} "
        f"{'Mean width':>12}"
    )

    for component in np.unique(labels[reachable]):
        selected = [
            g for g in gates
            if g["component_id"] == component
        ]

        widths = [g["width"] for g in selected]

        mean_width = (
            np.mean(widths) if widths else 0
        )

        print(
            f"{component:>12} "
            f"{len(entries[int(component)]):>8} "
            f"{len(selected):>8} "
            f"{mean_width:>11.2f}m"
        )

    print()
    print(
        f"Processing time: "
        f"{time.perf_counter() - begin:.3f}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("track_directory")

    parser.add_argument(
        "--spacing",
        type=float,
        default=GATE_SPACING
    )

    args = parser.parse_args()

    if args.spacing <= 0:
        parser.error("Spacing must be positive")

    generate(
        Path(args.track_directory),
        args.spacing
    )
