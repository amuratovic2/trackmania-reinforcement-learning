import argparse
import json
from collections import defaultdict

from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from map_processing.jump_connections import platform_connections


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
    connections, waypoints, spacing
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
    for _, node in connections:
        entries[int(labels[node])].add(node)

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


def build_distance_field(root):
    (
        positions, edges, labels, _,
        reachable, jumps, waypoints,
        sample_spacing
    ) = load_track(root)

    graph = build_graph(positions, edges)

    adjacency = build_adjacency(
        edges, len(positions)
    )

    connections = platform_connections(root, jumps, positions, labels, reachable, sample_spacing)
    entries = find_entry_nodes(
        positions, labels, adjacency,
        connections, waypoints, sample_spacing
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

    np.savez_compressed(
        root / "gate_distance_field.npz",
        distance=distance.astype(np.float32),
        reachable_nodes=reachable
    )

    print(f"Distance field saved for {np.count_nonzero(reachable)} nodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory", type=Path)
    args = parser.parse_args()
    build_distance_field(args.track_directory)
