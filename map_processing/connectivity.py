import argparse
import json
import time
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from map_processing.collision_query import CollisionWorld


def check_connection(world, a, b):
    delta = b - a
    horizontal = np.linalg.norm(delta[[0, 2]])

    if horizontal < 1e-6:
        return "vertical"

    slope = np.degrees(
        np.arctan2(abs(delta[1]), horizontal)
    )

    if slope > 60:
        return "slope"

    # Sample the surface at approximately 1 m intervals.
    steps = max(2, int(np.ceil(horizontal)))
    ground_points = [a.astype(float)]

    for t in np.linspace(0, 1, steps + 1)[1:-1]:
        p = a + delta * t

        hit = world.raycast(
            p + [0, 0.6, 0],
            p - [0, 0.6, 0]
        )

        if hit is None:
            return "ground_gap"

        if hit.normal[1] < 0.5:
            return "ground_normal"

        ground_points.append(hit.position)

    ground_points.append(b.astype(float))

    # Check for obstacles at two heights above the road.
    for p, q in zip(ground_points, ground_points[1:]):
        for height in (0.5, 1.5):
            offset = np.array([0, height, 0])

            if not world.segment_clear(
                p + offset,
                q + offset
            ):
                return "obstacle"

    return "valid"


def build(root):
    start = time.perf_counter()
    root = Path(root)

    world = CollisionWorld(
        root / "geometry_enriched.npz"
    )

    with np.load(root / "navigation_samples.npz") as data:
        positions = data["positions"]
        grid = data["grid_coords"]
        spacing = float(data["spacing"])

    columns = defaultdict(list)

    for i, coord in enumerate(grid):
        columns[tuple(coord)].append(i)

    # Four directions, avoiding duplicate pairs.
    # Each accepted connection is bidirectional.
    directions = [
        (1, 0),
        (0, 1),
        (1, 1),
        (1, -1)
    ]

    edges = []
    rejected = Counter()
    checked = 0

    print("Nodes:", len(positions), flush=True)
    print("Spacing:", spacing, flush=True)
    print("Building connections...", flush=True)

    for i, (x, z) in enumerate(grid):
        a = positions[i]

        for dx, dz in directions:
            candidates = columns.get(
                (x + dx, z + dz), ()
            )

            for j in candidates:
                b = positions[j]

                checked += 1

                result = check_connection(world, a, b)

                if result == "valid":
                    edges.append((i, j))
                else:
                    rejected[result] += 1

        if (i + 1) % 2000 == 0:
            print(
                f"{i + 1}/{len(positions)} nodes | "
                f"{len(edges)} edges",
                flush=True
            )

    edges = np.asarray(
        edges, dtype=np.int32
    ).reshape(-1, 2)

    lengths = np.linalg.norm(
        positions[edges[:, 1]] -
        positions[edges[:, 0]],
        axis=1
    ).astype(np.float32)

    rows = np.concatenate([
        edges[:, 0], edges[:, 1]
    ])

    cols = np.concatenate([
        edges[:, 1], edges[:, 0]
    ])

    weights = np.concatenate([
        lengths, lengths
    ])

    graph = coo_matrix(
        (weights, (rows, cols)),
        shape=(len(positions), len(positions))
    ).tocsr()

    count, labels = connected_components(
        graph,
        directed=False
    )

    sizes = np.bincount(labels)

    np.savez_compressed(
        root / "exploration_graph.npz",
        positions=positions,
        edges=edges,
        edge_lengths=lengths,
        component_ids=labels,
        component_sizes=sizes,
        indptr=graph.indptr,
        indices=graph.indices,
        costs=graph.data,
        spacing=spacing
    )

    report = {
        "nodes": len(positions),
        "checked_connections": checked,
        "accepted_edges": len(edges),
        "rejected": dict(rejected),
        "components": int(count),
        "isolated_nodes": int((sizes == 1).sum()),
        "largest_components": sorted(
            sizes.tolist(), reverse=True
        )[:20],
        "processing_seconds": round(
            time.perf_counter() - start, 3
        )
    }

    (root / "connectivity_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()
    build(args.track_directory)
