import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from map_processing.track_explorer import TrackExplorer


PORTAL_SAMPLE_SPACING = 8.0
MIN_PORTAL_NODES = 3
MIN_PORTAL_SPAN = 4.0


def group_portals(explorer, component):
    boundaries = [
        b for b in explorer.find_boundaries(component)
        if not b["blocked"]
    ]

    # Cardinal directions take priority over redundant
    # diagonal records at the same node.
    cardinal = defaultdict(list)

    for b in boundaries:
        d = b["direction"]

        if abs(d[0] * d[2]) < 1e-6:
            cardinal[b["node_id"]].append(d)

    records = []

    for b in boundaries:
        direction = b["direction"]

        diagonal = abs(
            direction[0] * direction[2]
        ) > 1e-6

        if diagonal and any(
            np.dot(direction, d) >= 0.7
            for d in cardinal[b["node_id"]]
        ):
            continue

        records.append(b)

    if not records:
        return []

    positions = np.array([
        b["position"] for b in records
    ])

    directions = np.array([
        b["direction"] for b in records
    ])

    normals = np.array([
        b["normal"] for b in records
    ])

    node_ids = [
        b["node_id"] for b in records
    ]

    tree = cKDTree(positions)

    # Union-find for connected boundary groups.
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]

        return i

    def union(i, j):
        a, b = find(i), find(j)

        if a != b:
            parent[b] = a

    max_gap = explorer.spacing * 1.8

    for i, j in tree.query_pairs(max_gap):

        # Similar outward direction.
        if np.dot(directions[i], directions[j]) < 0.95:
            continue

        # Similar surface inclination.
        if np.dot(normals[i], normals[j]) < 0.85:
            continue

        a, b = node_ids[i], node_ids[j]

        # Require the original source nodes to be
        # identical or directly connected.
        if a != b:
            delta = tuple(
                explorer.grid[b] - explorer.grid[a]
            )

            if delta not in explorer.connections[a]:
                continue

            # Avoid merging separate vertical layers.
            if abs(
                explorer.positions[a, 1]
                - explorer.positions[b, 1]
            ) > explorer.spacing:
                continue

        union(i, j)

    groups = defaultdict(list)

    for i in range(len(records)):
        groups[find(i)].append(i)

    portals = []

    for indices in groups.values():
        ids = np.array(indices, dtype=int)

        unique_nodes = {
            node_ids[i] for i in ids
        }

        if len(unique_nodes) < MIN_PORTAL_NODES:
            continue

        points = positions[ids]

        direction = directions[ids].mean(axis=0)
        direction /= np.linalg.norm(direction)

        tangent = np.array([
            -direction[2], 0, direction[0]
        ])

        projection = points @ tangent

        if np.ptp(projection) < MIN_PORTAL_SPAN:
            continue

        ordered = ids[np.argsort(projection)]

        # Select real boundary positions rather than
        # interpolating positions outside the surface.
        selected = [int(ordered[0])]

        for idx in ordered[1:-1]:
            idx = int(idx)

            if np.linalg.norm(
                positions[idx] - positions[selected[-1]]
            ) >= PORTAL_SAMPLE_SPACING:
                selected.append(idx)

        last = int(ordered[-1])

        if last != selected[-1]:
            selected.append(last)

        midpoint = (projection.min() + projection.max()) / 2
        middle_distance = abs(projection - midpoint)
        middle = ids[np.isclose(middle_distance, middle_distance.min())]
        selected = sorted(set(selected).union(map(int, middle)),
                          key=lambda index: positions[index] @ tangent)

        samples = []

        for idx in selected:
            record = records[idx]

            samples.append({
                "node_id": int(record["node_id"]),
                "position": positions[idx].tolist(),
                "direction": directions[idx].tolist(),
                "normal": normals[idx].tolist()
            })

        portals.append({
            "component_id": int(component),
            "member_count": len(indices),
            "center": points.mean(axis=0).tolist(),
            "direction": direction.tolist(),
            "span": float(np.ptp(projection)),
            "members": positions[ordered].tolist(),
            "samples": samples
        })

    return portals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    parser.add_argument(
        "--all-primary", action="store_true"
    )
    args = parser.parse_args()

    begin = time.perf_counter()
    root = Path(args.track_directory)

    explorer = TrackExplorer(root)

    with np.load(root / "surface_filter.npz") as data:
        categories = data["component_categories"]

    if args.all_primary:
        components = np.flatnonzero(categories == 2)
    else:
        components = [explorer.start_component]

    portals = []

    print(
        f"{'Component':>10} {'Open edges':>12} "
        f"{'Portals':>9} {'Samples':>9}"
    )

    for component in components:
        component = int(component)

        boundaries = explorer.find_boundaries(component)

        open_count = sum(
            not b["blocked"] for b in boundaries
        )

        result = group_portals(explorer, component)

        sample_count = sum(
            len(p["samples"]) for p in result
        )

        print(
            f"{component:>10} {open_count:>12} "
            f"{len(result):>9} {sample_count:>9}",
            flush=True
        )

        portals.extend(result)

    for i, portal in enumerate(portals):
        portal["portal_id"] = i

    (root / "surface_portals.json").write_text(
        json.dumps(portals, indent=2)
    )

    print()
    print("Total portals:", len(portals))
    print(
        "Launch samples:",
        sum(len(p["samples"]) for p in portals)
    )

    print(
        f"Processing time: "
        f"{time.perf_counter() - begin:.3f} s"
    )


if __name__ == "__main__":
    main()
