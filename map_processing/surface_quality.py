import argparse
import json
import time

from pathlib import Path
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from map_processing.collision_query import CollisionWorld


# Probe resolution, not filtering thresholds.
PROBE_STEP = 0.5
MAX_PROBE_DISTANCE = 8.0
GROUND_TOLERANCE = 0.75

AXES = np.array([
    [1, 0, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 0, -1]
], dtype=float)

AXES /= np.linalg.norm(
    AXES, axis=1, keepdims=True
)


def measure_support(world, position, normal, direction):
    gradient = -np.dot(
        normal[[0, 2]],
        direction[[0, 2]]
    ) / max(float(normal[1]), 0.1)

    last = position.copy()
    supported_distance = 0.0

    for distance in np.arange(
        PROBE_STEP,
        MAX_PROBE_DISTANCE + 0.01,
        PROBE_STEP
    ):
        expected = position + direction * distance
        expected[1] += gradient * distance

        hit = world.raycast(
            expected + [0, GROUND_TOLERANCE, 0],
            expected - [0, GROUND_TOLERANCE, 0]
        )

        if hit is None or hit.normal[1] < 0.5:
            break

        if not world.segment_clear(
            last + [0, 0.5, 0],
            hit.position + [0, 0.5, 0]
        ):
            break

        supported_distance = distance
        last = hit.position

    return supported_distance


def measure_node(world, position, normal):
    spans = []

    for axis in AXES:
        positive = measure_support(
            world, position, normal, axis
        )

        negative = measure_support(
            world, position, normal, -axis
        )

        spans.append(positive + negative)

    local_width = min(spans)

    clearance = world.overhead_clearance(
        position, max_height=8.0
    )

    return local_width, clearance


def analyze(root):
    begin = time.perf_counter()
    root = Path(root)

    world = CollisionWorld(
        root / "geometry_enriched.npz"
    )

    with np.load(root / "exploration_graph.npz") as d:
        positions = d["positions"]
        labels = d["component_ids"]
        sizes = d["component_sizes"]
        spacing = float(d["spacing"])

    with np.load(root / "navigation_samples.npz") as d:
        normals = d["normals"]
        materials = d["materials"]
        objects = d["objects"]

    waypoints = json.loads(
        (root / "waypoints.json").read_text()
    )

    tree = cKDTree(positions)
    protected = {}

    for waypoint in waypoints:

        # Airborne checkpoints must not protect
        # nearby structural geometry.
        if waypoint.get("no_respawn", False):
            continue

        distance, index = tree.query(
            waypoint["spawn_position"]
        )

        if distance <= spacing:
            component = int(labels[index])

            protected.setdefault(component, []).append(
                waypoint["type"]
            )

    widths = np.zeros(len(positions), dtype=np.float32)
    clearances = np.zeros(len(positions), dtype=np.float32)

    print("Measuring local surface geometry...", flush=True)

    for i, (position, normal) in enumerate(
        zip(positions, normals)
    ):
        widths[i], clearances[i] = measure_node(
            world,
            position.astype(float),
            normal.astype(float)
        )

        if (i + 1) % 2000 == 0:
            print(
                f"{i + 1}/{len(positions)} nodes",
                flush=True
            )

    components = []

    for component in range(len(sizes)):
        ids = np.flatnonzero(labels == component)

        if not len(ids):
            continue

        w = widths[ids]
        c = clearances[ids]

        slopes = np.degrees(
            np.arccos(
                np.clip(normals[ids, 1], -1, 1)
            )
        )

        material_counts = Counter(
            int(v) for v in materials[ids]
        )

        object_counts = Counter(
            int(v) for v in objects[ids]
        )

        components.append({
            "component_id": component,
            "nodes": len(ids),

            "width_min": round(float(w.min()), 2),
            "width_median": round(float(np.median(w)), 2),
            "width_p90": round(float(np.percentile(w, 90)), 2),
            "width_max": round(float(w.max()), 2),

            "clearance_min": round(float(c.min()), 2),
            "clearance_median": round(float(np.median(c)), 2),
            "clearance_max": round(float(c.max()), 2),

            "slope_median": round(
                float(np.median(slopes)), 2
            ),

            "sampled_area_proxy": float(
                len(ids) * spacing**2
            ),

            "materials": dict(material_counts),
            "dominant_objects": object_counts.most_common(5),

            "waypoints": protected.get(component, [])
        })

    np.savez_compressed(
        root / "surface_quality.npz",
        widths=widths,
        clearances=clearances
    )

    report = {
        "nodes": len(positions),
        "components": len(components),
        "protected_components": protected,
        "processing_seconds": round(
            time.perf_counter() - begin, 3
        ),
        "measurements": components
    }

    (root / "surface_quality_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nLargest components:")
    print(
        f"{'ID':>5} {'Nodes':>7} "
        f"{'Width50':>8} {'Width90':>8} "
        f"{'WidthMax':>9} {'Clearance':>10} "
        f"Waypoints"
    )

    for item in sorted(
        components,
        key=lambda c: c["nodes"],
        reverse=True
    )[:30]:

        print(
            f"{item['component_id']:>5} "
            f"{item['nodes']:>7} "
            f"{item['width_median']:>8.2f} "
            f"{item['width_p90']:>8.2f} "
            f"{item['width_max']:>9.2f} "
            f"{item['clearance_median']:>10.2f} "
            f"{','.join(item['waypoints'])}"
        )

    print("\nWidth distribution:")

    for threshold in (1, 2, 3, 4, 6, 8):
        matching = [
            c for c in components
            if c["width_max"] < threshold
        ]

        print(
            f"Max width < {threshold} m: "
            f"{len(matching)} components, "
            f"{sum(c['nodes'] for c in matching)} nodes"
        )

    print("\nProtected components:", protected)

    print(
        f"Processing time: "
        f"{report['processing_seconds']} s"
    )


def classify(root, primary_width=14.0, secondary_width=6.0):
    root = Path(root)

    if not 0 < secondary_width <= primary_width <= 16:
        raise ValueError("Invalid width thresholds")

    report = json.loads(
        (root / "surface_quality_report.json").read_text()
    )

    with np.load(root / "exploration_graph.npz") as data:
        labels = data["component_ids"]
        sizes = data["component_sizes"]

    categories = np.zeros(len(sizes), dtype=np.uint8)

    for c in report["measurements"]:
        cid = c["component_id"]

        if c["waypoints"] or c["width_median"] >= primary_width:
            categories[cid] = 2

        elif c["width_max"] >= secondary_width:
            categories[cid] = 1

    node_categories = categories[labels]

    np.savez_compressed(
        root / "surface_filter.npz",
        component_categories=categories,
        node_categories=node_categories,
        primary_width=primary_width,
        secondary_width=secondary_width
    )

    print("Surface classification:")

    for category, name in (
        (2, "Primary"),
        (1, "Secondary"),
        (0, "Excluded")
    ):
        print(
            f"{name}: "
            f"{(categories == category).sum()} components, "
            f"{(node_categories == category).sum()} nodes"
        )

    print()
    print("Primary components:")

    for c in report["measurements"]:
        cid = c["component_id"]

        if categories[cid] == 2:
            print(
                f"  {cid:>3}: "
                f"{c['nodes']:>5} nodes | "
                f"median width: {c['width_median']} m | "
                f"waypoints: {c['waypoints']}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    parser.add_argument("--classify", action="store_true")
    parser.add_argument("--primary-width", type=float, default=14.0)
    parser.add_argument("--secondary-width", type=float, default=6.0)
    args = parser.parse_args()

    if args.classify:
        classify(
            args.track_directory,
            args.primary_width,
            args.secondary_width
        )
    else:
        analyze(args.track_directory)
