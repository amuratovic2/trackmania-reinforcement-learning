import argparse
import json
import time
from pathlib import Path

import numpy as np

from map_processing.collision_query import CollisionWorld


def check_collision(root):
    root = Path(root)

    world = CollisionWorld(
        root / "geometry_enriched.npz"
    )

    print("Collision triangles:", len(world.triangles))
    print(f"Build time: {world.build_seconds:.3f} s")

    waypoints = json.loads(
        (root / "waypoints.json").read_text()
    )

    start = next(
        w for w in waypoints if w["type"] == "Start"
    )

    position = np.array(start["spawn_position"])

    print("\nStart position:", position)

    hit = world.ground_below(
        position + [0, 2, 0],
        max_drop=10
    )

    assert hit is not None, "No ground found below spawn"
    print("Ground hit:", hit.position)
    print("Ground normal:", hit.normal)
    print("Ground material:", hit.material)
    print("Triangle ID:", hit.triangle_id)
    print(
        "Spawn height above ground:",
        position[1] - hit.position[1]
    )

    clearance = world.overhead_clearance(
        hit.position
    )

    print("Overhead clearance:", clearance)
    with np.load(root / "navigation_samples.npz") as data:
        points = data["positions"]

    rng = np.random.default_rng(42)

    indices = rng.integers(
        0, len(points), size=10000
    )

    origins = points[indices] + [0, 2, 0]
    targets = points[indices] - [0, 2, 0]

    print("\nBenchmark: 10,000 raycasts")

    hits = 0
    latencies = []

    start_time = time.perf_counter()

    for origin, target in zip(origins, targets):
        t = time.perf_counter_ns()

        result = world.raycast(origin, target)

        latencies.append(
            time.perf_counter_ns() - t
        )

        if result is not None:
            hits += 1

    elapsed = time.perf_counter() - start_time

    latencies = np.array(latencies) / 1000

    print("Hits:", hits)
    print("Misses:", len(origins) - hits)
    print(f"Total time: {elapsed:.3f} s")
    print(f"Raycasts/s: {len(origins)/elapsed:,.0f}")
    print(f"Median: {np.median(latencies):.2f} us")
    print(f"P95: {np.percentile(latencies, 95):.2f} us")
    print(f"P99: {np.percentile(latencies, 99):.2f} us")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()
    check_collision(args.track_directory)
