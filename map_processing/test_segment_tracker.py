import argparse
import time
from pathlib import Path

import numpy as np

from map_processing.segment_tracker import SegmentTracker


def load_test_points(root, tracker):
    with np.load(root / "segment_mesh.npz") as data:
        vertices = data["vertices"]
        faces = data["faces"].reshape(-1, 4)[:, 1:]
        ids = data["segment_ids"]

    triangles = vertices[faces]
    centers = triangles.mean(axis=1)

    areas = np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0]
        ),
        axis=1
    ) / 2

    points = []

    for sid, polygon in enumerate(tracker.polygons):
        indices = np.flatnonzero(ids == sid)

        if len(indices) == 0:
            raise RuntimeError(
                f"No triangles for segment {sid}"
            )

        representative = polygon.representative_point()

        target = np.array([
            representative.x,
            representative.y
        ])

        distances = np.linalg.norm(
            centers[indices][:, [0, 2]] - target,
            axis=1
        )

        # Use a nondegenerate triangle near
        # the representative point.
        valid = areas[indices] > 1e-6

        if not valid.any():
            raise RuntimeError(
                f"No valid triangles for segment {sid}"
            )

        distances[~valid] = np.inf

        index = indices[np.argmin(distances)]

        point = centers[index].astype(float)

        # Approximate vehicle position above ground.
        point[1] += 0.5

        points.append(tuple(point))

    return points


def run_tests(tracker, points):
    tests = 0
    failures = []

    def check(name, source, expected, position):
        nonlocal tests

        tracker.reset(source)
        result = tracker.update(position)

        tests += 1

        if result != expected:
            failures.append({
                "test": name,
                "source": source,
                "expected": expected,
                "actual": result,
                "position": position
            })

    # Every segment.
    for sid, point in enumerate(points):
        check("membership", sid, sid, point)

    # Every directed connection.
    for source, targets in enumerate(tracker.forward):
        for target in targets:
            check(
                "forward",
                source,
                target,
                points[target]
            )

    # Backward movement.
    for source, targets in enumerate(tracker.backward):
        for target in targets:
            check(
                "backward",
                source,
                target,
                points[target]
            )

    # Airborne positions 10m and 20m above ground.
    for sid, (x, y, z) in enumerate(points):
        for height in (10, 20):
            check(
                f"airborne_{height}m",
                sid,
                sid,
                (x, y + height, z)
            )

    # Outside known track.
    check(
        "outside",
        tracker.start_segment,
        None,
        (-10000, 0, -10000)
    )

    print("Total tests:", tests)
    print("Passed:", tests - len(failures))
    print("Failed:", len(failures))

    for failure in failures:
        print(failure)

    assert not failures, f"{len(failures)} segment tracker checks failed"


def benchmark(tracker, points, count):
    transitions = [
        (source, target)
        for source, targets in enumerate(tracker.forward)
        for target in targets
    ]

    cases = {
        "Same segment": [
            (i, p) for i, p in enumerate(points)
        ],
        "Forward transition": [
            (a, points[b]) for a, b in transitions
        ],
        "Outside track": [
            (i, (-10000, 0, -10000))
            for i in range(len(points))
        ],
        "Airborne": [
            (i, (x, y + 20, z))
            for i, (x, y, z) in enumerate(points)
        ]
    }

    for name, samples in cases.items():
        timings = np.empty(count)
        checks = np.empty(count)

        for i in range(count):
            source, position = samples[i % len(samples)]

            tracker.reset(source)

            start = time.perf_counter_ns()
            tracker.update(position)
            end = time.perf_counter_ns()

            timings[i] = (end - start) / 1000
            checks[i] = tracker.last_checks

        print()
        print(name)
        print(f"Mean:       {timings.mean():.2f} us")
        print(f"Median:     {np.median(timings):.2f} us")
        print(f"P95:        {np.percentile(timings, 95):.2f} us")
        print(f"P99:        {np.percentile(timings, 99):.2f} us")
        print(f"Updates/s:  {1e6 / timings.mean():,.0f}")
        print(f"Avg checks: {checks.mean():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("track_directory")
    parser.add_argument(
        "--iterations",
        type=int,
        default=100_000
    )

    args = parser.parse_args()

    root = Path(args.track_directory)
    tracker = SegmentTracker(root)

    points = load_test_points(root, tracker)

    run_tests(tracker, points)
    benchmark(tracker, points, args.iterations)
