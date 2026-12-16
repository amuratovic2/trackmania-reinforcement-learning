import argparse
import json
import time

from pathlib import Path
from collections import deque

import numpy as np
from shapely.geometry import shape, Point

from reward_system.config import TOTAL_PROGRESS_REWARD


def traverse(origin, links):
    visited = {origin}
    queue = deque([origin])

    while queue:
        sid = queue.popleft()

        for target in links[sid]:
            if target not in visited:
                visited.add(target)
                queue.append(target)

    return visited


def topological_sort(nodes, forward):
    indegree = {sid: 0 for sid in nodes}

    for sid in nodes:
        for target in forward[sid]:
            if target in nodes:
                indegree[target] += 1

    queue = deque(sorted(
        sid for sid in nodes
        if indegree[sid] == 0
    ))

    order = []

    while queue:
        sid = queue.popleft()
        order.append(sid)

        for target in forward[sid]:
            if target not in nodes:
                continue

            indegree[target] -= 1

            if indegree[target] == 0:
                queue.append(target)

    if len(order) != len(nodes):
        raise RuntimeError(
            "Segment graph contains directed cycles"
        )

    return order


def find_finish_segment(segments, waypoints, reachable):
    finish = next(
        w for w in waypoints
        if w["type"] == "Finish"
    )

    x, y, z = finish["spawn_position"]
    point = Point(x, z)

    candidates = []

    for sid in reachable:
        s = segments[sid]

        vertical_distance = max(
            s["y_min"] - y,
            y - s["y_max"],
            0.0
        )

        horizontal_distance = shape(
            s["geometry"]
        ).distance(point)

        distance = np.hypot(
            horizontal_distance,
            vertical_distance
        )

        candidates.append((distance, sid))

    distance, sid = min(candidates)

    print(f"Finish segment: {sid}")
    print(f"Finish polygon distance: {distance:.2f}m")

    if distance > 64.0:
        raise RuntimeError(
            "Finish is too far from segment geometry"
        )

    if distance > 8.0:
        print(
            "Warning: Finish is outside the driving surface. "
            "Using nearest reachable segment as finish approach."
        )

    return sid


def compile_rewards(root):
    begin = time.perf_counter()

    data = json.loads(
        (root / "segment_graph.json").read_text()
    )

    waypoints = json.loads(
        (root / "waypoints.json").read_text()
    )

    segments = sorted(
        data["segments"],
        key=lambda s: s["id"]
    )

    start = data["start_segment"]

    forward = [s["next"] for s in segments]
    backward = [s["previous"] for s in segments]

    reachable = traverse(start, forward)

    finish = find_finish_segment(
        segments, waypoints, reachable
    )

    if start == finish:
        raise RuntimeError(
            "Start and finish share the same segment"
        )

    can_finish = traverse(finish, backward)

    # Segments on at least one start-to-finish path.
    valid = reachable & can_finish

    dead_ends = reachable - valid

    order = topological_sort(
        reachable, forward
    )

    # Longest topological prefix.
    depth = np.zeros(
        len(segments), dtype=np.int32
    )

    for sid in order:
        if sid not in valid:
            continue

        for target in forward[sid]:
            if target in valid:
                depth[target] = max(
                    depth[target],
                    depth[sid] + 1
                )

    total_depth = int(depth[finish])

    if total_depth <= 0:
        raise RuntimeError(
            "Invalid start-to-finish depth"
        )

    progress = np.zeros(
        len(segments), dtype=np.float64
    )

    for sid in valid:
        progress[sid] = (
            depth[sid] / total_depth
            * TOTAL_PROGRESS_REWARD
        )

    # Dead ends inherit progress from their
    # entry points without generating extra reward.
    for sid in order:
        if sid not in dead_ends:
            continue

        parents = [
            p for p in backward[sid]
            if p in reachable
        ]

        if parents:
            progress[sid] = min(
                progress[p] for p in parents
            )

    # Validate monotonic progress on valid routes.
    for sid in valid:
        for target in forward[sid]:
            if target not in valid:
                continue

            if progress[target] <= progress[sid]:
                raise RuntimeError(
                    f"Invalid progress: {sid} -> {target}"
                )

    # Segments behind the start are neutral.
    progress[start] = 0.0
    progress[finish] = TOTAL_PROGRESS_REWARD

    valid_mask = np.array([
        sid in valid
        for sid in range(len(segments))
    ])

    np.savez_compressed(
        root / "reward_values.npz",
        progress=progress,
        valid_mask=valid_mask,
        start_segment=np.int32(start),
        finish_segment=np.int32(finish)
    )

    output = {
        "start_segment": start,
        "finish_segment": finish,
        "total_segments": len(segments),
        "valid_segments": len(valid),
        "dead_end_segments": sorted(dead_ends),
        "unreachable_segments": sorted(
            set(range(len(segments))) - reachable
        ),
        "main_route_depth": total_depth,
        "progress_values": [
            {
                "segment": sid,
                "progress": round(float(value), 6),
                "valid_route": sid in valid
            }
            for sid, value in enumerate(progress)
        ]
    }

    (root / "reward_values.json").write_text(
        json.dumps(output, indent=2)
    )

    print()
    print(f"Start segment: {start}")
    print(f"Total segments: {len(segments)}")
    print(f"Valid route segments: {len(valid)}")
    print(f"Dead-end segments: {len(dead_ends)}")
    print(f"Longest route depth: {total_depth}")
    print(f"Start progress: {progress[start]:.2f}")
    print(f"Finish progress: {progress[finish]:.2f}")

    print()
    print("Processing time:",
          round(time.perf_counter() - begin, 3), "s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()

    compile_rewards(Path(args.track_directory))
