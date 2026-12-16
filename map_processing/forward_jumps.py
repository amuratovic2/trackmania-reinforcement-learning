import argparse
import json
import time

from collections import Counter, deque
from pathlib import Path

import numpy as np

from map_processing.collision_query import probe_ground
from map_processing.track_explorer import TrackExplorer
from map_processing.surface_portals import group_portals
from map_processing.surface_boundary import has_obstacle


# Effective vertical acceleration measured in clean A01 and A03 flights.
GRAVITY = 25.0

SPEEDS_KMH = range(50, 351, 10)
HEADINGS = (0, -15, 15, -30, 30, -45, 45)

MAX_FLIGHT_TIME = 3.0
MAX_SEGMENT_LENGTH = 2.0

BODY_OFFSET = 0.8
LOWER_OFFSET = 0.2

MIN_JUMP_DISTANCE = 4.0


def rotate_direction(direction, degrees):
    angle = np.radians(degrees)

    x, _, z = direction

    return np.array([
        x * np.cos(angle) - z * np.sin(angle),
        0.0,
        x * np.sin(angle) + z * np.cos(angle)
    ])


def ground_probe(world, position, tolerance=0.75):
    hit = probe_ground(world, position, tolerance)

    if hit is None or hit.normal[1] < 0.5:
        return None

    return hit


def prepare_launch(world, sample, direction):
    edge = np.asarray(sample["position"], dtype=float)

    normal = np.asarray(sample["normal"], dtype=float)

    gradient = (
        -np.dot(normal, direction)
        / max(normal[1], 0.1)
    )

    # Measure actual ground behind the edge.
    approach = []

    for distance in (3.0, 2.0, 1.0, 0.0):
        expected = edge - direction * distance
        expected[1] -= gradient * distance

        hit = ground_probe(world, expected, 1.25)

        if hit is None:
            return None

        approach.append(hit.position.copy())

    approach = np.asarray(approach)

    for a, b in zip(approach, approach[1:]):
        if has_obstacle(world, a, b):
            return None

    # Measure actual launch slope over the final
    # part of the approach.
    local_gradient = (
        approach[-1, 1] - approach[-3, 1]
    ) / 2.0

    if abs(local_gradient) > np.tan(np.radians(60)):
        return None

    lip = approach[-1].copy()

    # Refine the takeoff position at sub-grid resolution.
    found_edge = False

    for distance in np.arange(0.25, 2.01, 0.25):
        expected = approach[-1] + direction * distance
        expected[1] += local_gradient * distance

        hit = ground_probe(world, expected)

        if hit is None:
            if has_obstacle(world, lip, expected):
                return None

            found_edge = True
            break

        if has_obstacle(world, lip, hit.position):
            return None

        lip = hit.position.copy()

    if not found_edge:
        return None

    velocity_direction = direction.copy()
    velocity_direction[1] = local_gradient

    velocity_direction /= np.linalg.norm(
        velocity_direction
    )

    return lip, velocity_direction


def simulate_flight(world, launch, velocity):
    gravity = np.array([0.0, -GRAVITY, 0.0])

    position = launch + [0, LOWER_OFFSET, 0]
    velocity = velocity.copy()

    elapsed = 0.0
    trajectory = [position.copy()]

    while elapsed < MAX_FLIGHT_TIME:
        speed = np.linalg.norm(velocity)

        dt = min(
            0.05,
            MAX_SEGMENT_LENGTH / max(speed + 1.0, 1.0),
            MAX_FLIGHT_TIME - elapsed
        )

        if dt < 1e-7:
            break

        next_position = (
            position
            + velocity * dt
            + 0.5 * gravity * dt**2
        )

        next_velocity = velocity + gravity * dt

        # Lower probe detects terrain contact.
        lower_hit = world.raycast(
            position, next_position
        )

        # Upper probe detects obstacles and undersides.
        offset = np.array([
            0, BODY_OFFSET - LOWER_OFFSET, 0
        ])

        upper_hit = world.raycast(
            position + offset,
            next_position + offset
        )

        if upper_hit is not None:
            if (
                lower_hit is None
                or upper_hit.distance <= lower_hit.distance
            ):
                return None, "body_collision"

        if lower_hit is not None:
            trajectory.append(lower_hit.position.copy())

            if lower_hit.normal[1] < 0.5:
                return None, "wall_collision"

            # A car can move upward while approaching an uphill landing.
            if np.dot(
                next_velocity, lower_hit.normal
            ) >= 0:
                return None, "invalid_contact"

            horizontal_distance = np.linalg.norm(
                (lower_hit.position - launch)[[0, 2]]
            )

            if horizontal_distance < MIN_JUMP_DISTANCE:
                return None, "short_flight"

            return {
                "landing": lower_hit.position.copy(),
                "normal": lower_hit.normal.copy(),
                "velocity": next_velocity.copy(),
                "distance": float(horizontal_distance),
                "duration": float(elapsed + dt),
                "trajectory": np.asarray(trajectory)
            }, "landing"

        position = next_position
        velocity = next_velocity
        elapsed += dt

        trajectory.append(position.copy())

    return None, "timeout"


def validate_landing(explorer, flight, categories):
    landing = flight["landing"]
    normal = flight["normal"]

    direction = flight["velocity"].copy()
    direction[1] = 0

    speed = np.linalg.norm(direction)

    if speed < 0.1:
        return None

    direction /= speed

    lateral = np.array([
        -direction[2], 0, direction[0]
    ])

    # Lightweight landing footprint approximation.
    offsets = (
        direction * 2.0,
        lateral * 1.0,
        -lateral * 1.0
    )

    for offset in offsets:
        expected = landing + offset

        expected[1] -= (
            np.dot(normal, offset)
            / max(normal[1], 0.1)
        )

        hit = ground_probe(
            explorer.world, expected
        )

        if hit is None:
            return None

        if has_obstacle(
            explorer.world, landing, hit.position
        ):
            return None

    clearance = explorer.world.overhead_clearance(
        landing, max_height=3.0
    )

    if clearance < 1.5:
        return None

    # Associate landing with the existing 3D graph.
    distances, indices = explorer.tree.query(
        landing, k=8
    )

    for distance, node in zip(
        np.atleast_1d(distances),
        np.atleast_1d(indices)
    ):
        node = int(node)

        if distance > explorer.spacing * 1.25:
            continue

        component = int(explorer.labels[node])

        if categories[component] != 2:
            continue

        # Avoid associating a landing with another
        # vertically separated layer.
        if abs(
            explorer.positions[node, 1] - landing[1]
        ) > 1.5:
            continue

        if not explorer.world.segment_clear(
            landing + [0, 0.5, 0],
            explorer.positions[node] + [0, 0.5, 0]
        ):
            continue

        return node, component

    return None


def accepted_flights(explorer, sample, component, categories, stats):
    forward = np.asarray(
        sample["direction"], dtype=float
    )

    for heading in HEADINGS:
        direction = rotate_direction(
            forward, heading
        )

        stats["launch_checks"] += 1

        prepared = prepare_launch(
            explorer.world,
            sample,
            direction
        )

        if prepared is None:
            stats["invalid_launch"] += 1
            continue

        launch, velocity_direction = prepared

        for speed in SPEEDS_KMH:
            stats["simulated_flights"] += 1

            velocity = (
                velocity_direction * speed / 3.6
            )

            flight, status = simulate_flight(
                explorer.world,
                launch,
                velocity
            )

            stats[status] += 1

            if flight is None:
                continue

            landing = validate_landing(
                explorer, flight, categories
            )

            if landing is None:
                stats["invalid_landing"] += 1
                continue

            target_node, target_component = landing

            # First version connects separate
            # surface components.
            if target_component == component:
                stats["same_component"] += 1
                continue

            stats["accepted_flights"] += 1

            yield launch, flight, target_node, target_component, heading, speed


def save_jump_results(root, explorer, discovered, corridors, stats, portal_count, sample_count, begin):
    jumps = list(corridors.values())

    pairs = Counter(
        (j["source_component"], j["target_component"])
        for j in jumps
    )

    finish = next(
        w for w in explorer.waypoints
        if w["type"] == "Finish"
    )

    _, finish_node = explorer.tree.query(
        finish["spawn_position"]
    )

    finish_component = int(
        explorer.labels[finish_node]
    )

    report = {
        "start_component": explorer.start_component,
        "finish_component": finish_component,
        "finish_reachable": (
            finish_component in discovered
        ),
        "reachable_components": sorted(discovered),
        "reachable_nodes": int(np.isin(
            explorer.labels, list(discovered)
        ).sum()),
        "analyzed_portals": portal_count,
        "analyzed_samples": sample_count,
        "jump_corridors": len(jumps),
        "statistics": dict(stats),
        "transitions": [
            {
                "source": a,
                "target": b,
                "corridors": count
            }
            for (a, b), count in pairs.most_common()
        ],
        "processing_seconds": round(
            time.perf_counter() - begin, 3
        )
    }

    (root / "forward_jumps.json").write_text(
        json.dumps(jumps, indent=2)
    )

    (root / "forward_jump_report.json").write_text(
        json.dumps(report, indent=2)
    )

    np.savez_compressed(
        root / "forward_reachability.npz",
        reachable_nodes=np.isin(
            explorer.labels, list(discovered)
        ),
        reachable_components=np.array(
            sorted(discovered), dtype=np.int32
        )
    )

    print()
    print(json.dumps(report, indent=2))


def explore(root):
    begin = time.perf_counter()

    root = Path(root)
    explorer = TrackExplorer(root)

    with np.load(root / "surface_filter.npz") as data:
        categories = data["component_categories"]

    queue = deque([explorer.start_component])
    discovered = {explorer.start_component}

    corridors = {}
    stats = Counter()

    portal_count = 0
    sample_count = 0

    while queue:
        component = queue.popleft()

        portals = group_portals(explorer, component)

        print(
            f"Exploring component {component}: "
            f"{len(portals)} portals",
            flush=True
        )

        for portal_index, portal in enumerate(portals):
            portal_count += 1

            for sample in portal["samples"]:
                sample_count += 1

                for launch, flight, target_node, target_component, heading, speed in accepted_flights(
                    explorer, sample, component, categories, stats
                ):
                    landing_cell = tuple(
                        np.floor(
                            flight["landing"] / 8.0
                        ).astype(int)
                    )

                    key = (
                        component,
                        portal_index,
                        int(sample["node_id"]),
                        target_component,
                        landing_cell
                    )

                    record = {
                        "source_component": component,
                        "target_component": target_component,
                        "source_node": int(sample["node_id"]),
                        "target_node": target_node,
                        "portal_index": portal_index,
                        "takeoff": launch.tolist(),
                        "landing": flight["landing"].tolist(),
                        "speed_kmh": speed,
                        "heading": heading,
                        "distance": flight["distance"],
                        "duration": flight["duration"],
                        "trajectory": (
                            flight["trajectory"].tolist()
                        ),
                        "status": "geometric_candidate"
                    }

                    previous = corridors.get(key)

                    # Retain a representative trajectory.
                    if (
                        previous is None
                        or speed < previous["speed_kmh"]
                    ):
                        corridors[key] = record

                    if target_component not in discovered:
                        discovered.add(target_component)
                        queue.append(target_component)

                        print(
                            f"  Discovered component "
                            f"{target_component}",
                            flush=True
                        )

    save_jump_results(root, explorer, discovered, corridors, stats, portal_count, sample_count, begin)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()

    explore(args.track_directory)
