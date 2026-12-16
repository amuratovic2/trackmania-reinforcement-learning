import numpy as np


PROBE_STEP = 0.5
GROUND_TOLERANCE = 0.75

OBSTACLE_HEIGHTS = (
    0.15,
    0.35,
    0.65,
    1.2,
    1.8
)

EDGE_LOOKAHEAD = 2.0


def surface_gradient(normal, direction):
    return -np.dot(
        normal[[0, 2]],
        direction[[0, 2]]
    ) / max(float(normal[1]), 0.1)


def has_obstacle(world, start, end):
    for height in OBSTACLE_HEIGHTS:
        offset = np.array([0, height, 0])

        if not world.segment_clear(
            start + offset,
            end + offset
        ):
            return True

    return False


def inspect_direction(
    world, position, normal, direction, distance
):
    last_ground = position.astype(float).copy()
    last_normal = normal.astype(float).copy()

    blocked = False
    previous_distance = 0.0

    for d in np.arange(
        PROBE_STEP,
        distance + 0.01,
        PROBE_STEP
    ):
        step = d - previous_distance

        gradient = surface_gradient(
            last_normal,
            direction
        )

        expected = last_ground + direction * step
        expected[1] += gradient * step

        hit = world.raycast(
            expected + [0, GROUND_TOLERANCE, 0],
            expected - [0, GROUND_TOLERANCE, 0]
        )

        supported = (
            hit is not None
            and hit.normal[1] >= 0.5
        )

        target = hit.position if supported else expected

        if not blocked:
            blocked = has_obstacle(
                world,
                last_ground,
                target
            )

        if not supported:

            # Check slightly beyond the detected edge.
            # A wall may sit just outside the final
            # supported ground sample.
            beyond = (
                expected + direction * EDGE_LOOKAHEAD
            )

            beyond[1] += gradient * EDGE_LOOKAHEAD

            if not blocked:
                blocked = has_obstacle(
                    world,
                    last_ground,
                    beyond
                )

            return {
                "edge_position": last_ground.copy(),
                "first_unsupported": expected,
                "blocked": blocked,
                "distance": float(d)
            }

        last_ground = hit.position.copy()
        last_normal = hit.normal.copy()

        previous_distance = d

    return None
