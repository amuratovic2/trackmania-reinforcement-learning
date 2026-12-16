import numpy as np

from map_processing.collision_query import probe_ground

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


def inspect_direction_raw(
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

        hit = probe_ground(world, expected, GROUND_TOLERANCE)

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


def validate_launch_edge(world, edge, direction):
    approach_length = 6.0
    step = 0.5

    ground = []
    normals = []

    previous = edge.astype(float).copy()

    for d in np.arange(
        0, approach_length + 0.01, step
    ):
        target = edge - direction * d
        target[1] = previous[1]

        hit = probe_ground(world, target, 1.25)
        if hit is None or hit.normal[1] < 0.5:
            return False

        ground.append(hit.position.copy())
        normals.append(hit.normal.copy())

        previous = hit.position

    ground = np.asarray(ground)
    normals = np.asarray(normals)

    # Compare the approach slope with the final
    # section immediately before takeoff.
    gradients = (
        -normals[:, [0, 2]]
        @ direction[[0, 2]]
    ) / np.maximum(normals[:, 1], 0.1)

    angles = np.degrees(np.arctan(gradients))

    approach_angle = np.median(angles[4:])
    edge_angle = np.median(angles[:3])

    # Reject sudden upward transitions at the lip.
    if edge_angle - approach_angle > 20:
        return False

    # Check for abrupt changes in the local profile.
    if np.max(np.abs(np.diff(angles))) > 30:
        return False

    # Check the final approach for obstacles.
    for a, b in zip(ground[1:], ground[:-1]):
        if has_obstacle(world, a, b):
            return False

    # Check the exit using the measured approach
    # profile instead of following the edge upwards.
    origin = ground[4].copy()
    target = edge + direction * 2.0

    horizontal = np.linalg.norm(
        (target - origin)[[0, 2]]
    )

    target[1] = (
        origin[1]
        + horizontal * np.tan(
            np.radians(approach_angle)
        )
    )

    if has_obstacle(world, origin, target):
        return False

    return True


def inspect_direction(
    world, position, normal, direction, distance
):
    result = inspect_direction_raw(
        world, position, normal, direction, distance
    )

    if result is None or result["blocked"]:
        return result

    valid = validate_launch_edge(
        world,
        result["edge_position"],
        direction
    )

    if not valid:
        result["blocked"] = True

    return result
