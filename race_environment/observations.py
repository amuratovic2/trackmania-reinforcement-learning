"""Encode telemetry and track geometry for the policy."""

import json
import math

import numpy as np
from shapely import intersects_xy

from map_processing.checkpoint_guidance import CHECKPOINT_FIELDS
from race_environment.telemetry import passed_checkpoint_count, wheel_contacts
from reward_system.config import MAX_EPISODE_SECONDS

DEFAULT_OBSERVATION_OPTIONS = {
    "centerline_guidance": True,
    "compact_observation": True,
    "ignore_road_hits": True,
    "revised_probes": True,
    "extended_road_guidance": True,
    "route_preview_observation": True,
    "route_preview_geometry": True,
    "current_road_edges": True,
    "checkpoint_guidance": True,
}


FAN_ANGLES = np.deg2rad(np.linspace(-75, 75, 7))
REVISED_FAN_ANGLES = np.deg2rad((-75, -50, -25, -10, 0, 10, 25, 50, 75))
CENTRAL_GROUND_LAYOUT = ((0, 0), (15, 0), (40, 0))
HORIZONTAL_RANGE = 65.0
GROUND_LAYOUT = ((0, 0),) + tuple(
    (distance, lateral) for distance in (15, 40, 85) for lateral in (-6, 0, 6)
)
GROUND_ABOVE = 20.0
GROUND_ABOVE_CAR = 0.5
GROUND_BELOW = 40.0
OBSERVATION_OPTIONS = (
    "route_guidance", "centerline_guidance", "revised_probes",
    "extended_road_guidance", "route_preview_observation", "route_preview_geometry",
    "current_road_edges", "checkpoint_guidance", "forward_surface",
    "mask_wheel_contacts", "compact_observation", "ignore_road_hits",
)


def observation_options(config):
    """Read sensor flags from a run, using legacy defaults for missing keys."""
    return {name: config.get(name, False) for name in OBSERVATION_OPTIONS}


class ForwardSurface:
    """Classify a ray hit using geometry and the directed route."""

    def __init__(self, tracker, track_directory):
        self.tracker = tracker
        with np.load(track_directory / "geometry_enriched.npz") as data:
            self.drivable = data["drivable_candidate"]
        with np.load(track_directory / "reward_values.npz") as data:
            valid = data["valid_mask"]
        graph = json.loads((track_directory / "segment_graph.json").read_text())
        hops = math.ceil(HORIZONTAL_RANGE / graph["segment_length"]) + 1
        self.ahead = []
        for segment in range(len(tracker.segments)):
            visited = {segment}
            frontier = visited.copy()
            for _ in range(hops):
                frontier = {target for sid in frontier for target in tracker.forward[sid]} - visited
                if not frontier:
                    break
                visited.update(frontier)
            self.ahead.append(tuple(sid for sid in sorted(visited) if valid[sid]))

    def observation(self, hit):
        if hit is None:
            return 0.0
        if abs(hit.normal[1]) < 0.5:
            return -1.0
        if not self.tracker.localized or not self.drivable[hit.triangle_id]:
            return 0.0
        x, y, z = hit.position
        for sid in self.ahead[self.tracker.current_segment]:
            segment = self.tracker.segments[sid]
            if (segment["y_min"] - 1.0 <= y <= segment["y_max"] + 1.0
                    and intersects_xy(self.tracker.polygons[sid], x, z)):
                return 1.0
        return 0.0


class TrackDirection:
    def __init__(self, tracker, track_directory):
        self.tracker = tracker
        waypoints = json.loads((track_directory / "waypoints.json").read_text())
        self.spawn = next(w["spawn_position"] for w in waypoints if w["type"] == "Start")
        anchors = [polygon.representative_point() for polygon in tracker.polygons]
        anchors = np.array([(point.x, 0.0, point.y) for point in anchors])
        components = [segment["component_id"] for segment in tracker.segments]
        self.targets = []
        for segment, successors in enumerate(tracker.forward):
            targets = []
            for successor in successors:
                onward = tracker.forward[successor]
                target = successor
                if len(onward) == 1 and components[segment] == components[successor] == components[onward[0]]:
                    target = onward[0]
                targets.append(anchors[target])
            self.targets.append(np.asarray(targets).reshape(-1, 3))

    def observation(self, position, forward, right):
        segment = self.tracker.current_segment
        if not self.tracker.localized:
            if segment != self.tracker.start_segment or math.dist(position, self.spawn) > 8.0:
                return (0.0, 0.0, 0.0)
        directions = self.targets[segment] - position
        directions[:, 1] = 0.0
        lengths = np.linalg.norm(directions, axis=1)
        valid = lengths > 2.0
        directions = directions[valid] / lengths[valid, None]
        if not len(directions) or np.any(directions @ directions.T < math.cos(math.radians(45))):
            return (0.0, 0.0, 0.0)
        direction = directions.mean(axis=0)
        direction /= np.linalg.norm(direction)
        return (float(direction @ forward), float(direction @ right), 1.0)


def includes_wheel_contacts(layout):
    return not layout.compact_observation or layout.route_preview_observation


def observation_fields(layout):
    fields = ["velocity_local_x", "velocity_local_y", "velocity_local_z",
              "up_local_x", "up_local_y", "up_local_z"]
    if layout.route_preview_observation:
        fields.extend(f"angular_velocity_local_{axis}" for axis in "xyz")
    if includes_wheel_contacts(layout):
        fields.extend(f"wheel_{i}_contact" for i in range(4))
    fields.extend(("previous_left", "previous_right", "previous_gas",
                   "previous_brake"))
    if not layout.route_preview_observation:
        fields.append("remaining_time")
    fields.extend(f"horizontal_{angle:+.0f}_deg" for angle in np.rad2deg(layout.fan_angles))
    for distance, lateral in layout.ground_layout:
        fields.extend((f"ground_{distance}_{lateral}_height",
                       f"ground_{distance}_{lateral}_hit"))
    if layout.road_guidance is not None:
        fields.extend(layout.road_guidance.observation_fields())
    elif layout.direction is not None:
        fields.extend(("segment_forward", "segment_right", "segment_direction_valid"))
    if layout.forward_surface is not None:
        fields.append("forward_surface")
    if layout.checkpoint_guidance is not None:
        fields.extend(CHECKPOINT_FIELDS)
    return fields

def observation_from_state(layout, state, controls, race_time_ms, *, airborne=False, vehicle=None):
    """Encode a snapshot and the controls applied before it."""
    position, velocity, contacts = (state.position, state.velocity, None) if vehicle is None else vehicle
    position = np.asarray(position, dtype=np.float64)
    rotation = np.asarray(state.rotation_matrix, dtype=np.float64)
    velocity = np.asarray(velocity, dtype=np.float64)
    if not all(np.isfinite(array).all() for array in (position, rotation, velocity)):
        raise RuntimeError("TMNF returned non-finite vehicle dynamics.")

    up = np.array([0., 1., 0.])
    forward = rotation[:, 2].copy()
    forward[1] = 0.0
    if np.linalg.norm(forward) < 1e-6:
        forward = np.cross(rotation[:, 0], up)
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        raise RuntimeError("TMNF returned an invalid orientation.")
    forward /= norm
    right = np.cross(up, forward)

    values = [*(rotation.T @ velocity / 160.0), *(rotation.T @ up)]
    if layout.route_preview_observation:
        angular_speed = np.asarray(state.dyna.current_state.angular_speed, dtype=np.float64)
        if not np.isfinite(angular_speed).all():
            raise RuntimeError("TMNF returned non-finite angular velocity.")
        values.extend(rotation.T @ angular_speed / 10.0)
    if includes_wheel_contacts(layout):
        if layout.mask_wheel_contacts:
            values.extend((1.0,) * 4)
        else:
            values.extend(wheel_contacts(state) if contacts is None else contacts)
    values.extend(controls)
    if not layout.route_preview_observation:
        values.append(1 - race_time_ms / (MAX_EPISODE_SECONDS * 1000))

    origin = position + up
    central_hit = None
    for index, (cosine, sine) in enumerate(zip(layout.fan_cosines, layout.fan_sines)):
        direction = cosine * forward + sine * right
        hit = layout.world.raycast(origin, origin + HORIZONTAL_RANGE * direction)
        if index == len(layout.fan_angles) // 2:
            central_hit = hit
        if hit is None or (layout.horizontal_drivable is not None
                           and layout.horizontal_drivable[hit.triangle_id]):
            values.append(1.0)
        else:
            values.append(hit.distance / HORIZONTAL_RANGE)
    for distance, lateral in layout.ground_layout:
        point = position + distance * forward + lateral * right
        above = GROUND_ABOVE_CAR if (distance, lateral) == (0, 0) else GROUND_ABOVE
        hit = layout.world.raycast(point + above * up, point - GROUND_BELOW * up)
        if hit is None or hit.normal[1] < 0.5:
            values.extend((0.0, 0.0))
        else:
            values.extend(((hit.position[1] - position[1]) / GROUND_BELOW, 1.0))

    if layout.road_guidance is not None:
        values.extend(layout.road_guidance.observation(
            position, forward, velocity, airborne=airborne, rotation=rotation,
        ))
    elif layout.direction is not None:
        values.extend(layout.direction.observation(position, forward, right))
    if layout.forward_surface is not None:
        values.append(layout.forward_surface.observation(central_hit))
    if layout.checkpoint_guidance is not None:
        count = passed_checkpoint_count(state.player_info)
        values.extend(layout.checkpoint_guidance.observation(count, position, rotation))
    return np.clip(np.asarray(values, dtype=np.float32), -1.0, 1.0)
