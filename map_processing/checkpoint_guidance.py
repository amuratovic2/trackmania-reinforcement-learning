"""Describe the next mandatory checkpoint using prepared track geometry."""

import json
from dataclasses import dataclass

import numpy as np

from map_processing.virtual_checkpoints import road_cross_section


CHECKPOINT_FIELDS = (
    "checkpoint_center_x", "checkpoint_center_y", "checkpoint_center_z",
    "checkpoint_route_distance", "checkpoint_left", "checkpoint_right",
    "checkpoint_top",
)


@dataclass
class CheckpointOpening:
    center: np.ndarray
    distance: float
    extents: tuple[float, float, float]


def project_gate(road, center, forward):
    """Locate the gate plane on the fitted route, including jump connections."""
    along = (center - road.starts) @ forward
    step = road.vectors @ forward
    fractions = np.divide(along, step, out=np.zeros_like(along), where=abs(step) > 1e-6)
    crosses = (abs(step) > 1e-6) & (fractions >= 0) & (fractions <= 1)
    if not crosses.any():
        delta = center - road.starts
        fractions = np.einsum("ij,ij->i", delta, road.vectors) / np.maximum(road.lengths**2, 1e-9)
        fractions = np.clip(fractions, 0, 1)
        crosses = np.ones(len(fractions), dtype=bool)
    points = road.starts + fractions[:, None] * road.vectors
    index = np.argmin(np.where(crosses, np.linalg.norm(points - center, axis=1), np.inf))
    return points[index], float(road.distances[index] + fractions[index] * road.lengths[index])


class CheckpointGuidance:
    def __init__(self, root, road, world):
        waypoints = json.loads((root / "waypoints.json").read_text())
        objects = json.loads((root / "objects.json").read_text())
        object_ids = {obj["label"].split(" dir=", 1)[0]: obj["index"] for obj in objects}
        self.road = road
        self.openings = []
        with np.load(root / "geometry_enriched.npz") as mesh:
            triangles = mesh["triangles"]
            owners = mesh["objects"]
            drivable = mesh["drivable_candidate"]
        for waypoint in waypoints:
            if waypoint["type"] != "Checkpoint":
                continue
            name = waypoint["block_name"]
            grid = ", ".join(map(str, waypoint["grid_coord"]))
            object_id = object_ids.get(f"{name}@({grid})")
            owned = owners == object_id if object_id is not None else np.zeros(len(owners), dtype=bool)
            center = np.asarray(waypoint["anchor"], dtype=np.float64)
            forward = np.asarray(waypoint["forward_candidate"] or (0, 0, 0), dtype=np.float64)
            forward[1] = 0.0
            if np.linalg.norm(forward) < 1e-6:
                index = np.argmin(np.linalg.norm(road.starts - center, axis=1))
                forward[[0, 2]] = road.horizontal[index]
            forward /= max(np.linalg.norm(forward), 1e-6)
            right = np.cross((0, 1, 0), forward)
            extents = (0.0, 0.0, 0.0)
            ring = "CheckpointRing" in name
            if ring and owned.any():
                # Estimate the ring opening from the inner rim of its mesh.
                points = triangles[owned].reshape(-1, 3)
                axes = np.stack((right, (0, 1, 0), forward))
                local = points @ axes.T
                midpoint = (local.min(axis=0) + local.max(axis=0)) / 2
                center = midpoint @ axes
                radius = float(np.linalg.norm(local[:, :2] - midpoint[:2], axis=1).min())
                extents = (radius, radius, radius)

            route_position, distance = project_gate(road, center, forward)
            if not ring:
                center[1] = route_position[1]
                surface = triangles[owned & drivable]
                if len(surface):
                    try:
                        left_edge, right_edge = road_cross_section(surface, (*center, forward[0], forward[2]))
                    except ValueError:
                        pass
                    else:
                        center += (left_edge + right_edge) / 2 * right
                        width = (right_edge - left_edge) / 2
                        up = np.array([0.0, 1.0, 0.0])
                        ceiling = world.raycast(center + 0.1 * up, center + 50 * up)
                        top = 0.0
                        if ceiling is not None and owners[ceiling.triangle_id] == object_id:
                            top = (ceiling.position[1] - center[1]) / 2
                            center += top * up
                        extents = (width, width, top)
            self.openings.append(CheckpointOpening(center, distance, extents))
        self.openings.sort(key=lambda opening: opening.distance)

    def observation(self, checkpoint_count, position, rotation):
        if checkpoint_count >= len(self.openings):
            return (0.0,) * len(CHECKPOINT_FIELDS)
        opening = self.openings[checkpoint_count]
        road_distance = self.road.previous_distance
        distance = (opening.distance - road_distance) / 256.0 if road_distance is not None else 0.0
        center = rotation.T @ (opening.center - position) / 256.0
        return (*center, distance, *(extent / 128.0 for extent in opening.extents))
