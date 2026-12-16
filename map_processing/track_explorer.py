import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from map_processing.collision_query import CollisionWorld
from map_processing.surface_boundary import inspect_direction


DIRECTIONS = [
    (1, 0), (-1, 0),
    (0, 1), (0, -1),
    (1, 1), (1, -1),
    (-1, 1), (-1, -1)
]


class TrackExplorer:

    def __init__(self, root):
        self.root = Path(root)

        self.world = CollisionWorld(
            self.root / "geometry_enriched.npz"
        )

        with np.load(
            self.root / "exploration_graph.npz"
        ) as data:
            self.positions = data["positions"]
            self.edges = data["edges"]
            self.labels = data["component_ids"]
            self.sizes = data["component_sizes"]
            self.spacing = float(data["spacing"])

        with np.load(
            self.root / "navigation_samples.npz"
        ) as data:
            self.grid = data["grid_coords"]
            self.normals = data["normals"]

        self.waypoints = json.loads(
            (self.root / "waypoints.json").read_text()
        )

        self.tree = cKDTree(self.positions)

        self.component_nodes = defaultdict(list)

        for i, component in enumerate(self.labels):
            self.component_nodes[int(component)].append(i)

        self.connections = [
            set() for _ in self.positions
        ]

        for i, j in self.edges:
            delta = tuple(self.grid[j] - self.grid[i])

            self.connections[i].add(delta)
            self.connections[j].add(
                tuple(-v for v in delta)
            )

        self.boundary_cache = {}

        self.start_node = self.find_start_node()
        self.start_component = int(
            self.labels[self.start_node]
        )

    def find_start_node(self):
        start = next(
            w for w in self.waypoints
            if w["type"] == "Start"
        )

        distance, index = self.tree.query(
            start["spawn_position"]
        )

        if distance > self.spacing:
            raise RuntimeError(
                f"Start too far from graph: {distance:.2f} m"
            )

        return int(index)

    def find_boundaries(self, component):
        if component in self.boundary_cache:
            return self.boundary_cache[component]

        records = []

        for node_id in self.component_nodes[component]:
            position = self.positions[node_id].astype(float)
            normal = self.normals[node_id]

            for dx, dz in DIRECTIONS:

                if (dx, dz) in self.connections[node_id]:
                    continue

                direction = np.array(
                    [dx, 0, dz], dtype=float
                )

                direction /= np.linalg.norm(direction)

                distance = (
                    self.spacing * np.hypot(dx, dz)
                )

                result = inspect_direction(
                    self.world,
                    position,
                    normal,
                    direction,
                    distance
                )

                if result is None:
                    continue

                records.append({
                    "node_id": node_id,
                    "component_id": component,
                    "position": result["edge_position"],
                    "unsupported": result["first_unsupported"],
                    "direction": direction,
                    "normal": normal,
                    "blocked": result["blocked"]
                })

        self.boundary_cache[component] = records

        return records
