"""Reconstruct ordered route legs from the prepared navigation graph."""
import json

import numpy as np
from scipy.sparse.csgraph import dijkstra

from map_processing.distance_field import build_graph
from map_processing.surface_boundary import has_obstacle


def route_legs(root, *, prefer_interior=False, collision_world=None, road_mask=None):
    with np.load(root / "exploration_graph.npz") as data:
        positions, edges = data["positions"], data["edges"]
        labels = data["component_ids"]
        spacing = float(data["spacing"])
    with np.load(root / "forward_reachability.npz") as data:
        reachable = data["reachable_nodes"]
    segment_graph = root / "segment_graph.json"
    connections = None
    if segment_graph.is_file():
        connections = json.loads(segment_graph.read_text()).get("platform_connections")
    if connections is None:
        jumps = json.loads((root / "forward_jumps.json").read_text())
        connections = [(jump["source_node"], jump["target_node"]) for jump in jumps]
    if road_mask is not None:
        reachable &= road_mask(positions, labels)
        if not reachable.any():
            raise ValueError("No reachable navigation points inside the road segments.")

    edges = edges[reachable[edges].all(axis=1)]
    if collision_world is not None:
        clear = [not has_obstacle(collision_world, positions[a], positions[b]) for a, b in edges]
        edges = edges[clear]
    graph = build_graph(positions, edges)
    if prefer_interior:
        delta = positions[edges[:, 1]][:, [0, 2]] - positions[edges[:, 0]][:, [0, 2]]
        neighbors = np.zeros((len(positions), 4), dtype=bool)
        for axis in range(2):
            straight = (abs(delta[:, axis]) > spacing * 0.5) & (abs(delta[:, 1 - axis]) < spacing * 0.25)
            a, b = edges[straight].T
            positive = (delta[straight, axis] > 0).astype(int)
            neighbors[a, 2 * axis + positive] = True
            neighbors[b, 2 * axis + 1 - positive] = True
        boundary = np.flatnonzero(reachable & ~neighbors.all(axis=1))
        if len(boundary):
            clearance = dijkstra(graph, indices=boundary, min_only=True) + spacing / 2
            rows = np.repeat(np.arange(len(positions)), np.diff(graph.indptr))
            edge_clearance = (clearance[rows] + clearance[graph.indices]) / 2
            graph.data *= 1 + 3 / (1 + edge_clearance / spacing)
    graph = graph.tolil()
    jump_edges = set()
    for source, target in connections:
        if reachable[source] and reachable[target]:
            length = np.linalg.norm(positions[source] - positions[target])
            graph[source, target] = length * (4 if prefer_interior else 1)
            jump_edges.add((source, target))
    graph = graph.tocsr()

    waypoints = json.loads((root / "waypoints.json").read_text())
    nodes = np.flatnonzero(reachable)

    def nearest(point):
        return nodes[np.argmin(np.linalg.norm(positions[nodes] - point, axis=1))]

    start = nearest(next(w["spawn_position"] for w in waypoints if w["type"] == "Start"))
    distances = dijkstra(graph, indices=start)
    checkpoints = [
        nearest(w["spawn_position"] or w["anchor"])
        for w in waypoints if w["type"] == "Checkpoint"
    ]
    finishes = [nearest(w["anchor"]) for w in waypoints if w["type"] == "Finish"]
    gates = [start, *sorted(checkpoints, key=distances.__getitem__),
             min(finishes, key=distances.__getitem__)]

    for source, target in zip(gates, gates[1:]):
        distances, predecessors = dijkstra(graph, indices=source, return_predecessors=True)
        if not np.isfinite(distances[target]):
            raise ValueError("No geometry route connects the track waypoints.")
        path = [target]
        while path[-1] != source:
            path.append(predecessors[path[-1]])
        path.reverse()

        yield positions[path], labels[path], [
            i for i, edge in enumerate(zip(path, path[1:])) if edge in jump_edges
        ]
