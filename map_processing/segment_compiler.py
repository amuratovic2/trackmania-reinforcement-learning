import argparse
import json
import time

from collections import defaultdict
from pathlib import Path

import numpy as np

from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union

from map_processing.distance_field import (
    load_track,
    build_adjacency,
    build_surface_triangles
)
from map_processing.jump_connections import platform_transitions


SEGMENT_LENGTH = 32.0
EPSILON = 1e-7


def clip_polygon(vertices, level, keep_above):
    result = []

    for a, b in zip(
        vertices, np.roll(vertices, -1, axis=0)
    ):
        inside_a = (
            a[3] >= level if keep_above
            else a[3] <= level
        )

        inside_b = (
            b[3] >= level if keep_above
            else b[3] <= level
        )

        if inside_a:
            result.append(a)

        if inside_a != inside_b:
            t = (level - a[3]) / (b[3] - a[3])
            result.append(a + t * (b - a))

    return np.asarray(result)


def edge_key(a, b, component):
    a = tuple(np.round(a[:3], 5))
    b = tuple(np.round(b[:3], 5))

    if a == b:
        return None

    return (component, *sorted((a, b)))


def split_surface_triangles(triangles, positions, distance, labels, length):
    pieces = []
    shared_edges = defaultdict(list)
    node_pieces = defaultdict(set)

    # Split every navigation triangle into
    # longitudinal bands.
    for triangle in triangles:
        values = distance[triangle]

        if not np.all(np.isfinite(values)):
            continue

        vertices = np.column_stack([
            positions[triangle], values
        ])

        component = int(labels[triangle[0]])

        first = int(np.floor(values.min() / length))
        last = int(np.floor(values.max() / length))

        for level in range(first, last + 1):
            low = level * length
            high = low + length

            poly = clip_polygon(
                vertices, low, True
            )

            if len(poly) < 3:
                continue

            poly = clip_polygon(
                poly, high, False
            )

            if len(poly) < 3:
                continue

            shape = Polygon(poly[:, [0, 2]])

            if shape.area < EPSILON:
                continue

            index = len(pieces)

            pieces.append({
                "component": component,
                "level": level,
                "vertices": poly[:, :3],
                "shape": shape
            })

            for a, b in zip(
                poly, np.roll(poly, -1, axis=0)
            ):
                key = edge_key(a, b, component)

                if key is not None:
                    shared_edges[key].append(index)

            for node in triangle:
                if (
                    low <= distance[node] <= high
                ):
                    node_pieces[int(node)].add(index)
    return pieces, shared_edges, node_pieces


def merge_surface_pieces(pieces, shared_edges):
    # Merge physically connected pieces
    # belonging to the same longitudinal band.
    parent = list(range(len(pieces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]

        return i

    def union(a, b):
        a, b = find(a), find(b)

        if a != b:
            parent[b] = a

    for indices in shared_edges.values():
        for i, a in enumerate(indices):
            for b in indices[i + 1:]:
                if pieces[a]["level"] == pieces[b]["level"]:
                    union(a, b)

    groups = defaultdict(list)

    for i in range(len(pieces)):
        groups[find(i)].append(i)

    segments = []
    piece_to_segment = {}

    for indices in groups.values():
        first = pieces[indices[0]]

        shape = unary_union([
            pieces[i]["shape"]
            for i in indices
        ])

        # Fill small internal holes.
        polygons = (
            [shape]
            if shape.geom_type == "Polygon"
            else list(shape.geoms)
        )

        repaired = []

        for polygon in polygons:
            if polygon.geom_type != "Polygon":
                continue

            holes = [
                ring for ring in polygon.interiors
                if Polygon(ring).area > 32.0
            ]

            repaired.append(
                Polygon(polygon.exterior, holes)
            )

        shape = unary_union(repaired)

        segment_id = len(segments)

        vertices = np.concatenate([
            pieces[i]["vertices"]
            for i in indices
        ])

        for i in indices:
            piece_to_segment[i] = segment_id

        segments.append({
            "id": segment_id,
            "component_id": first["component"],
            "level": first["level"],
            "geometry": mapping(shape),
            "bounds": list(shape.bounds),
            "y_min": float(vertices[:, 1].min()),
            "y_max": float(vertices[:, 1].max()),
            "area": float(shape.area),
            "next": [],
            "previous": []
        })
    return segments, piece_to_segment


def connect_segments(segments, shared_edges, piece_to_segment, node_pieces, distance, length, transitions):
    def connect(a, b):
        if a == b:
            return

        if b not in segments[a]["next"]:
            segments[a]["next"].append(b)

        if a not in segments[b]["previous"]:
            segments[b]["previous"].append(a)

    # Connect adjacent longitudinal segments.
    for indices in shared_edges.values():
        ids = sorted({
            piece_to_segment[i]
            for i in indices
        })

        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                la = segments[a]["level"]
                lb = segments[b]["level"]

                if la < lb:
                    connect(a, b)
                elif lb < la:
                    connect(b, a)

    def segment_for_node(node):
        level = int(np.floor(distance[node] / length))

        candidates = sorted({
            piece_to_segment[i]
            for i in node_pieces.get(node, ())
        })

        for sid in candidates:
            if segments[sid]["level"] == level:
                return sid

        if candidates:
            return candidates[0]

        return None

    # Add directed connections across jumps.
    jump_links = set()
    unresolved_jumps = []

    connections = sorted({(source, target) for source, target, _ in transitions})
    for i, (source, target, launch_nodes) in enumerate(transitions):
        launch_segments = {
            segment_for_node(node) for node in (*launch_nodes, source)
        } - {None}
        b = segment_for_node(target)

        if not launch_segments or b is None:
            unresolved_jumps.append(i)
            continue

        for a in sorted(launch_segments):
            if a != b:
                connect(a, b)
                jump_links.add((a, b))
    return connections, jump_links, unresolved_jumps


def save_segment_mesh(root, pieces, piece_to_segment):
    # Save original 3D pieces for visualization.
    mesh_vertices = []
    mesh_faces = []
    mesh_ids = []

    for i, piece in enumerate(pieces):
        poly = piece["vertices"]
        offset = len(mesh_vertices)

        mesh_vertices.extend(poly)

        for j in range(1, len(poly) - 1):
            mesh_faces.append([
                3, offset, offset + j, offset + j + 1
            ])

            mesh_ids.append(piece_to_segment[i])

    np.savez_compressed(
        root / "segment_mesh.npz",
        vertices=np.asarray(
            mesh_vertices, dtype=np.float32
        ),
        faces=np.asarray(
            mesh_faces, dtype=np.int32
        ).ravel(),
        segment_ids=np.asarray(
            mesh_ids, dtype=np.int32
        )
    )


def compile_segments(root, length):
    begin = time.perf_counter()

    (
        positions, edges, labels, grid,
        reachable, jumps, waypoints, spacing
    ) = load_track(root)

    with np.load(root / "gate_distance_field.npz") as data:
        distance = data["distance"].astype(float)

    adjacency = build_adjacency(
        edges, len(positions)
    )

    triangles = build_surface_triangles(
        edges, grid, adjacency
    )

    pieces, shared_edges, node_pieces = split_surface_triangles(
        triangles, positions, distance, labels, length
    )

    segments, piece_to_segment = merge_surface_pieces(pieces, shared_edges)

    transitions = platform_transitions(root, jumps, positions, labels, reachable, spacing)
    connections, jump_links, unresolved_jumps = connect_segments(
        segments, shared_edges, piece_to_segment, node_pieces, distance, length, transitions
    )

    # Identify the initial segment.
    start = next(
        w for w in waypoints
        if w["type"] == "Start"
    )

    start_pos = np.asarray(start["spawn_position"])

    active = np.flatnonzero(reachable)

    start_node = int(active[np.argmin(
        np.linalg.norm(
            positions[active] - start_pos,
            axis=1
        )
    )])


    from shapely.geometry import Point, shape

    spawn_point = Point(
        float(start_pos[0]),
        float(start_pos[2])
    )

    start_component = int(labels[start_node])

    candidates = [
        seg for seg in segments
        if seg["component_id"] == start_component
        and seg["level"] == 0
    ]

    ranked = sorted(
        (
            shape(seg["geometry"]).distance(spawn_point),
            seg["id"]
        )
        for seg in candidates
    )

    if not ranked:
        raise RuntimeError(
            "No initial segments in start component"
        )

    offset, start_segment = ranked[0]

    print(f"Start node: {start_node}")
    print(f"Start component: {start_component}")
    print(f"Start segment: {start_segment}")
    print(f"Spawn polygon distance: {offset:.3f}m")

    # A diagonal cell can span sqrt(2) times the sample spacing.
    if offset > np.sqrt(2) * spacing:
        raise RuntimeError(
            "Start position too far from segment geometry"
        )

    # Check graph reachability from start.
    visited = {start_segment}
    stack = [start_segment]

    while stack:
        sid = stack.pop()

        for other in segments[sid]["next"]:
            if other not in visited:
                visited.add(other)
                stack.append(other)

    save_segment_mesh(root, pieces, piece_to_segment)

    result = {
        "segment_length": length,
        "start_segment": start_segment,
        "segments": segments,
        "platform_connections": connections,
        "jump_links": sorted(jump_links)
    }

    (root / "segment_graph.json").write_text(
        json.dumps(result, indent=2)
    )

    report = {
        "segment_length": length,
        "total_segments": len(segments),
        "surface_pieces": len(pieces),
        "directed_connections": sum(
            len(s["next"]) for s in segments
        ),
        "branching_segments": sum(
            len(s["next"]) > 1 for s in segments
        ),
        "jump_connections": len(jump_links),
        "unresolved_jumps": unresolved_jumps,
        "start_segment": start_segment,
        "reachable_segments": len(visited),
        "unreachable_segments": sorted(
            set(range(len(segments))) - visited
        ),
        "processing_seconds": round(
            time.perf_counter() - begin, 3
        )
    }

    (root / "segment_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    parser.add_argument(
        "--length", type=float,
        default=SEGMENT_LENGTH
    )

    args = parser.parse_args()

    if args.length <= 0:
        parser.error("Length must be positive")

    compile_segments(
        Path(args.track_directory),
        args.length
    )
