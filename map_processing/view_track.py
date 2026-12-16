import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv

from map_processing.visualization import layer_toggle, set_layer_visibility, triangle_mesh
from map_processing.centerline import road_sections
from map_processing.geometry_filter import road_candidate_object_ids
from map_processing.virtual_checkpoints import find_virtual_checkpoints, gate_edges
from reward_system.virtual_pace import timing_gates


def add_navigation_layers(plotter, root, add_group):
    sample_path = root / "navigation_samples.npz"
    if sample_path.is_file():
        with np.load(sample_path) as data:
            samples = data["positions"]
        if len(samples):
            color = "#43cfff"
            actor = plotter.add_mesh(pv.PolyData(samples), color=color, point_size=4)
            add_group(f"Navigation Samples ({len(samples):,})", [actor], color, False)

    graph_path = root / "exploration_graph.npz"
    if not graph_path.is_file():
        return

    with np.load(graph_path) as data:
        positions = data["positions"]
        edges = data["edges"]
        labels = data["component_ids"]
        sizes = data["component_sizes"]

    palette = np.random.default_rng(42).integers(60, 256, size=(len(sizes), 3), dtype=np.uint8)
    for component, color in zip(np.argsort(sizes)[::-1], (
        (40, 150, 255), (50, 220, 100), (255, 170, 40), (200, 80, 255), (255, 70, 100),
    )):
        palette[component] = color

    if len(positions):
        points = pv.PolyData(positions)
        points["colors"] = palette[labels]
        actor = plotter.add_mesh(points, scalars="colors", rgb=True, point_size=6)
        add_group(f"Components ({len(sizes)})", [actor], "#32cd70", False)

    if len(edges):
        lines = np.column_stack((np.full(len(edges), 2), edges)).ravel()
        mesh = pv.PolyData(positions, lines=lines)
        mesh.cell_data["colors"] = palette[labels[edges[:, 0]]]
        actor = plotter.add_mesh(mesh, scalars="colors", rgb=True, preference="cell", line_width=1.5)
        add_group(f"Graph Edges ({len(edges):,})", [actor], "#ffcc00", False)

    filter_path = root / "surface_filter.npz"
    if filter_path.is_file():
        with np.load(filter_path) as data:
            categories = data["node_categories"]
        for category, name, color in (
            (2, "Primary Surfaces", "#32dc64"),
            (1, "Secondary Surfaces", "#eab308"),
            (0, "Excluded Surfaces", "#ef5350"),
        ):
            mask = categories == category
            if mask.any():
                points = pv.PolyData(positions[mask] + [0, 0.25, 0])
                actor = plotter.add_mesh(points, color=color, point_size=5, render_points_as_spheres=True)
                add_group(f"{name} ({mask.sum():,})", [actor], color, False)


def view(path, *, virtual_checkpoints=False, checkpoint_candidates=False,
         centerline=False, centerline_debug=False):
    path = Path(path)
    root = path.parent
    centerline = centerline or centerline_debug

    plotter = pv.Plotter(
        window_size=(1600, 1000)
    )

    plotter.set_background("#161b22")

    groups = {}

    def add_group(name, actors, color, visible):
        if not actors:
            return
        groups[name] = {
            "actors": actors,
            "color": color,
            "visible": visible
        }

        set_layer_visibility(actors, visible)

    # 1. Track geometry
    with np.load(path) as data:
        triangles = data["triangles"]
        layers = data["layers"]
        noncollidable = data["noncollidable"]
        object_ids = data["objects"]
        drivable = data["drivable_candidate"]

    track_mask = (layers == 0) & ~noncollidable

    for name, mask, color, opacity, visible in (
        ("Track Geometry", track_mask, "#8493a3", 0.35, True),
        ("Drivable Candidates", drivable, "#32cd70", 1.0, False),
        ("Track Structures", track_mask & ~drivable, "#8795a5", 0.7, False),
        ("Terrain", layers == 1, "#677b42", 0.35, False),
        ("Environment", layers == 2, "#586474", 0.3, False),
        ("Non-Collidable Geometry", noncollidable, "#ffb020", 1.0, False),
    ):
        if mask.any():
            actor = plotter.add_mesh(triangle_mesh(triangles[mask]), color=color, opacity=opacity)
            add_group(name, [actor], color, visible)

    objects_path = root / "objects.json"
    if objects_path.exists():
        road_ids = road_candidate_object_ids(objects_path)
        candidates = triangles[track_mask & drivable & np.isin(object_ids, road_ids)]
        if len(candidates):
            actor = plotter.add_mesh(
                triangle_mesh(candidates + [0, 0.06, 0]),
                color="#4ade80",
                name="road_candidates",
            )
            add_group("Road Candidates", [actor], "#4ade80", False)

    # 2. Reachable and other navigation surfaces
    graph_path = root / "exploration_graph.npz"
    reach_path = root / "forward_reachability.npz"
    if graph_path.is_file() and reach_path.is_file():
        with np.load(graph_path) as data:
            positions = data["positions"]

        with np.load(reach_path) as data:
            reachable = data["reachable_nodes"]

        for name, mask, color, visible in (
            ("Reachable Surfaces", reachable, "#32dc64", centerline and not centerline_debug),
            ("Other Surfaces", ~reachable, "#64748b", False)
        ):
            if not mask.any():
                continue
            actor = plotter.add_mesh(
                pv.PolyData(positions[mask] + [0, 0.25, 0]),
                color=color,
                point_size=4,
                render_points_as_spheres=True,
                name=name
            )

            add_group(name, [actor], color, visible)

    # 3. Waypoints
    waypoint_path = root / "waypoints.json"
    waypoints = json.loads(waypoint_path.read_text()) if waypoint_path.is_file() else []

    actors = []

    colors = {
        "start": "#329bff",
        "checkpoint": "#ffcc00",
        "finish": "#ff4040"
    }

    spawn_actors = []
    for i, waypoint in enumerate(waypoints):
        kind = waypoint["type"]
        color = colors.get(kind.lower(), "white")

        center = np.asarray(waypoint["anchor"])
        low = waypoint["bounds_min"]
        high = waypoint["bounds_max"]

        bounds = (
            low[0], high[0],
            low[1], high[1],
            low[2], high[2]
        )

        actors.append(plotter.add_mesh(
            pv.Box(bounds=bounds),
            style="wireframe",
            color=color,
            line_width=2,
            name=f"waypoint_box_{i}"
        ))

        actors.append(plotter.add_mesh(
            pv.Sphere(radius=1.5, center=center),
            color=color,
            name=f"waypoint_center_{i}"
        ))

        actors.append(plotter.add_point_labels(
            [center],
            [f"{kind} {waypoint['block_index']}"],
            text_color=color,
            font_size=12,
            show_points=False,
            shape=None,
            always_visible=True,
            name=f"waypoint_label_{i}"
        ))

        spawn = waypoint.get("spawn_position")
        if spawn is not None:
            spawn_actors.append(plotter.add_mesh(pv.Sphere(radius=2, center=spawn), color="white"))
            forward = waypoint.get("forward_candidate")
            if forward is not None and np.linalg.norm(forward) > 0:
                spawn_actors.append(plotter.add_mesh(
                    pv.Arrow(start=spawn, direction=forward, scale=25), color=color,
                ))

    add_group("Waypoints", actors, "#ffcc00", True)
    add_group("Spawn Positions and Directions", spawn_actors, "#ffffff", False)

    # 4. Jump corridors
    jump_path = root / "forward_jumps.json"
    jumps = json.loads(jump_path.read_text()) if jump_path.is_file() else []

    actors = []

    for i, jump in enumerate(jumps):
        points = np.asarray(jump["trajectory"])

        actors.append(plotter.add_mesh(
            pv.lines_from_points(points).tube(radius=0.4),
            color="#ffcc00",
            name=f"jump_{i}"
        ))

        for key, color in (
            ("takeoff", "#329bff"),
            ("landing", "#32dc64")
        ):
            actors.append(plotter.add_mesh(
                pv.Sphere(
                    radius=1.25,
                    center=jump[key]
                ),
                color=color,
                name=f"jump_{i}_{key}"
            ))

    segment_graph = root / "segment_graph.json"
    connections = []
    if centerline and graph_path.is_file() and segment_graph.is_file():
        connections = json.loads(segment_graph.read_text()).get("platform_connections", [])
    add_group("Jump Corridors", actors, "#ffcc00", not connections)
    if connections:
        with np.load(root / "exploration_graph.npz") as graph:
            positions = graph["positions"]
        color = "#fb923c"
        actors = [
            plotter.add_mesh(
                pv.Line(positions[source] + [0, 0.9, 0], positions[target] + [0, 0.9, 0]),
                color=color, line_width=5, lighting=False,
            )
            for source, target in connections
        ]
        add_group("Platform Connections", actors, color, True)

    # 5. Launch portals
    portal_path = root / "surface_portals.json"
    actors = []

    if portal_path.exists():
        portals = json.loads(portal_path.read_text())

        for i, portal in enumerate(portals):
            points = np.asarray(
                portal["members"]
            ) + [0, 0.5, 0]

            if len(points) == 0:
                continue
            if len(points) == 1:
                actors.append(plotter.add_mesh(
                    pv.PolyData(points), color="#c084fc", point_size=8,
                    render_points_as_spheres=True, name=f"portal_{i}",
                ))
                continue

            actors.append(plotter.add_mesh(
                pv.lines_from_points(points).tube(radius=0.3),
                color="#c084fc",
                name=f"portal_{i}"
            ))

    add_group("Launch Portals", actors, "#c084fc", False)




    # Track segments
    segment_path = root / "segment_mesh.npz"
    actors = []

    segment_report = root / "segment_report.json"
    if segment_path.is_file() and segment_report.is_file():
        with np.load(segment_path) as data:
            vertices = data["vertices"]
            faces = data["faces"]
            ids = data["segment_ids"]

        mesh = pv.PolyData(
            vertices + [0, 0.3, 0],
            faces=faces
        )

        rng = np.random.default_rng(42)

        colors = rng.integers(
            65, 245,
            size=(int(ids.max()) + 1, 3),
            dtype=np.uint8
        )


        report = json.loads(
            segment_report.read_text()
        )

        for sid in report["unreachable_segments"]:
            colors[sid] = [255, 30, 30]

        colors[report["start_segment"]] = [255, 255, 255]

        mesh.cell_data["colors"] = colors[ids]


        actors.append(plotter.add_mesh(
            mesh,
            scalars="colors",
            rgb=True,
            preference="cell",
            lighting=False,
            show_scalar_bar=False,
            name="track_segments"
        ))

    add_group(
        "Track Segments",
        actors,
        "#22d3ee",
        True
    )

    if virtual_checkpoints or checkpoint_candidates:
        checkpoints, rejected = find_virtual_checkpoints(root)
        color = "#f0abfc"
        actors = []
        edges, = gate_edges(root, timing_gates([checkpoints]))
        for index, ((distance, position, direction), (left, right)) in enumerate(zip(checkpoints, edges), 1):
            lateral = np.array([-direction[2], 0.0, direction[0]])
            lateral /= np.linalg.norm(lateral)
            center = position + [0, 0.6, 0]
            actors.append(plotter.add_mesh(
                pv.Line(center + left * lateral, center + right * lateral), color=color, line_width=6,
                name=f"virtual_checkpoint_{index}",
            ))
            actors.append(plotter.add_point_labels(
                [center + [0, 2, 0]], [f"V{index} · {distance:.0f} m"],
                text_color=color, font_size=14, show_points=False,
                always_visible=True, name=f"virtual_checkpoint_label_{index}",
            ))
        if actors:
            add_group("Virtual Checkpoints", actors, color, True)

        if checkpoint_candidates:
            for reason, color in (
                ("Unstable Heading or Grade", "#f87171"),
                ("Sharp Turn Ahead", "#fb923c"),
                ("Near a Jump", "#facc15"),
                ("Spacing Below 200 m", "#94a3b8"),
            ):
                if reason in rejected:
                    actor = plotter.add_mesh(
                        pv.PolyData(np.asarray(rejected[reason]) + [0, 1, 0]),
                        color=color, point_size=8, render_points_as_spheres=True,
                        name=reason,
                    )
                    add_group(reason, [actor], color, True)

    if centerline:
        line_actors, arrow_actors = [], []
        raw_actors = []
        for points, links, raw in road_sections(root, include_raw=True, connect_jumps=True):
            if centerline_debug:
                raw_actors.append(plotter.add_mesh(
                    pv.lines_from_points(raw + [0, 0.24, 0]),
                    color="#fb923c", line_width=3, lighting=False,
                ))
            if not links:
                continue
            links = np.asarray(links)
            lifted = points + [0, 0.35, 0]
            line_actors.append(plotter.add_mesh(
                pv.PolyData(lifted, lines=np.c_[np.full(len(links), 2), links].ravel()),
                color="#67e8f9", line_width=5, lighting=False,
            ))
            starts, ends = links[::6].T
            directions = points[ends] - points[starts]
            lengths = np.linalg.norm(directions, axis=1)
            valid = lengths > 1e-6
            if valid.any():
                arrow_actors.append(plotter.add_arrows(
                    lifted[starts[valid]] + [0, 0.5, 0],
                    directions[valid] / lengths[valid, None], mag=8,
                    color="#e879f9",
                ))
        for label, actors, color in (
            ("Centerline", line_actors, "#67e8f9"),
            ("Road Direction", arrow_actors, "#e879f9"),
        ):
            if actors:
                add_group(label, actors, color, True)
        if raw_actors:
            add_group("Putanja kroz graf", raw_actors, "#fb923c", True)

    add_navigation_layers(plotter, root, add_group)

    # Keep the controls within the window when the optional layers are present.
    order = [
        "Track Geometry",
        "Road Candidates",
        "Reachable Surfaces",
        "Waypoints",
        "Jump Corridors",
        "Track Segments",
        "Launch Portals",
        "Other Surfaces"
    ]

    order = [name for name in order if name in groups]
    order.extend(name for name in groups if name not in order)
    for i, name in enumerate(order):
        group = groups[name]

        column, row = divmod(i, 12)
        x = 15 + column * 250
        y = 20 + (min(12, len(order) - column * 12) - row - 1) * 30

        plotter.add_checkbox_button_widget(
            layer_toggle(group["actors"]),
            value=group["visible"],
            position=(x, y),
            size=23,
            color_on=group["color"]
        )

        plotter.add_text(
            name,
            position=(x + 32, y + 3),
            font_size=10,
            color="white",
            name=f"control_{i}"
        )

    plotter.add_text(
        f"{root.name} | Navigation Overview",
        position="upper_left",
        font_size=12,
        color="white"
    )

    plotter.add_axes()
    plotter.camera.up = (0, 1, 0)
    plotter.reset_camera()
    plotter.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry")
    parser.add_argument("--virtual-checkpoints", action="store_true")
    parser.add_argument("--checkpoint-candidates", action="store_true")
    parser.add_argument("--centerline", action="store_true")
    parser.add_argument("--centerline-debug", action="store_true")
    args = parser.parse_args()

    view(args.geometry, virtual_checkpoints=args.virtual_checkpoints,
         checkpoint_candidates=args.checkpoint_candidates, centerline=args.centerline,
         centerline_debug=args.centerline_debug)
