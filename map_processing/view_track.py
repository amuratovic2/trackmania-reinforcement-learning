import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


def create_mesh(triangles):
    points = triangles.reshape(-1, 3)

    faces = np.column_stack((
        np.full(len(triangles), 3),
        np.arange(len(points)).reshape(-1, 3)
    )).ravel()

    return pv.PolyData(points, faces)



def add_waypoints(plotter, path):
    waypoint_path = Path(path).parent / "waypoints.json"

    if not waypoint_path.exists():
        return

    waypoints = json.loads(waypoint_path.read_text())

    colors = {
        "Start": "#329bff",
        "Checkpoint": "#ffcc00",
        "Finish": "#ff3333"
    }

    for w in waypoints:
        kind = w["type"]
        color = colors.get(kind, "#ffffff")

        anchor = np.asarray(w["anchor"])
        spawn = w["spawn_position"]
        forward = w["forward_candidate"]

        plotter.add_mesh(
            pv.Sphere(radius=4, center=anchor),
            color=color
        )

        plotter.add_point_labels(
            [anchor + [0, 12, 0]],
            [f"{kind} | Block {w['block_index']}"],
            font_size=13,
            text_color=color,
            shape_opacity=0.4,
            always_visible=True
        )

        bounds = list(zip(
            w["bounds_min"],
            w["bounds_max"]
        ))

        box = pv.Box(
            bounds=tuple(
                value for pair in bounds
                for value in pair
            )
        )

        plotter.add_mesh(
            box,
            color=color,
            style="wireframe",
            opacity=0.5,
            line_width=2
        )

        if spawn is not None:
            plotter.add_mesh(
                pv.Sphere(radius=2, center=spawn),
                color="#ffffff"
            )

        if spawn is not None and forward is not None:
            plotter.add_mesh(
                pv.Arrow(
                    start=spawn,
                    direction=forward,
                    scale=25
                ),
                color=color
            )



def add_navigation_samples(plotter, path):
    sample_path = Path(path).parent / "navigation_samples.npz"

    if not sample_path.exists():
        return

    with np.load(sample_path) as data:
        points = data["positions"].copy()

    actor = plotter.add_mesh(
        pv.PolyData(points),
        color="#43cfff",
        point_size=4,
        render_points_as_spheres=False,
        name="navigation_samples"
    )

    actor.SetVisibility(False)

    def toggle(state):
        actor.SetVisibility(state)

    plotter.add_checkbox_button_widget(
        toggle,
        value=False,
        position=(15, 220),
        size=25,
        color_on="#43cfff"
    )

    plotter.add_text(
        f"Navigation samples ({len(points):,})",
        position=(50, 222),
        font_size=10,
        name="navigation_samples_label"
    )



def add_connectivity(plotter, path):
    graph_path = Path(path).parent / "exploration_graph.npz"

    if not graph_path.exists():
        return

    with np.load(graph_path) as data:
        positions = data["positions"].copy()
        edges = data["edges"].copy()
        labels = data["component_ids"].copy()
        sizes = data["component_sizes"].copy()

    rng = np.random.default_rng(42)

    palette = rng.integers(
        60, 256,
        size=(len(sizes), 3),
        dtype=np.uint8
    )

    # Give the largest components distinctive colors.
    ranked = np.argsort(sizes)[::-1]

    main_colors = [
        [40, 150, 255],
        [50, 220, 100],
        [255, 170, 40],
        [200, 80, 255],
        [255, 70, 100]
    ]

    for component, color in zip(ranked, main_colors):
        palette[component] = color

    points = pv.PolyData(positions)
    points["colors"] = palette[labels]

    point_actor = plotter.add_mesh(
        points,
        scalars="colors",
        rgb=True,
        point_size=6,
        render_points_as_spheres=False,
        name="components"
    )

    point_actor.SetVisibility(False)

    lines = np.column_stack((
        np.full(len(edges), 2),
        edges
    )).ravel()

    mesh = pv.PolyData(positions, lines=lines)
    mesh.cell_data["colors"] = palette[labels[edges[:, 0]]]

    edge_actor = plotter.add_mesh(
        mesh,
        scalars="colors",
        rgb=True,
        preference="cell",
        line_width=1.5,
        name="connectivity_edges"
    )

    edge_actor.SetVisibility(False)

    def toggle_points(state):
        point_actor.SetVisibility(state)

    def toggle_edges(state):
        edge_actor.SetVisibility(state)

    plotter.add_checkbox_button_widget(
        toggle_points,
        value=False,
        position=(15, 260),
        size=25,
        color_on="#32cd70"
    )

    plotter.add_text(
        f"Components ({len(sizes)})",
        position=(50, 262),
        font_size=10,
        name="components_label"
    )

    plotter.add_checkbox_button_widget(
        toggle_edges,
        value=False,
        position=(15, 300),
        size=25,
        color_on="#ffcc00"
    )

    plotter.add_text(
        f"Graph edges ({len(edges):,})",
        position=(50, 302),
        font_size=10,
        name="edges_label"
    )



def add_boundaries(plotter, path):
    boundary_path = Path(path).parent / "boundaries.npz"

    if not boundary_path.exists():
        return

    with np.load(boundary_path) as data:
        positions = data["positions"]
        directions = data["directions"]
        blocked = data["blocked"]

    groups = [
        ("Open boundaries", ~blocked, "#32ff80"),
        ("Blocked boundaries", blocked, "#ff4040")
    ]

    for i, (name, mask, color) in enumerate(groups):
        if not mask.any():
            continue

        points = pv.PolyData(
            positions[mask] + [0, 0.3, 0]
        )

        points["direction"] = directions[mask]

        arrows = points.glyph(
            orient="direction",
            scale=False,
            factor=3.0
        )

        actor = plotter.add_mesh(
            arrows,
            color=color,
            name=name
        )

        actor.SetVisibility(False)

        def toggle(state, actor=actor):
            actor.SetVisibility(state)

        y = 340 + i * 40

        plotter.add_checkbox_button_widget(
            toggle,
            value=False,
            position=(15, y),
            size=25,
            color_on=color
        )

        plotter.add_text(
            f"{name} ({mask.sum():,})",
            position=(50, y + 2),
            font_size=10,
            name=f"boundary_label_{i}"
        )


def view(path):
    data = np.load(path)

    triangles = data["triangles"]
    layers = data["layers"]
    candidates = data["drivable_candidate"]
    noncollidable = data["noncollidable"]

    plotter = pv.Plotter(
        window_size=(1400, 1000)
    )

    plotter.set_background("#161b22")

    groups = [
        (
            "Drivable candidates",
            candidates,
            "#32cd70",
            1.0,
            True
        ),
        (
            "Track structures",
            (layers == 0)
            & ~candidates
            & ~noncollidable,
            "#8795a5",
            0.7,
            True
        ),
        (
            "Terrain",
            layers == 1,
            "#677b42",
            0.35,
            False
        ),
        (
            "Environment",
            layers == 2,
            "#586474",
            0.3,
            False
        ),
        (
            "NotCollidable",
            noncollidable,
            "#ffb020",
            1.0,
            True
        )
    ]

    for i, (name, mask, color, opacity, visible) in enumerate(groups):
        if not mask.any():
            continue

        mesh = create_mesh(triangles[mask])

        actor = plotter.add_mesh(
            mesh,
            color=color,
            opacity=opacity,
            name=name
        )

        actor.SetVisibility(visible)

        def toggle(state, actor=actor):
            actor.SetVisibility(state)

        plotter.add_checkbox_button_widget(
            toggle,
            value=visible,
            position=(15, 20 + i * 40),
            size=25,
            color_on=color
        )

        plotter.add_text(
            name,
            position=(50, 22 + i * 40),
            font_size=10,
            name=f"label_{i}"
        )

    add_waypoints(plotter, path)
    add_navigation_samples(plotter, path)
    add_connectivity(plotter, path)
    add_boundaries(plotter, path)
    plotter.add_axes()

    plotter.camera.up = (0, 1, 0)
    plotter.reset_camera()

    plotter.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry")
    args = parser.parse_args()

    view(args.geometry)
