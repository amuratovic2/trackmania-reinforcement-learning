"""Mesh construction shared by the track visualizers."""

import numpy as np
import pyvista as pv


def triangle_mesh(triangles):
    faces = np.column_stack([
        np.full(len(triangles), 3),
        np.arange(len(triangles) * 3).reshape(-1, 3)
    ]).ravel()
    return pv.PolyData(triangles.reshape(-1, 3), faces)


def set_layer_visibility(actors, visible):
    for actor in actors:
        actor.SetVisibility(visible)


def layer_toggle(actors):
    def toggle(visible):
        set_layer_visibility(actors, visible)

    return toggle
