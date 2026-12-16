from pathlib import Path
from dataclasses import dataclass
import time

import numpy as np
import pyvista as pv
import vtk


@dataclass
class RayHit:
    position: np.ndarray
    distance: float
    triangle_id: int
    material: int
    normal: np.ndarray


class CollisionWorld:

    def __init__(
        self,
        geometry_path,
        include_terrain=True,
        include_environment=False
    ):
        start = time.perf_counter()

        with np.load(geometry_path) as data:
            layers = data["layers"]

            mask = layers == 0

            if include_terrain:
                mask |= layers == 1

            if include_environment:
                mask |= layers == 2

            mask &= ~data["noncollidable"]

            self.triangle_ids = np.flatnonzero(mask)
            self.triangles = data["triangles"][mask]
            self.normals = data["normals"][mask]
            self.materials = data["materials"][mask]

        points = self.triangles.reshape(-1, 3)

        indices = np.arange(
            len(points), dtype=np.int64
        ).reshape(-1, 3)

        faces = np.column_stack((
            np.full(len(indices), 3),
            indices
        )).ravel()

        self.mesh = pv.PolyData(points, faces)

        self.locator = vtk.vtkStaticCellLocator()
        self.locator.SetDataSet(self.mesh)
        self.locator.BuildLocator()

        self._cell = vtk.vtkGenericCell()

        self.build_seconds = time.perf_counter() - start

    def raycast(self, start, end):
        start = np.asarray(start, dtype=np.float64)
        end = np.asarray(end, dtype=np.float64)

        if np.linalg.norm(end - start) < 1e-9:
            return None

        t = vtk.reference(0.0)
        sub_id = vtk.reference(0)
        cell_id = vtk.reference(-1)

        point = [0.0, 0.0, 0.0]
        pcoords = [0.0, 0.0, 0.0]

        hit = self.locator.IntersectWithLine(
            start,
            end,
            1e-6,
            t,
            point,
            pcoords,
            sub_id,
            cell_id,
            self._cell
        )

        if not hit:
            return None

        i = int(cell_id)
        position = np.asarray(point)

        return RayHit(
            position=position,
            distance=float(
                np.linalg.norm(position - start)
            ),
            triangle_id=int(self.triangle_ids[i]),
            material=int(self.materials[i]),
            normal=self.normals[i]
        )

    def segment_clear(self, start, end):
        return self.raycast(start, end) is None

    def ground_below(self, position, max_drop=5.0):
        position = np.asarray(position, dtype=float)

        return self.raycast(
            position,
            position - [0, max_drop, 0]
        )

    def overhead_clearance(
        self,
        position,
        max_height=10.0
    ):
        position = np.asarray(position, dtype=float)

        start = position + [0, 0.05, 0]
        end = position + [0, max_height, 0]

        hit = self.raycast(start, end)

        if hit is None:
            return max_height

        return hit.position[1] - position[1]


def probe_ground(world, point, tolerance):
    """Resolve a coplanar vertical hit only when road supports both sides."""
    vertical = np.array([0.0, tolerance, 0.0])
    hit = world.raycast(point + vertical, point - vertical)
    if hit is None or abs(hit.normal[1]) >= 1e-5:
        return hit

    offset = 0.001 * np.asarray(hit.normal, dtype=float)
    samples = [
        world.raycast(point + sign * offset + vertical, point + sign * offset - vertical)
        for sign in (-1, 1)
    ]
    if all(sample is not None and sample.normal[1] >= 0.5
           and abs(sample.position[1] - hit.position[1]) <= 0.05 for sample in samples):
        return samples[0]
    return hit
