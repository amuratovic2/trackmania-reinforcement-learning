import argparse
import json
import time
from pathlib import Path

import numpy as np

from map_processing.geometry_filter import road_candidate_object_ids


def sample_surfaces(path, spacing, height_tolerance=0.02, *, road_candidates=False):
    start = time.perf_counter()

    with np.load(path) as data:
        triangles = data["triangles"]
        candidate_mask = data["drivable_candidate"]
        normals = data["normals"]
        materials = data["materials"]
        surfaces = data["surfaces"]
        objects = data["objects"]

    if road_candidates:
        road_ids = road_candidate_object_ids(Path(path).parent / "objects.json")
        candidate_mask &= np.isin(objects, road_ids)
    source_ids = np.flatnonzero(candidate_mask)
    if not len(source_ids):
        raise ValueError("No driving surface triangles matched the selected filter")

    positions = []
    grid_coords = []
    triangle_ids = []

    for source_id in source_ids:
        tri = triangles[source_id].astype(np.float64)

        a, b, c = tri
        v0 = b - a
        v1 = c - a

        det = v0[0] * v1[2] - v0[2] * v1[0]

        if abs(det) < 1e-10:
            continue

        xz = tri[:, [0, 2]]

        grid_min = np.ceil(
            xz.min(axis=0) / spacing - 1e-7
        ).astype(int)

        grid_max = np.floor(
            xz.max(axis=0) / spacing + 1e-7
        ).astype(int)

        if np.any(grid_min > grid_max):
            continue

        ix, iz = np.meshgrid(
            np.arange(grid_min[0], grid_max[0] + 1),
            np.arange(grid_min[1], grid_max[1] + 1),
            indexing="ij"
        )

        ix = ix.ravel()
        iz = iz.ravel()

        x = ix * spacing
        z = iz * spacing

        dx = x - a[0]
        dz = z - a[2]

        u = (dx * v1[2] - dz * v1[0]) / det
        v = (v0[0] * dz - v0[2] * dx) / det

        inside = (
            (u >= -1e-7) &
            (v >= -1e-7) &
            (u + v <= 1.0 + 1e-7)
        )

        if not inside.any():
            continue

        y = a[1] + u * v0[1] + v * v1[1]

        positions.append(np.column_stack((
            x[inside],
            y[inside],
            z[inside]
        )))

        grid_coords.append(np.column_stack((
            ix[inside],
            iz[inside]
        )))

        triangle_ids.append(np.full(
            inside.sum(), source_id, dtype=np.int32
        ))

    if not positions:
        raise RuntimeError("No navigation samples generated")

    positions = np.concatenate(positions)
    grid_coords = np.concatenate(grid_coords)
    triangle_ids = np.concatenate(triangle_ids)

    raw_count = len(positions)

    # Sort by X grid index, Z grid index, then height.
    order = np.lexsort((
        positions[:, 1],
        grid_coords[:, 1],
        grid_coords[:, 0]
    ))

    positions = positions[order]
    grid_coords = grid_coords[order]
    triangle_ids = triangle_ids[order]

    # Merge coincident samples, preserving separate levels.
    keep = np.ones(raw_count, dtype=bool)
    last = 0

    for i in range(1, raw_count):
        same_column = np.array_equal(
            grid_coords[i], grid_coords[last]
        )

        same_height = (
            abs(positions[i, 1] - positions[last, 1])
            <= height_tolerance
        )

        if same_column and same_height:
            keep[i] = False
        else:
            last = i

    positions = positions[keep].astype(np.float32)
    grid_coords = grid_coords[keep].astype(np.int32)
    triangle_ids = triangle_ids[keep]

    output = Path(path).parent / "navigation_samples.npz"

    np.savez_compressed(
        output,
        positions=positions,
        grid_coords=grid_coords,
        triangle_ids=triangle_ids,
        normals=normals[triangle_ids],
        materials=materials[triangle_ids],
        surfaces=surfaces[triangle_ids],
        objects=objects[triangle_ids],
        spacing=np.float32(spacing)
    )

    _, counts = np.unique(
        grid_coords, axis=0, return_counts=True
    )

    report = {
        "road_candidates": road_candidates,
        "spacing_m": spacing,
        "height_tolerance_m": height_tolerance,
        "source_triangles": len(source_ids),
        "raw_samples": raw_count,
        "unique_samples": len(positions),
        "duplicates_removed": raw_count - len(positions),
        "multi_level_columns": int((counts > 1).sum()),
        "max_levels_per_column": int(counts.max()),
        "bounds_min": positions.min(axis=0).tolist(),
        "bounds_max": positions.max(axis=0).tolist(),
        "processing_seconds": round(
            time.perf_counter() - start, 3
        )
    }

    report_path = output.parent / "sampling_report.json"

    report_path.write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))
    print("\nSaved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("geometry")
    parser.add_argument("--spacing", type=float, default=2.0)
    parser.add_argument("--road-candidates", action="store_true",
                        help="Sample only likely Stadium road block families")
    parser.add_argument(
        "--height-tolerance", type=float, default=0.02
    )

    args = parser.parse_args()

    if args.spacing <= 0 or args.height_tolerance <= 0:
        parser.error("Spacing and tolerance must be positive")

    sample_surfaces(
        args.geometry,
        args.spacing,
        args.height_tolerance,
        road_candidates=args.road_candidates,
    )
