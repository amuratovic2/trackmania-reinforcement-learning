import argparse
from pathlib import Path

import numpy as np

from map_processing.materials import Material


def enrich(source, output):
    with np.load(source) as data:
        arrays = {key: data[key] for key in data.files}

    t = arrays["triangles"]
    m = arrays["materials"]
    layers = arrays["layers"]

    cross = np.cross(
        t[:, 1] - t[:, 0],
        t[:, 2] - t[:, 0]
    )

    lengths = np.linalg.norm(cross, axis=1)
    valid = lengths > 1e-8

    normals = np.zeros_like(cross)
    normals[valid] = (
        cross[valid] / lengths[valid, None]
    )

    slopes = np.degrees(
        np.arccos(
            np.clip(np.abs(normals[:, 1]), 0, 1)
        )
    )

    centers = t.mean(axis=1)
    areas = lengths / 2

    upward = normals[:, 1] > 0.01

    noncollidable = (
        m == Material.NOT_COLLIDABLE
    )

    special = np.isin(m, [
        Material.TURBO,
        Material.TURBO2,
        Material.TURBO_ROULETTE,
        Material.FREE_WHEELING,
        Material.BUMPER,
        Material.DANGER,
        Material.NOT_COLLIDABLE
    ])

    candidate = (
        valid
        & (layers == 0)
        & upward
        & (slopes <= 60)
        & ~noncollidable
    )

    arrays.update({
        "normals": normals,
        "centers": centers,
        "areas": areas,
        "slopes": slopes,
        "upward": upward,
        "noncollidable": noncollidable,
        "special_material": special,
        "drivable_candidate": candidate
    })

    np.savez_compressed(output, **arrays)

    print("Total triangles:", len(t))
    print("Valid triangles:", valid.sum())
    print("Noncollidable:", noncollidable.sum())
    print("Special materials:", special.sum())
    print("Drivable candidates:", candidate.sum())

    print(
        "Candidate area (m2):",
        round(areas[candidate].sum(), 2)
    )

    print("Saved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    enrich(args.source, Path(args.output))
