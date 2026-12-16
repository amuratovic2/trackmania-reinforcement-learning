import argparse
import base64
import json
from pathlib import Path

import numpy as np


def decode_iso(raw):
    if raw is None:
        return None

    values = np.frombuffer(
        base64.b64decode(raw), dtype="<f4"
    )

    if len(values) != 12:
        raise ValueError("Invalid ISO transform")

    return values


def transform_iso(values):
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = values[:9].reshape(3, 3)
    matrix[:3, 3] = values[9:12]

    return matrix


def extract(root):
    root = Path(root)

    raw = json.loads(
        (root / "waypoints_raw.json").read_text()
    )

    metadata = json.loads(
        (root / "metadata.json").read_text()
    )

    grid_scale = np.array([
        metadata["block_size"],
        metadata["block_height"],
        metadata["block_size"]
    ])

    result = []

    for block in raw:
        block_iso = transform_iso(
            np.asarray(block["transform"])
        )

        local = decode_iso(block["spawn_local_raw"])

        spawn_position = None
        spawn_rotation = None
        forward = None

        if local is not None:
            spawn_iso = block_iso @ transform_iso(local)

            spawn_position = spawn_iso[:3, 3].tolist()
            spawn_rotation = spawn_iso[:3, :3].tolist()

            # Assumed local forward axis: +Z.
            forward = spawn_iso[:3, 2].tolist()

        units = np.asarray(
            block["occupied_units"], dtype=float
        )

        if len(units) == 0:
            units = np.asarray([block["coord"]])

        bounds_min = units.min(axis=0) * grid_scale

        bounds_max = (
            units.max(axis=0) + 1
        ) * grid_scale

        anchor = (bounds_min + bounds_max) / 2

        waypoint = {
            "block_index": block["index"],
            "block_name": block["name"],
            "type": block["waypoint_type"],
            "grid_coord": block["coord"],
            "no_respawn": block["no_respawn"],
            "spawn_position": spawn_position,
            "spawn_rotation": spawn_rotation,
            "forward_candidate": forward,
            "anchor": anchor.tolist(),
            "bounds_min": bounds_min.tolist(),
            "bounds_max": bounds_max.tolist(),
            "trigger_validated": False
        }

        result.append(waypoint)

        print(f"\n{waypoint['type']}")
        print("  Block:", waypoint["block_name"])
        print("  Spawn:", spawn_position)
        print("  Forward:", forward)
        print("  Anchor:", waypoint["anchor"])
        print("  No respawn:", waypoint["no_respawn"])

    output = root / "waypoints.json"

    output.write_text(
        json.dumps(result, indent=2)
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()

    extract(args.track_directory)
