import argparse
import json
import hashlib
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, "/app/tools/build_track")

import fp
import bvh
from assets import Assets
from scene import Challenge
from build_track import challenge_json
from direct_export import export_direct


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2))


def inspect_map(track_path, packs, cache, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    assets = Assets(packs, cache)
    doc = challenge_json(assets, track_path)

    challenge = Challenge(assets, doc)
    challenge.init()

    corpora = challenge.corpora()
    cells = bvh.flatten(corpora)
    export_direct(corpora, cells, output)

    original_count = len(doc["blocks"])
    blocks = []
    waypoints = []

    for block in challenge.blocks:
        info = block.info
        spawn_key = (
            "spawnLocGround" if block.ground
            else "spawnLocAir"
        )

        row = {
            "index": block.index,
            "name": block.name,
            "coord": block.coord,
            "direction": block.direction,
            "ground": block.ground,
            "variant": block.variant,
            "sub_variant": block.sub_variant,
            "flags": block.flags,
            "type": info.get("type"),
            "waypoint_type": info.get("wayPointType"),
            "no_respawn": info.get("noRespawn"),
            "spawn_local_raw": info.get(spawn_key),
            "occupied_units": [
                unit.coord for unit in block.units
            ],
            "transform": challenge.block_mobil_loc(block)
        }

        blocks.append(row)

        waypoint_type = str(
            row["waypoint_type"]
        ).lower()

        if waypoint_type not in (
            "none", "null", "0", ""
        ):
            waypoints.append(row)

    corpus_stats = {}
    surfaces = []
    material_counts = Counter()

    for index, cell in enumerate(cells):
        mobil, location = corpora[cell.corpus]
        surface = cell.surface

        origin = (
            "decoration"
            if mobil.label.startswith("decoration ")
            else "block"
        )

        face_count = len(surface.faces) // 32
        vertex_count = len(surface.vertices) // 12

        materials = list(surface.materials)

        # Count actual material usage per triangle.
        import struct

        face_materials = Counter()

        for offset in range(0, len(surface.faces), 32):
            slot = struct.unpack_from(
                "<H", surface.faces, offset + 28
            )[0]

            material_id = materials[slot]
            face_materials[material_id] += 1

        material_counts.update(face_materials)

        surfaces.append({
            "index": index,
            "corpus": cell.corpus,
            "label": mobil.label,
            "origin": origin,
            "tree_name": cell.tree.name,
            "flags": cell.tree.flags,
            "bbox": cell.box,
            "transform": cell.iso,
            "vertices": vertex_count,
            "triangles": face_count,
            "material_slots": materials,
            "material_counts": dict(face_materials)
        })

        stats = corpus_stats.setdefault(
            cell.corpus,
            {
                "index": cell.corpus,
                "label": mobil.label,
                "origin": origin,
                "transform": location,
                "surfaces": 0,
                "vertices": 0,
                "triangles": 0,
                "materials": set()
            }
        )

        stats["surfaces"] += 1
        stats["vertices"] += vertex_count
        stats["triangles"] += face_count
        stats["materials"].update(materials)

    objects = list(corpus_stats.values())

    for obj in objects:
        obj["materials"] = sorted(obj["materials"])

    summary = {
        "map_name": doc.get("mapName"),
        "map_uid": doc.get("mapUid"),
        "sha256": hashlib.sha256(
            Path(track_path).read_bytes()
        ).hexdigest(),
        "collection": doc.get("collection"),
        "grid_size": challenge.size,
        "block_size": challenge.square,
        "block_height": challenge.height,
        "original_blocks": original_count,
        "reconstructed_blocks": len(blocks),
        "corpora": len(corpora),
        "collision_objects": len(objects),
        "collision_surfaces": len(surfaces),
        "triangles": sum(
            s["triangles"] for s in surfaces
        ),
        "material_triangle_counts": dict(
            sorted(material_counts.items())
        ),
        "block_types": dict(
            Counter(b["name"] for b in blocks)
        ),
        "object_origins": dict(
            Counter(o["origin"] for o in objects)
        ),
        "waypoint_types": dict(
            Counter(
                str(b["waypoint_type"])
                for b in blocks
            )
        )
    }

    save_json(output / "metadata.json", summary)
    save_json(output / "original_blocks.json", doc["blocks"])
    save_json(output / "blocks.json", blocks)
    save_json(output / "objects.json", objects)
    save_json(output / "surfaces.json", surfaces)
    save_json(output / "waypoints_raw.json", waypoints)

    print(json.dumps(summary, indent=2))

    print("\nDECORATION OBJECTS:")

    for obj in objects:
        if obj["origin"] == "decoration":
            print(
                obj["label"],
                "| triangles:", obj["triangles"],
                "| materials:", obj["materials"]
            )

    print("\nWAYPOINT CANDIDATES:")

    for waypoint in waypoints:
        print(
            waypoint["name"],
            waypoint["coord"],
            waypoint["waypoint_type"]
        )

    print("\nInventory saved to:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("track")
    parser.add_argument("--packs", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    inspect_map(
        args.track,
        args.packs,
        args.cache,
        args.output
    )
