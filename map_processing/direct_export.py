import json
import struct
import zipfile
from collections import Counter

from geometry_filter import (
    GeometryLayer,
    FILTER_VERSION,
    classify_geometry
)


def write_npy(archive, name, data, dtype, shape):
    header = repr({
        "descr": dtype,
        "fortran_order": False,
        "shape": shape
    })

    padding = (-(10 + len(header) + 1)) % 64
    header = (header + " " * padding + "\n").encode("ascii")

    archive.writestr(
        name + ".npy",
        b"\x93NUMPY\x01\x00"
        + struct.pack("<H", len(header))
        + header
        + data
    )


def export_direct(corpora, cells, output):
    layer_ids = {
        layer: i
        for i, layer in enumerate(GeometryLayer)
    }

    triangles = bytearray()
    materials = bytearray()
    layers = bytearray()
    objects = bytearray()
    surfaces = bytearray()

    counts = Counter()
    total = 0

    for index, cell in enumerate(cells):
        mobil, _ = corpora[cell.corpus]
        surface = cell.surface

        layer = classify_geometry(mobil.label)
        count = len(surface.faces) // 32
        counts[layer.value] += count

        if layer == GeometryLayer.EXCLUDED:
            continue

        r = cell.iso

        world = [
            (
                r[0]*x + r[1]*y + r[2]*z + r[9],
                r[3]*x + r[4]*y + r[5]*z + r[10],
                r[6]*x + r[7]*y + r[8]*z + r[11]
            )
            for x, y, z in struct.iter_unpack(
                "<3f", surface.vertices
            )
        ]

        for offset in range(0, len(surface.faces), 32):
            a, b, c, slot = struct.unpack_from(
                "<3IH", surface.faces, offset + 16
            )

            triangles.extend(struct.pack(
                "<9f", *world[a], *world[b], *world[c]
            ))

            materials.append(surface.materials[slot])
            layers.append(layer_ids[layer])
            objects.extend(struct.pack("<i", cell.corpus))
            surfaces.extend(struct.pack("<i", index))

            total += 1

    with zipfile.ZipFile(
        output / "geometry_direct.npz",
        "w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        write_npy(archive, "triangles",
                  triangles, "<f4", (total, 3, 3))

        write_npy(archive, "materials",
                  materials, "|u1", (total,))

        write_npy(archive, "layers",
                  layers, "|u1", (total,))

        write_npy(archive, "objects",
                  objects, "<i4", (total,))

        write_npy(archive, "surfaces",
                  surfaces, "<i4", (total,))

    report = {
        "filter_version": FILTER_VERSION,
        "layer_ids": {
            layer.value: i
            for layer, i in layer_ids.items()
        },
        "triangle_counts": dict(counts),
        "exported_triangles": total,
        "excluded_triangles": counts["excluded"],
        "original_triangles": sum(counts.values())
    }

    (output / "direct_report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nDIRECT EXPORT:")
    print(json.dumps(report, indent=2))
