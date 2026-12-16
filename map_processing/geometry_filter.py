from enum import Enum


FILTER_VERSION = "1.0.0"


class GeometryLayer(str, Enum):
    TRACK = "track"
    TERRAIN = "terrain"
    ENVIRONMENT = "environment"
    EXCLUDED = "excluded"


def classify_geometry(label):
    name = label.split("@", 1)[0]

    if name == "decoration ''":
        return GeometryLayer.EXCLUDED

    if name.startswith("decoration "):
        return GeometryLayer.ENVIRONMENT

    if name == "StadiumGrass":
        return GeometryLayer.TERRAIN

    # Keep every other block by default.
    return GeometryLayer.TRACK
