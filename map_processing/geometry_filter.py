from enum import Enum
import json


FILTER_VERSION = "1.0.0"


class GeometryLayer(str, Enum):
    TRACK = "track"
    TERRAIN = "terrain"
    ENVIRONMENT = "environment"
    EXCLUDED = "excluded"


def is_stadium_road_candidate(label):
    """Identify Stadium block families likely to carry a driving surface."""
    name = label.split("@", 1)[0]
    return name.startswith((
        "StadiumRoad", "StadiumCircuit", "StadiumPlatform",
        "StadiumTubeRoad", "StadiumControlRoad", "StadiumSculptBridge",
    ))


def road_candidate_object_ids(objects_path):
    return [
        obj["index"] for obj in json.loads(objects_path.read_text())
        if is_stadium_road_candidate(obj["label"])
    ]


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
