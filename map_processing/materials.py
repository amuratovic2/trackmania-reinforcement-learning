from enum import IntEnum


class Material(IntEnum):
    CONCRETE = 0
    PAVEMENT = 1
    GRASS = 2
    ICE = 3
    METAL = 4
    SAND = 5
    DIRT = 6
    TURBO = 7
    DIRT_ROAD = 8
    RUBBER = 9
    SLIDING_RUBBER = 10
    TEST = 11
    ROCK = 12
    WATER = 13
    WOOD = 14
    DANGER = 15
    ASPHALT = 16
    WET_DIRT_ROAD = 17
    WET_ASPHALT = 18
    WET_PAVEMENT = 19
    WET_GRASS = 20
    SNOW = 21
    RESONANT_METAL = 22
    GOLF_BALL = 23
    GOLF_WALL = 24
    GOLF_GROUND = 25
    TURBO2 = 26
    BUMPER = 27
    NOT_COLLIDABLE = 28
    FREE_WHEELING = 29
    TURBO_ROULETTE = 30


def material_name(material_id):
    return Material(material_id).name
