"""Resolve the sensor layout recorded by legacy model checkpoints."""


def policy_observation_options(model):
    shape = model.observation_space.shape
    if shape in ((69,), (101,), (103,), (110,)) or (shape == (38,) and getattr(model, "extended_road_guidance", False)):
        return {"centerline_guidance": True, "compact_observation": True,
                "revised_probes": True, "extended_road_guidance": True,
                "route_preview_observation": shape in ((69,), (101,), (103,), (110,)),
                "route_preview_geometry": shape in ((101,), (103,), (110,)),
                "current_road_edges": shape in ((103,), (110,)),
                "checkpoint_guidance": shape == (110,),
                "ignore_road_hits": getattr(model, "ignore_road_hits", True)}
    if shape == (35,) and getattr(model, "revised_probes", False):
        return {"centerline_guidance": True, "compact_observation": True,
                "revised_probes": True, "ignore_road_hits": getattr(model, "ignore_road_hits", True)}
    if shape == (41,):
        return {"centerline_guidance": True, "compact_observation": True,
                "ignore_road_hits": getattr(model, "ignore_road_hits", True)}
    if shape == (35,):
        return {"route_guidance": True, "compact_observation": True,
                "ignore_road_hits": getattr(model, "ignore_road_hits", False)}
    if shape not in ((42,), (45,), (46,)):
        raise ValueError(f"Unsupported Trackmania observation shape: {shape}.")
    return {"route_guidance": shape != (42,), "forward_surface": shape == (46,)}
