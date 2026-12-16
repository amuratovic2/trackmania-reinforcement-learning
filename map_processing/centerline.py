"""Fit road guidance to the existing connected navigation samples."""
import json

import numpy as np
from scipy.spatial import cKDTree
from shapely import intersects_xy
from shapely.geometry import shape

from map_processing.collision_query import CollisionWorld
from map_processing.prepared_route import route_legs
from map_processing.surface_boundary import has_obstacle


class RoadMask:
    def __init__(self, root):
        report = json.loads((root / "segment_report.json").read_text())
        excluded = set(report["unreachable_segments"])
        graph = json.loads((root / "segment_graph.json").read_text())
        self.segments = [
            (segment["component_id"], segment["y_min"], segment["y_max"], shape(segment["geometry"]))
            for segment in graph["segments"] if segment["id"] not in excluded
        ]

    def __call__(self, points, labels):
        x, y, z = points.T
        valid = np.zeros(len(points), dtype=bool)
        for component, low, high, polygon in self.segments:
            candidates = (labels == component) & (y >= low - 1) & (y <= high + 1) & ~valid
            if candidates.any():
                valid[candidates] = intersects_xy(polygon, x[candidates], z[candidates])
        return valid


def guidance_legs(root, world, mask):
    return route_legs(root, prefer_interior=True, collision_world=world, road_mask=mask)


def road_sections(root, *, include_raw=False, connect_jumps=False, include_jumps=False):
    with np.load(root / "exploration_graph.npz") as data:
        nodes, labels = data["positions"], data["component_ids"]
        spacing = float(data["spacing"])
    with np.load(root / "forward_reachability.npz") as data:
        reachable = data["reachable_nodes"]
    world = CollisionWorld(root / "geometry_enriched.npz")
    mask = RoadMask(root)
    reachable &= mask(nodes, labels)

    for points, components, jumps in guidance_legs(root, world, mask):
        breaks = [0, *(i + 1 for i in jumps), len(points)]
        pieces, joined_links, jump_links = [], [], []
        offset = 0
        previous_end = None
        for start, end in zip(breaks, breaks[1:]):
            road = points[start:end]
            if len(road) == 1:
                if not connect_jumps:
                    continue
                fitted, links = road, []
            else:
                nearby = nodes[reachable & (labels == components[start])]
                fitted, links = fit_section(
                    road, cKDTree(nearby), world, spacing, mask, components[start],
                    takeoff=end < len(points), landing=start > 0,
                )
            if not connect_jumps:
                yield (fitted, links, road) if include_raw else (fitted, links)
                continue
            if previous_end == start:
                link = (offset - 1, offset)
                joined_links.append(link)
                jump_links.append(link)
            pieces.append(fitted)
            joined_links.extend((a + offset, b + offset) for a, b in links)
            offset += len(fitted)
            previous_end = end
        if connect_jumps and pieces:
            fitted = np.concatenate(pieces)
            section = (fitted, joined_links, points) if include_raw else (fitted, joined_links)
            yield (*section, jump_links) if include_jumps else section


def fit_section(road, surface, world, spacing, road_mask, component, *, takeoff, landing):
    distance = np.r_[0.0, np.linalg.norm(np.diff(road, axis=0), axis=1).cumsum()]
    samples = np.linspace(0, distance[-1], max(2, int(np.ceil(distance[-1] / spacing)) + 1))
    raw = np.stack([np.interp(samples, distance, axis) for axis in road.T], axis=-1)
    fitted = raw.copy()

    def supported(point):
        if surface.query(point)[0] > spacing * 0.85:
            return None
        hit = world.raycast(point + [0, 2, 0], point - [0, 2, 0])
        if hit is None or hit.normal[1] < 0.5:
            return None
        if surface.query(hit.position)[0] > spacing * 0.85:
            return None
        if not road_mask(hit.position[None, :], component)[0]:
            return None
        return hit.position

    for i, s in enumerate(samples):
        offset = samples - s
        mask = abs(offset) <= 6 * spacing
        # A graph transition endpoint can be off-center. Fit the ramp axis
        # using the grounded approach, and the exit using the receiving road.
        at_takeoff = takeoff and s >= samples[-1] - 8 * spacing
        at_landing = landing and s <= 8 * spacing
        if at_takeoff:
            mask = (samples >= samples[-1] - 16 * spacing) & (samples <= samples[-1] - 8 * spacing)
        if at_landing:
            mask = (samples >= 8 * spacing) & (samples <= 16 * spacing)
        if mask.sum() < 3:
            continue
        x = offset[mask] / (6 * spacing)
        basis = np.column_stack((np.ones(len(x)), x))
        if not (at_takeoff or at_landing):
            basis = np.column_stack((basis, x * x))
        weights = np.exp(-2 * x * x)
        coeffs = np.linalg.lstsq(basis * weights[:, None], raw[mask] * weights[:, None],
                                 rcond=None)[0]
        candidate = coeffs[0]
        if at_takeoff or at_landing:
            axis = coeffs[1, [0, 2]]
            norm = np.linalg.norm(axis)
            if norm > 1e-6:
                axis /= norm
                candidate[[0, 2]] += axis * ((raw[i, [0, 2]] - candidate[[0, 2]]) @ axis)
            candidate[1] = raw[i, 1]
        hit = supported(candidate)
        if hit is None and ((at_takeoff and i == len(samples) - 1)
                            or (at_landing and i == 0)):
            # The sampled jump edge can extend beyond the centered road.
            # Find the nearest supported point inward along the fitted axis.
            inward = -axis if at_takeoff else axis
            for retreat in (0.25, 0.5, 0.75, 1.0):
                centered = candidate.copy()
                centered[[0, 2]] += inward * (retreat * spacing)
                hit = supported(centered)
                if hit is not None:
                    break
        if hit is not None:
            fitted[i] = hit

    def clear(a, b):
        return not has_obstacle(world, a, b) and all(
            supported(a + t * (b - a)) is not None for t in (0.25, 0.5, 0.75)
        )

    # Keep the validated graph points wherever the fit would cut through a fence.
    for i in range(len(fitted) - 1):
        if not clear(*fitted[i:i + 2]):
            fitted[i:i + 2] = raw[i:i + 2]
    points, links = [fitted[0]], []
    for i in range(len(fitted) - 1):
        end = fitted[i + 1]
        if not clear(points[-1], end):
            # Resampling can skip the graph vertex at the inside of a bend.
            between = road[(distance > samples[i]) & (distance < samples[i + 1])]
            for vertex in between:
                if clear(points[-1], vertex):
                    links.append((len(points) - 1, len(points)))
                    points.append(vertex)
        if clear(points[-1], end):
            links.append((len(points) - 1, len(points)))
        points.append(end)
    return np.asarray(points), links
