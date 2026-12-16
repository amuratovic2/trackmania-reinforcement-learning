"""Provide local vehicle alignment and upcoming route geometry."""
import numpy as np

from map_processing.centerline import road_sections
from map_processing.preview_geometry import PreviewGeometry, WIDTH_SCALE_METRES
from map_processing.road_width import RoadWidth


LOOKAHEAD_METRES = (20, 50)
EXTENDED_LOOKAHEAD_METRES = (20, 40, 60, 80, 100)
ELEVATION_LOOKAHEAD_METRES = (15, 40)
ELEVATION_SCALE = 40.0
FIXED_ROUTE_PREVIEW_METRES = (5, 10, 20, 40)
DYNAMIC_ROUTE_PREVIEW_MIN_METRES = np.array([55, 75, 100, 130])
DYNAMIC_ROUTE_PREVIEW_SECONDS = np.array([0.6, 0.9, 1.2, 1.6])
ROUTE_PREVIEW_SCALE_METRES = 256.0
LANDING_LOOKAHEAD_METRES = 100.0
AIRBORNE_CLEARANCE_METRES = 50.0


def route_preview(s, road, local_s, position, rotation, speed, geometry=None):
    """Sample the current route in the vehicle frame. Mask points beyond its end."""
    dynamic_offsets = np.maximum(DYNAMIC_ROUTE_PREVIEW_MIN_METRES,
                                 speed * DYNAMIC_ROUTE_PREVIEW_SECONDS)
    targets = local_s + np.r_[FIXED_ROUTE_PREVIEW_METRES, dynamic_offsets]
    valid = targets <= s[-1]
    points = np.column_stack([np.interp(targets, s, axis) for axis in road.T])
    local_points = (points - position) @ rotation / ROUTE_PREVIEW_SCALE_METRES
    local_points[~valid] = 0.0
    fields = (local_points, valid)
    if geometry is not None:
        fields += (geometry.observation(targets),)
    return np.column_stack(fields).ravel()


def continuous_runs(root, *, extended):
    """Join routes across shared checkpoint endpoints and retain confirmed jumps."""
    pending = None
    for points, links, jumps in road_sections(root, connect_jumps=True, include_jumps=True):
        if not links:
            continue
        jump_links = set(jumps)
        links = np.asarray(links)
        breaks = np.flatnonzero(np.diff(links[:, 0]) != 1) + 1
        for run in np.split(links, breaks):
            road = points[run[0, 0]:run[-1, 1] + 1]
            airborne = np.array([tuple(link) in jump_links for link in run])
            if extended and pending is not None and np.linalg.norm(pending[0][-1] - road[0]) < 1e-3:
                pending = (np.concatenate((pending[0], road[1:])),
                           np.concatenate((pending[1], airborne)),
                           (*pending[2], len(pending[0]) - 1))
            else:
                if pending is not None:
                    yield pending
                pending = road, airborne, ()
    if pending is not None:
        yield pending


class RoadGuidance:
    def __init__(self, root, *, extended=False, preview=False, preview_geometry=False, current_road_edges=False):
        self.preview = preview
        self.preview_geometry = preview_geometry
        self.extended = extended
        self.lookahead = EXTENDED_LOOKAHEAD_METRES if extended else LOOKAHEAD_METRES
        self.elevation_lookahead = ELEVATION_LOOKAHEAD_METRES if extended else ()
        road_width = RoadWidth(root) if extended else None
        self.current_road_edges = road_width if current_road_edges else None
        starts, vectors, distances, headings, sections = [], [], [], [], []
        flight_lows, flight_highs, flight_ends = [], [], []
        start_angles, end_angles, start_widths, end_widths = [], [], [], []
        flight_segments = []
        self.profiles = []
        self.route_points = []
        self.geometry_profiles = []
        offset = 0.0
        for road, airborne, joins in continuous_runs(root, extended=extended):
            lengths = np.linalg.norm(np.diff(road, axis=0), axis=1)
            s = np.r_[0.0, np.cumsum(lengths)]
            xz = road[:, [0, 2]]
            tangent = np.stack([
                np.interp(s + 6, s, coordinate) - np.interp(s - 6, s, coordinate)
                for coordinate in xz.T
            ], axis=1)
            angle = np.unwrap(np.arctan2(tangent[:, 0], tangent[:, 1]))
            widths = np.array([
                road_width.measure(point, heading) for point, heading in zip(road, angle)
            ]) if road_width is not None else np.full((len(road), 2), 20.0)
            start_angles.extend(angle[:-1])
            end_angles.extend(angle[1:])
            start_widths.extend(widths[:-1])
            end_widths.extend(widths[1:])
            flight_segments.extend(airborne)
            self.route_points.append(road)
            if preview_geometry:
                self.geometry_profiles.append(PreviewGeometry(s, road, airborne, road_width, joins=joins))
            self.profiles.append((s, angle, road[:, 1], s[:-1][airborne], s[1:][airborne]))
            low = np.full(len(lengths), np.inf)
            high = np.full(len(lengths), -np.inf)
            flight_end = np.full(len(lengths), -np.inf)
            for jump in np.flatnonzero(airborne):
                end = s[jump + 1] + LANDING_LOOKAHEAD_METRES
                receiving = (s[:-1] >= s[jump]) & (s[:-1] <= end)
                low[receiving], high[receiving] = sorted(road[jump:jump + 2, 1])
                flight_end[receiving] = end
            flight_lows.extend(low)
            flight_highs.extend(high)
            flight_ends.extend(flight_end)
            starts.extend(road[:-1])
            vectors.extend(np.diff(road, axis=0))
            distances.extend(s[:-1] + offset)
            headings.extend(s[:-1])
            sections.extend([len(self.profiles) - 1] * len(lengths))
            offset += s[-1]
        if not starts:
            raise ValueError("The map has no usable centerline for road guidance.")
        self.starts = np.asarray(starts)
        self.vectors = np.asarray(vectors)
        self.horizontal = self.vectors[:, [0, 2]]
        self.squared_lengths = np.einsum("ij,ij->i", self.horizontal, self.horizontal)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.distances = np.asarray(distances)
        self.segment_ends = self.distances + self.lengths
        self.projection_lengths = np.maximum(self.squared_lengths, 1e-9)
        self.section_distances = np.asarray(headings)
        self.sections = np.asarray(sections)
        self.flight_lows = np.asarray(flight_lows)
        self.flight_highs = np.asarray(flight_highs)
        self.flight_ends = np.asarray(flight_ends)
        self.flight_segments = np.asarray(flight_segments)
        self.start_angles = np.asarray(start_angles)
        self.angle_changes = np.asarray(end_angles) - self.start_angles
        self.start_widths = np.asarray(start_widths)
        self.width_changes = np.asarray(end_widths) - self.start_widths
        self.reset()

    def observation_fields(self):
        fields = (["road_edge_left", "road_edge_right", "road_edges_valid"]
                  if self.current_road_edges is not None else ["road_lateral_offset"])
        fields.extend(("heading_along_road", "heading_across_road",
                       "movement_along_road", "movement_across_road"))
        if not self.preview:
            fields.extend(f"road_turn_{distance}m" for distance in self.lookahead)
        for distance in self.elevation_lookahead:
            if not self.preview:
                fields.append(f"route_height_{distance}m")
            fields.append(f"route_jump_{distance}m")
        if self.preview:
            point_fields = ("x", "y", "z", "valid")
            if self.preview_geometry:
                point_fields += ("curvature", "width_left", "width_right", "geometry_valid")
            for point in range(1, 9):
                fields.extend(f"route_point_{point}_{field}" for field in point_fields)
        return [*fields, "road_valid", "movement_valid"]

    def reset(self):
        self.previous_distance = None
        self.previous_section = None
        self.missed_steps = 0

    def locate(self, position, *, airborne=False):
        first, last = 0, len(self.starts)
        if self.previous_distance is not None:
            window = 45 if self.missed_steps < 8 else 120
            # Include adjacent segments at the bounds so the exact projected
            # distance check below handles floating-point boundary cases.
            first = max(0, self.segment_ends.searchsorted(self.previous_distance - window) - 1)
            last = min(last, self.distances.searchsorted(self.previous_distance + window, side="right") + 1)
        candidates = slice(first, last)
        delta = position - self.starts[candidates]
        fraction = np.clip(np.einsum("ij,ij->i", delta[:, [0, 2]], self.horizontal[candidates])
                           / self.projection_lengths[candidates], 0, 1)
        error = delta - fraction[:, None] * self.vectors[candidates]
        lateral_distance = np.hypot(error[:, 0], error[:, 2])
        along = self.distances[candidates] + fraction * self.lengths[candidates]
        height_error = abs(error[:, 1])
        if self.extended:
            # Fast cars can still be airborne over the start of the receiving road.
            envelope_error = np.maximum(
                np.maximum(self.flight_lows[candidates] - position[1], position[1] - self.flight_highs[candidates]), 0
            )
            local = self.section_distances[candidates] + fraction * self.lengths[candidates]
            in_corridor = (local <= self.flight_ends[candidates]) & (self.previous_distance is not None)
            height_error = np.where(in_corridor, np.minimum(height_error, envelope_error), height_error)
        width_limit = 20
        if self.extended:
            angles = self.start_angles[candidates] + fraction * self.angle_changes[candidates]
            sin, cos = np.sin(angles), np.cos(angles)
            lateral = error[:, 0] * cos - error[:, 2] * sin
            longitudinal = error[:, 0] * sin + error[:, 2] * cos
            widths = self.start_widths[candidates] + fraction[:, None] * self.width_changes[candidates]
            width_limit = np.where(lateral >= 0, widths[:, 1], widths[:, 0])
            width_limit = np.where(self.flight_segments[candidates], 20, width_limit)
            # A wide cross-section extends sideways only. Do not snap back
            # to the far end of an earlier road at the same height.
            width_limit = np.where(abs(longitudinal) > 6, np.minimum(width_limit, 20), width_limit)
        height_valid = height_error <= 6
        if self.extended and airborne and self.previous_section is not None:
            # Extend upward only on the continuous route the car was following.
            high_flight = ((self.sections[candidates] == self.previous_section)
                           & (error[:, 1] >= 0)
                           & (error[:, 1] <= AIRBORNE_CLEARANCE_METRES))
            height_valid |= high_flight
            height_error = np.where(high_flight, np.minimum(height_error, 6), height_error)
        valid = (lateral_distance <= width_limit) & height_valid & (self.squared_lengths[candidates] > 1e-9)
        if self.previous_distance is not None:
            valid &= abs(along - self.previous_distance) <= window
        if not valid.any():
            self.missed_steps += 1
            return None
        score = lateral_distance ** 2 + (2 * height_error) ** 2
        index = int(np.argmin(np.where(valid, score, np.inf)))
        self.previous_distance = along[index]
        segment_index = first + index
        self.previous_section = self.sections[segment_index]
        self.missed_steps = 0
        local_s = self.section_distances[segment_index] + fraction[index] * self.lengths[segment_index]
        scale = width_limit[index] if self.extended else 16
        return segment_index, local_s, error[index, [0, 2]], scale

    def observation(self, position, forward, velocity, *, airborne=False, rotation=None):
        location = self.locate(position, airborne=airborne)
        if location is None:
            return (0.0,) * len(self.observation_fields())
        index, local_s, lateral_error, scale = location
        s, angles, heights, takeoffs, landings = self.profiles[self.sections[index]]
        angle = np.interp(local_s, s, angles)
        axis = np.array([np.sin(angle), np.cos(angle)])
        right = np.array([axis[1], -axis[0]])
        heading = forward[[0, 2]]
        movement = velocity[[0, 2]]
        speed = np.linalg.norm(movement)
        moving = speed >= 2.0
        movement = movement / speed if moving else np.zeros(2)
        upcoming = []
        if not self.preview:
            changes = np.interp(local_s + np.asarray(self.lookahead), s, angles) - angle
            upcoming.extend(np.arctan2(np.sin(changes), np.cos(changes)) / np.pi)
            current_height = np.interp(local_s, s, heights)
        for distance in self.elevation_lookahead:
            target = local_s + distance
            crosses_jump = np.any((takeoffs < target) & (landings > local_s))
            if not self.preview:
                height_change = np.interp(target, s, heights) - current_height
                upcoming.append(float(height_change / ELEVATION_SCALE))
            upcoming.append(float(crosses_jump))
        if self.preview:
            section = self.sections[index]
            geometry = self.geometry_profiles[section] if self.preview_geometry else None
            upcoming.extend(route_preview(s, self.route_points[section], local_s,
                                          position, rotation, speed, geometry))
        lateral = float(lateral_error @ right)
        if self.current_road_edges is None:
            edges = (lateral / scale,)
        else:
            edges = self.edge_observation(position, right, angle, lateral, index, local_s,
                                          s, heights)
        return (*edges,
                float(heading @ axis), float(heading @ right),
                float(movement @ axis), float(movement @ right),
                *upcoming, 1.0, float(moving))


    def edge_observation(self, position, right, angle, lateral, index, local_s, s, heights):
        if self.flight_segments[index]:
            return 0.0, 0.0, 0.0
        # Anchor the cross-section to the tracked road level while passing it
        # through the car's horizontal position.
        center = position.copy()
        center[[0, 2]] -= lateral * right
        center[1] = np.interp(local_s, s, heights)
        widths = self.current_road_edges.connected_widths(center, angle)
        if widths is None:
            return 0.0, 0.0, 0.0
        left, right_width = widths
        return (float((left + lateral) / WIDTH_SCALE_METRES),
                float((right_width - lateral) / WIDTH_SCALE_METRES), 1.0)
