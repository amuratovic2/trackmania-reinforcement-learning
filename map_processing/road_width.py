"""Measure the connected road span across the fitted centerline."""

import numpy as np
from shapely import LineString, STRtree, get_parts

from map_processing.centerline import RoadMask


class RoadWidth:
    def __init__(self, root):
        segments = RoadMask(root).segments
        self.polygons = [polygon for _, _, _, polygon in segments]
        self.heights = np.array([(low, high) for _, low, high, _ in segments])
        self.index = STRtree(self.polygons)
        bounds = np.array([polygon.bounds for polygon in self.polygons])
        self.span = np.linalg.norm(bounds[:, 2:].max(axis=0) - bounds[:, :2].min(axis=0))

    def measure(self, point, angle):
        widths = self.connected_widths(point, angle)
        return tuple(max(width, 1.0) for width in widths) if widths is not None else (20.0, 20.0)

    def connected_widths(self, point, angle):
        """Return measured half-widths, or None when the center has no road support."""
        center = point[[0, 2]]
        right = np.array([np.cos(angle), -np.sin(angle)])
        line = LineString([center - self.span * right, center + self.span * right])
        intervals = []
        for index in self.index.query(line, predicate="intersects"):
            low, high = self.heights[index]
            if not low - 1 <= point[1] <= high + 1:
                continue
            for part in get_parts(self.polygons[index].intersection(line)):
                if part.geom_type == "LineString":
                    offsets = (np.asarray(part.coords) - center) @ right
                    intervals.append((offsets.min(), offsets.max()))

        spans = []
        for left, right in sorted(intervals):
            # Neighboring segment polygons can have small seams.
            if spans and left <= spans[-1][1] + 0.05:
                spans[-1][1] = max(spans[-1][1], right)
            else:
                spans.append([left, right])
        for left, right in spans:
            if left <= 0.05 and right >= -0.05:
                return max(-left, 0.0), max(right, 0.0)
        return None
