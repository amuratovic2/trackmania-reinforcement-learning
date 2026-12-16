"""Precompute road cross-sections and signed horizontal curvature for preview samples."""

import numpy as np


CURVATURE_HALF_WINDOW = 4.0
CURVATURE_SCALE = 0.1
WIDTH_SCALE_METRES = 128.0


class PreviewGeometry:
    def __init__(self, distance, road, jumps, road_width, *, joins=()):
        self.distance = distance
        self.jumps = jumps
        self.values = np.zeros((len(road), 3))
        self.valid = np.zeros(len(road), dtype=bool)

        delta = np.diff(road[:, [0, 2]], axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        breaks = np.flatnonzero(jumps | (lengths < 1e-6))
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks + 1, len(road)]
        ground_runs = []
        for start, end in zip(starts, ends):
            bounds = [start, *(join for join in joins if start < join < end - 1), end - 1]
            ground_runs.extend(zip(bounds, bounds[1:]))
        for start, last in ground_runs:
            end = last + 1
            if end - start < 2:
                continue
            horizontal = np.r_[0., np.cumsum(lengths[start:end - 1])]
            midpoints = (horizontal[:-1] + horizontal[1:]) / 2
            vectors = delta[start:end - 1]
            headings = np.unwrap(np.arctan2(vectors[:, 0], vectors[:, 1]))
            low = horizontal - CURVATURE_HALF_WINDOW
            high = horizontal + CURVATURE_HALF_WINDOW
            change = np.interp(high, midpoints, headings) - np.interp(low, midpoints, headings)
            curvature = np.arctan2(np.sin(change), np.cos(change)) / (high - low)
            interior = (low >= 0) & (high <= horizontal[-1])
            angles = np.interp(horizontal, midpoints, headings)
            for index in np.flatnonzero(interior):
                widths = road_width.connected_widths(road[start + index], angles[index])
                if widths is not None:
                    self.values[start + index] = curvature[index], *widths
                    self.valid[start + index] = True

    def sample(self, targets):
        """Return physical values and require support at both interpolation endpoints."""
        right = np.clip(np.searchsorted(self.distance, targets), 0, len(self.distance) - 1)
        exact = self.distance[right] == targets
        left = np.where(exact, right, np.maximum(right - 1, 0))
        valid = (self.valid[left] & self.valid[right] & (targets >= self.distance[0])
                 & (targets <= self.distance[-1]))
        valid &= ~((left != right) & self.jumps[np.minimum(left, len(self.jumps) - 1)])
        values = np.column_stack([
            np.interp(targets, self.distance, axis) for axis in self.values.T
        ])
        values[~valid] = 0.0
        return values, valid

    def observation(self, targets):
        values, valid = self.sample(targets)
        values /= (CURVATURE_SCALE, WIDTH_SCALE_METRES, WIDTH_SCALE_METRES)
        return np.column_stack((values, valid))
