"""Detect impacts and conditions that end an attempt."""

import json
import math

import numpy as np
from scipy.spatial import cKDTree
from shapely import intersects_xy, prepare, union_all
from shapely.geometry import Point

FALL_FLOOR_MARGIN = 3.0
OFF_TRACK_DROP = 8.0
OFF_TRACK_DISTANCE = 12.0
OFF_TRACK_GROUNDED_MS = 1_000
TRACK_EDGE_MARGIN_M = 2.0
SPAWN_MARGIN_M = 5.0
OVERTURNED_MS = 1_500
OVERTURNED_MAX_SPEED = 2.0
STUCK_MS = 5_000
STUCK_MOVEMENT_M = 2.0


class WallImpact:
    def reset(self):
        self.previous_speed = None
        self.previous_time = None
        self.contact_since = None
        self.contact = False
        self.clear_since = None
        self.started = None
        self.loss = 0.0
        self.count = 0

    def update(self, time_ms, speed, contact, ended):
        scrape_penalty = 0.0
        if contact:
            if self.contact_since is None:
                self.contact_since = time_ms
            else:
                scrape_ms = max(0, time_ms - max(self.previous_time, self.contact_since + 200))
                scrape_penalty = -2.0 * scrape_ms / 1000.0
            if not self.contact and self.previous_speed is not None:
                self.started = time_ms
                self.entry_speed = self.previous_speed
                self.loss = 0.0
            self.contact = True
            self.clear_since = None
        else:
            if self.contact:
                if self.clear_since is None:
                    self.clear_since = time_ms
                if time_ms - self.clear_since >= 200:
                    self.contact = False
                    self.contact_since = None

        self.previous_speed = speed
        self.previous_time = time_ms
        if self.started is None:
            return scrape_penalty
        age = time_ms - self.started
        if age <= 200:
            self.loss = max(self.loss, self.entry_speed - speed)
        if age < 200 and not ended:
            return scrape_penalty
        self.started = None
        if self.loss < 10.0:
            return scrape_penalty
        self.count += 1
        return scrape_penalty - self.loss / 10.0


class StuckDetector:
    def reset(self):
        self.anchor = None
        self.since = 0
        self.best_progress = 0.0

    def update(self, time_ms, position, progress, grounded):
        advanced = progress > self.best_progress
        self.best_progress = max(progress, self.best_progress)
        moving = self.anchor is None or math.dist(position, self.anchor) >= STUCK_MOVEMENT_M
        if not grounded or moving or advanced:
            self.anchor = tuple(position)
            self.since = time_ms
        return grounded and time_ms - self.since >= STUCK_MS


class FallDetector:
    def __init__(self, track_directory, tracker):
        with np.load(track_directory / "geometry_enriched.npz") as geometry:
            heights = geometry["triangles"][geometry["drivable_candidate"], :, 1]
            self.floor = float(heights.min()) - FALL_FLOOR_MARGIN
        with np.load(track_directory / "navigation_samples.npz") as samples:
            self.surface = cKDTree(samples["positions"])
        reachable = {tracker.start_segment}
        pending = [tracker.start_segment]
        while pending:
            for segment in tracker.forward[pending.pop()]:
                if segment not in reachable:
                    reachable.add(segment)
                    pending.append(segment)
        waypoints = json.loads((track_directory / "waypoints.json").read_text())
        spawn = next(w["spawn_position"] for w in waypoints if w["type"] == "Start")
        self.finish_bounds = [
            (w["bounds_min"], w["bounds_max"])
            for w in waypoints
            if w["type"] == "Finish" and "bounds_min" in w and "bounds_max" in w
        ]
        footprint = union_all([tracker.polygons[i] for i in sorted(reachable)])
        self.footprint = footprint.buffer(TRACK_EDGE_MARGIN_M).union(
            Point(spawn[0], spawn[2]).buffer(SPAWN_MARGIN_M)
        )
        prepare(self.footprint)
        self.reset()

    def reset(self):
        self.last_track_height = None
        self.off_track_since = None
        self.outside_footprint_since = None
        self.overturned_since = None

    def update_overturned(self, time_ms, up_y, speed):
        if up_y >= -0.5 or speed >= OVERTURNED_MAX_SPEED:
            self.overturned_since = None
            return False
        if self.overturned_since is None:
            self.overturned_since = time_ms
        return time_ms - self.overturned_since >= OVERTURNED_MS

    def update(self, time_ms, position, vertical_speed, grounded):
        height = position[1]
        if height < self.floor and (grounded or vertical_speed < -1):
            return True

        # Finish blocks can extend beyond the sampled driving polygons.
        # Let the game resolve the actual finish trigger in that volume.
        if not grounded or any(
            all(low <= value <= high for value, low, high in zip(position, lower, upper))
            for lower, upper in self.finish_bounds
        ):
            self.off_track_since = None
            self.outside_footprint_since = None
            return False

        if intersects_xy(self.footprint, position[0], position[2]):
            self.outside_footprint_since = None
        elif self.outside_footprint_since is None:
            self.outside_footprint_since = time_ms
        elif time_ms - self.outside_footprint_since >= OFF_TRACK_GROUNDED_MS:
            return True

        distance, _ = self.surface.query(position, distance_upper_bound=OFF_TRACK_DISTANCE)
        if math.isfinite(distance):
            self.last_track_height = height
            self.off_track_since = None
            return False

        if self.last_track_height is None or self.last_track_height - height < OFF_TRACK_DROP:
            self.off_track_since = None
            return False

        if self.off_track_since is None:
            self.off_track_since = time_ms
        return time_ms - self.off_track_since >= OFF_TRACK_GROUNDED_MS
