"""Synchronous Gymnasium environment for TMNF."""

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from tminterface.constants import SIM_HAS_SCENE_MOBIL

from map_processing.checkpoint_guidance import CheckpointGuidance
from map_processing.collision_query import CollisionWorld
from map_processing.respawn_tracker import RespawnTracker
from map_processing.road_guidance import RoadGuidance
from map_processing.segment_tracker import SegmentTracker
from race_environment.detectors import FallDetector, StuckDetector, WallImpact
from race_environment.observations import (
    CENTRAL_GROUND_LAYOUT, FAN_ANGLES, GROUND_LAYOUT, REVISED_FAN_ANGLES,
    DEFAULT_OBSERVATION_OPTIONS, ForwardSurface, TrackDirection,
    observation_fields, observation_from_state,
)
from race_environment.protocol import REQUIRED_FLAGS, validated_state
from race_environment.snapshots import checkpoint_snapshot, load_checkpoint, restore_checkpoint_context
from race_environment.telemetry import passed_checkpoint_count, wheel_contacts
from reward_system.config import MAX_EPISODE_SECONDS, STEP_PERIOD_MS
from reward_system.reward_engine import RewardEngine
from trackmania_checkpoints import checkpoint_data
from trackmania_client import MessageType, TrackmaniaClient


# Each row is left, right, accelerate, brake.
ACTIONS = (
    (False, False, False, False),
    (False, False, True, False),
    (True, False, True, False),
    (False, True, True, False),
    (False, False, False, True),
    (True, False, False, False),
    (False, True, False, False),
    (True, False, False, True),
    (False, True, False, True),
)
class TrackmaniaEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, track_directory, *, speed=10.0, port=8478,
                 route_guidance=False, reset_when_stuck=False, allow_finish=False,
                 record_finish=None, reload_map=None, forward_surface=False, mask_wheel_contacts=False,
                 compact_observation=False, ignore_road_hits=False, paced_rewards=True,
                 virtual_gates=(), centerline_guidance=False, revised_probes=False,
                 extended_road_guidance=False, route_preview_observation=False,
                 route_preview_geometry=False, current_road_edges=False,
                 checkpoint_guidance=False, section_end=None, capture_checkpoint=False):
        super().__init__()
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("Simulation speed must be finite and positive")

        track_directory = Path(track_directory)
        self.speed = speed
        self.section_end = section_end
        self.capture_checkpoint = capture_checkpoint
        self.section_starts = ()
        self.allow_finish = allow_finish
        self.record_finish = record_finish
        self.reload_map = reload_map
        self._awaiting_map_reload = False
        self.mask_wheel_contacts = mask_wheel_contacts
        self.compact_observation = compact_observation
        self.revised_probes = revised_probes
        if route_preview_observation and not extended_road_guidance:
            raise ValueError("Route preview observations require extended road guidance.")
        if current_road_edges and not extended_road_guidance:
            raise ValueError("Current road edges require extended road guidance.")
        if route_preview_geometry and not route_preview_observation:
            raise ValueError("Preview geometry requires route preview observations.")
        self.route_preview_observation = route_preview_observation
        self.extended_road_guidance = extended_road_guidance
        self.fan_angles = REVISED_FAN_ANGLES if revised_probes else FAN_ANGLES
        self.fan_cosines = np.cos(self.fan_angles)
        self.fan_sines = np.sin(self.fan_angles)
        self.ground_layout = GROUND_LAYOUT[:7] if compact_observation else GROUND_LAYOUT
        if revised_probes:
            self.ground_layout = CENTRAL_GROUND_LAYOUT
        if extended_road_guidance:
            if not centerline_guidance:
                raise ValueError("Extended road guidance requires a centerline.")
            self.ground_layout = ((0, 0),)
        self.client = TrackmaniaClient(port=port)
        self.world = CollisionWorld(track_directory / "geometry_enriched.npz")
        self.tracker = SegmentTracker(track_directory)
        self.forward_surface = ForwardSurface(self.tracker, track_directory) if forward_surface else None
        self.horizontal_drivable = None
        if ignore_road_hits:
            if self.forward_surface is not None:
                self.horizontal_drivable = self.forward_surface.drivable
            else:
                with np.load(track_directory / "geometry_enriched.npz") as data:
                    self.horizontal_drivable = data["drivable_candidate"]
        self.road_guidance = (RoadGuidance(track_directory, extended=extended_road_guidance,
                                          preview=route_preview_observation,
                                          preview_geometry=route_preview_geometry,
                                          current_road_edges=current_road_edges)
                              if centerline_guidance else None)
        if checkpoint_guidance and self.road_guidance is None:
            raise ValueError("Checkpoint guidance requires a centerline.")
        self.checkpoint_guidance = (
            CheckpointGuidance(track_directory, self.road_guidance, self.world)
            if checkpoint_guidance else None
        )
        self.direction = (
            TrackDirection(self.tracker, track_directory)
            if route_guidance and not centerline_guidance else None
        )
        self.stuck = StuckDetector() if reset_when_stuck else None
        if self.stuck is not None:
            self.stuck.reset()
        self.respawns = RespawnTracker(self.tracker)
        self.rewards = RewardEngine(track_directory, paced_rewards=paced_rewards,
                                    virtual_gates=virtual_gates)
        self.wall_impact = WallImpact()
        self.wall_impact.reset()
        self.falls = FallDetector(track_directory, self.tracker)
        self.action_space = spaces.Discrete(len(ACTIONS))
        shape = (len(self.observation_fields()),)
        self.observation_space = spaces.Box(-1.0, 1.0, shape, dtype=np.float32)
        self._pending_callback = None
        self._needs_reset = True
        self._race_time = None
        self._start_state = None
        self._awaiting_rewind_tick = False

    def _connect(self):
        self.client.connect()
        if self.client.is_in_menus():
            raise RuntimeError("Load the requested track in TMNF before resetting the environment.")
        self.client.set_timeout(60_000)
        self.client.set_step_period(STEP_PERIOD_MS)
        self.client.set_speed(self.speed)
        self.client.acknowledge(MessageType.CONNECT)

    def _acknowledge_callback(self):
        self.client.acknowledge(self._pending_callback)
        self._pending_callback = None

    def _wait_step(self, *, capture_finish=False):
        while True:
            message = self.client.read_int()
            if message == MessageType.RUN_STEP:
                self._race_time = self.client.read_int()
                self._pending_callback = message
                return None, None
            if message in (MessageType.CHECKPOINT_CHANGED, MessageType.LAP_CHANGED):
                current = self.client.read_int()
                target = self.client.read_int()
                if message == MessageType.CHECKPOINT_CHANGED and current == target > 0:
                    if capture_finish:
                        # Preserve the result before the plugin clears the finish time.
                        state = self._get_state()
                        self._race_time = int(state.player_info.race_time)
                        self._pending_callback = message
                        return state, current - 1

                    if not self.allow_finish and not self._awaiting_map_reload:
                        self.client.prevent_finish()
                self.client.acknowledge(message)
                continue
            raise RuntimeError(f"Unexpected TMInterface callback: {message}")

    def _get_state(self):
        return validated_state(self.client.get_state())

    def _wait_for_map_reload(self):
        saw_countdown = False
        warned = False
        while True:
            if not self.client.wait_for_callback(10.0):
                if not warned:
                    print(
                        "Waiting for a fresh countdown. If the game is still showing results "
                        "or a loading screen, resume in the game. Training will wait.",
                        flush=True,
                    )
                    warned = True
                continue
            self._wait_step()
            saw_countdown |= self._race_time < 0
            if saw_countdown and self._race_time == 0:
                self._awaiting_map_reload = False
                return
            if self._race_time > 0:
                saw_countdown = False
            self._acknowledge_callback()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._needs_reset = True
        try:
            fresh_start = self._awaiting_map_reload
            if fresh_start:
                self._wait_for_map_reload()
            elif self._pending_callback is None:
                self._connect()
                try:
                    self._wait_step()
                except TimeoutError as error:
                    raise RuntimeError(
                        "No race steps received. Load the track and exit any pause or results screen."
                    ) from error

            self.tracker.reset()
            if self.road_guidance is not None:
                self.road_guidance.reset()
            self.respawns.reset()
            self.rewards.reset()
            self.wall_impact.reset()
            self.falls.reset()
            if self.stuck is not None:
                self.stuck.reset()

            if self.section_starts:
                observation, info = self._reset_from_checkpoint()
                self._needs_reset = False
                return observation, info

            if fresh_start:
                self._awaiting_rewind_tick = False
                self.client.set_speed(self.speed)
                state = self._get_state()
            elif self._start_state is not None:
                # Rewind every attempt from a normal RUN_STEP callback.
                if self._pending_callback != MessageType.RUN_STEP:
                    self._acknowledge_callback()
                    self._wait_step()
                state = self._start_state
                self.client.rewind_to_state(state)
                self._race_time = 0
                self._awaiting_rewind_tick = True
            else:
                self._awaiting_rewind_tick = False
                self.client.set_input(*ACTIONS[0])
                if self._race_time >= 0:
                    self.client.give_up()
                    self._acknowledge_callback()
                    for _ in range(100):
                        self._wait_step()
                        if self._race_time < 0:
                            break
                        self._acknowledge_callback()
                    else:
                        raise RuntimeError("TMNF did not start a countdown after GiveUp.")

                while self._race_time < 0:
                    self._acknowledge_callback()
                    self._wait_step()
                if self._race_time != 0:
                    raise RuntimeError(f"Expected TMNF start at 0 ms, got {self._race_time} ms.")

                state = self._get_state()
            if state.player_info.race_finished:
                raise RuntimeError("TMNF reported a finished snapshot at the start of a race.")
            self._start_state = state
            vehicle = self._read_vehicle(state)
            info = self._process_state(state, vehicle=vehicle)
            observation = self._observation(
                state, 0, airborne=not any(info["wheel_contacts"]), vehicle=vehicle,
            )
        except Exception:
            self.close()
            raise

        self._needs_reset = False
        return observation, info

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before stepping.")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")

        try:
            previous_time = self._race_time
            self.client.set_input(*ACTIONS[action])
            self._acknowledge_callback()
            state, finish_checkpoint_count = self._wait_step(capture_finish=True)
            if self._awaiting_rewind_tick:
                # A plugin can deliver the restored callback before advancing.
                if self._race_time == previous_time and finish_checkpoint_count is None:
                    self.client.set_input(*ACTIONS[action])
                    self._acknowledge_callback()
                    state, finish_checkpoint_count = self._wait_step(capture_finish=True)
                if not previous_time < self._race_time <= previous_time + STEP_PERIOD_MS:
                    raise RuntimeError(
                        f"TMNF did not rewind to {previous_time} ms (tick {self._race_time} ms)."
                    )
                self._awaiting_rewind_tick = False
            now = self._race_time
            if now < previous_time:
                raise RuntimeError("TMNF restarted the race outside Gymnasium reset().")
            if state is None:
                state = self._get_state()
            if now == previous_time and finish_checkpoint_count is None and not state.player_info.race_finished:
                raise RuntimeError("TMNF repeated a race tick before finishing.")
            vehicle = self._read_vehicle(state)
            info = self._process_state(state, finish_checkpoint_count=finish_checkpoint_count, vehicle=vehicle)
            if finish_checkpoint_count is not None or state.player_info.race_finished:
                self._handle_finish(now, info)
            observation = self._observation(
                state, action, airborne=not any(info["wheel_contacts"]), vehicle=vehicle,
            )
            if (self.capture_checkpoint and info["end_reason"] == f"CP{self.section_end} reached"
                    and len(self.rewards.passed_checkpoints) >= self.section_end):
                info["checkpoint_snapshot"] = self._checkpoint_snapshot(state, action)

        except Exception:
            self.close()
            raise

        self._needs_reset = info["terminated"] or info["truncated"]
        return observation, info["reward"], info["terminated"], info["truncated"], info

    def _handle_finish(self, now, info):
        reload_after_record = False
        try:
            if self.record_finish is not None and info["race_finished"]:
                record = self.record_finish(self.client, now)
                reload_after_record = bool(record and self.reload_map and not self.allow_finish)
            if reload_after_record:
                print("New track record. TMNF is finishing the race and reloading the track.", flush=True)
                self.client.set_input(*ACTIONS[0])
                self.client.set_speed(1.0)
                self.client.execute_command(f'trackmania_rl_reload {self.reload_map}')
                self._acknowledge_callback()
                self._awaiting_map_reload = True
        finally:
            if not self.allow_finish and not self._awaiting_map_reload:
                self.client.prevent_finish()

    def _reset_from_checkpoint(self):
        path = self.section_starts[np.random.randint(len(self.section_starts))]
        state, metadata, observation = load_checkpoint(path, self.observation_space)
        if self._pending_callback != MessageType.RUN_STEP:
            self._acknowledge_callback()
            self._wait_step()
        self.client.rewind_to_state(state)
        self._race_time = metadata["race_time_ms"]
        self._awaiting_rewind_tick = True

        restore_checkpoint_context(self, metadata)
        return observation, {"position": tuple(metadata["position"]), "race_time_ms": self._race_time,
                             "progress": self.rewards.progress, "respawns": self.respawns.previous_respawns,
                             "end_reason": None}

    def _checkpoint_snapshot(self, state, action):
        return checkpoint_snapshot(self, state, action, ACTIONS[action])

    def _read_vehicle(self, state):
        return tuple(state.position), tuple(state.velocity), wheel_contacts(state)

    def _process_state(self, state, *, finish_checkpoint_count=None, vehicle=None):
        position, velocity, contacts = self._read_vehicle(state) if vehicle is None else vehicle
        player = state.player_info
        race_finished = finish_checkpoint_count is not None or player.race_finished
        telemetry = {
            "min_respawns": int(player.min_respawns),
            "cur_checkpoint": int(player.cur_checkpoint),
        }
        event = self.respawns.before_update(telemetry)
        grounded = any(contacts)
        segment = self.tracker.update(position, airborne=not grounded)
        checkpoint = self.respawns.after_update(telemetry, segment)
        rollback = event
        unknown_anchor = (
            event is not None and event["checkpoint"] not in self.rewards.checkpoint_progress
        )
        if unknown_anchor:
            # Conservative fallback for a checkpoint passed while unlocalized.
            rollback = {**event, "checkpoint": 0}

        if event is not None:
            if self.road_guidance is not None:
                self.road_guidance.reset()
            self.falls.reset()
            if self.stuck is not None:
                self.stuck.reset()
        off_track = False
        overturned = False
        stuck = False
        speed = math.hypot(*velocity)
        if not race_finished:
            off_track = self.falls.update(self._race_time, position, velocity[1], grounded)
            overturned = self.falls.update_overturned(
                self._race_time, state.dyna.current_state.rotation[1, 1], speed
            )
            if self.stuck is not None:
                prospective_progress = self.rewards.progress
                if rollback is not None:
                    prospective_progress = self.rewards.checkpoint_progress[rollback["checkpoint"]]
                elif segment is not None:
                    prospective_progress = float(self.rewards.values[segment])
                stuck = self.stuck.update(self._race_time, position, prospective_progress, grounded)

        checkpoint_count = passed_checkpoint_count(player)
        if finish_checkpoint_count is not None:
            checkpoint_count = finish_checkpoint_count
        checkpoint_times = ()
        if checkpoint_count > len(self.rewards.passed_checkpoints):
            entries = checkpoint_data(state).get("times", ())
            checkpoint_times = [int(entry["time_ms"]) for entry in entries[:checkpoint_count]]

        wall_penalty = 0.0
        if event is not None or not state.flags & SIM_HAS_SCENE_MOBIL:
            impacts = self.wall_impact.count
            self.wall_impact.reset()
            self.wall_impact.count = impacts
        else:
            vx, _, vz = velocity
            wall_penalty = self.wall_impact.update(
                self._race_time, math.hypot(vx, vz) * 3.6,
                state.scene_mobil.has_any_lateral_contact,
                race_finished or off_track or overturned or stuck
                or self._race_time >= MAX_EPISODE_SECONDS * 1000,
            )
        result = self.rewards.step(
            self._race_time, segment, rollback, checkpoint, race_finished,
            off_track=off_track or overturned or stuck,
            checkpoint_times=checkpoint_times,
            wall_penalty=wall_penalty,
            position=position,
        )
        if self.section_end is not None and checkpoint_count >= self.section_end and not race_finished:
            result.update(terminated=True, truncated=False, end_reason=f"CP{self.section_end} reached")
        elif overturned and not off_track:
            result["end_reason"] = "overturned"
        elif stuck and not off_track:
            result["end_reason"] = "stuck"
        return {
            **result,
            "race_time_ms": self._race_time,
            "position": position,
            "speed_kmh": speed * 3.6,
            "wheel_contacts": contacts,
            "wall_impacts": self.wall_impact.count,
            "segment_id": segment,
            "respawns": telemetry["min_respawns"],
            "unknown_respawn_anchor": unknown_anchor,
        }

    def observation_fields(self):
        return observation_fields(self)

    def observation_from_state(self, state, controls, *, airborne=False):
        return observation_from_state(self, state, controls, self._race_time, airborne=airborne)

    def _observation(self, state, action, *, airborne=False, vehicle=None):
        return observation_from_state(
            self, state, ACTIONS[action], self._race_time, airborne=airborne, vehicle=vehicle,
        )

    def close(self):
        try:
            try:
                if self._pending_callback is not None:
                    self.client.set_input(*ACTIONS[0])
                    self.client.set_speed(1.0)
            finally:
                self.client.disconnect()
        except OSError:
            pass
        finally:
            self._needs_reset = True
            self._pending_callback = None
            self._race_time = None
            self._start_state = None
            self._awaiting_rewind_tick = False
            self._awaiting_map_reload = False
