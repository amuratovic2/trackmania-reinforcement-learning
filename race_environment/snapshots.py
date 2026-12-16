"""Read, capture and restore checkpoint episode data."""

import json

import numpy as np
from tminterface.structs import SimStateData

from race_environment.protocol import REQUIRED_FLAGS


def load_checkpoint(path, observation_space):
    with np.load(path, allow_pickle=False) as capture:
        state = SimStateData(capture["state"].tobytes())
        metadata = json.loads(capture["metadata"].item())
        observation = capture["observation"].copy()
    if (metadata["format_version"] != 1 or not observation_space.contains(observation)
            or (state.flags & REQUIRED_FLAGS) != REQUIRED_FLAGS
            or state.player_info.race_finished):
        raise ValueError(f"Incompatible checkpoint snapshot: {path}")
    return state, metadata, observation


def restore_checkpoint_context(env, metadata):
    for component, key in (
        (env.tracker, "segment_tracker"), (env.road_guidance, "road_guidance"),
        (env.respawns, "respawn_tracker"), (env.wall_impact, "wall_impact"),
        (env.stuck, "stuck_detector"), (env.falls, "fall_detector"),
        (env.rewards, "rewards"), (env.rewards.virtual, "virtual_pace"),
    ):
        if component is None or metadata[key] is None:
            continue
        values = metadata[key]
        for name in ("checkpoint_segments", "checkpoint_progress"):
            if name in values:
                values[name] = {int(k): v for k, v in values[name].items()}
        vars(component).update(values)
    env.rewards.total_reward = 0.0


def checkpoint_snapshot(env, state, action, controls):
    """Capture the current paused TMInterface tick and Python episode state."""
    road = env.road_guidance
    rewards = env.rewards
    virtual = rewards.virtual
    metadata = {
        "format_version": 1,
        "race_time_ms": env._race_time,
        "checkpoint": env.section_end,
        "checkpoint_time_ms": rewards.passed_checkpoints[env.section_end - 1],
        "position": list(state.position),
        "velocity": list(state.velocity),
        "rotation": np.asarray(state.rotation_matrix).tolist(),
        "previous_action": action,
        "previous_controls": controls,
        "segment_tracker": {name: getattr(env.tracker, name) for name in (
            "current_segment", "localized", "missed_updates",
        )},
        "road_guidance": ({
            "previous_distance": (None if road.previous_distance is None
                                  else float(road.previous_distance)),
            "previous_section": (None if road.previous_section is None
                                 else int(road.previous_section)),
            "missed_steps": road.missed_steps,
        } if road is not None else None),
        "respawn_tracker": vars(env.respawns).copy(),
        "wall_impact": vars(env.wall_impact).copy(),
        "stuck_detector": vars(env.stuck).copy() if env.stuck is not None else None,
        "fall_detector": {name: getattr(env.falls, name) for name in (
            "off_track_since", "outside_footprint_since", "overturned_since",
        )},
        "rewards": {name: getattr(rewards, name) for name in (
            "progress", "total_reward", "previous_time", "checkpoint_progress",
            "passed_checkpoints", "splits", "checkpoint_reference_times_ms",
        )},
        "pace_state": rewards.pace.snapshot() if rewards.pace is not None else None,
        "virtual_pace": ({
            "previous": virtual.previous,
            "crossings": virtual.crossings,
            "paid_crossings": virtual.paid_crossings,
            "references": virtual.references,
        } if virtual is not None else None),
    }
    del metadata["respawn_tracker"]["tracker"]
    return bytes(state.data), metadata
