"""Record TMInterface state during manual diagnostic driving."""

import argparse
import json
import math
import select
from pathlib import Path

import numpy as np
from tminterface.constants import (
    SIM_HAS_DYNA,
    SIM_HAS_INPUT_STATE,
    SIM_HAS_PLAYER_INFO,
    SIM_HAS_SCENE_MOBIL,
    SIM_HAS_SIMULATION_WHEELS,
)
from tminterface.structs import SimStateData

from reward_system.config import STEP_PERIOD_MS
from trackmania_client import MessageType, TrackmaniaClient
from race_environment.telemetry import wheel_contacts
from trackmania_checkpoints import checkpoint_data


def describe_state(state, race_time_ms):
    if len(state.data) < SimStateData.min_size:
        raise ValueError(f"TMInterface snapshot is too short: {len(state.data)} bytes")

    flags = state.flags
    record = {
        "type": "step",
        "race_time_ms": race_time_ms,
        "version": state.version,
        "context_mode": state.context_mode,
        "flags": flags,
        "state_bytes": len(state.data),
    }

    if flags & SIM_HAS_DYNA:
        dynamics = state.dyna.current_state
        rotation = np.asarray(state.rotation_matrix, dtype=float)
        record["dynamics"] = {
            "position": state.position,
            "world_velocity": state.velocity,
            "angular_speed": list(dynamics.angular_speed),
            "rotation": rotation.tolist(),
            "quaternion": list(dynamics.quat),
            "velocity_by_rotation_transpose": (rotation.T @ state.velocity).tolist(),
            "velocity_by_rotation": (rotation @ state.velocity).tolist(),
        }

    if flags & SIM_HAS_SCENE_MOBIL:
        car = state.scene_mobil
        sync = car.sync_vehicle_state
        record["vehicle"] = {
            "local_speed": list(car.current_local_speed),
            "sync_forward_speed": sync.speed_forward,
            "sync_sideward_speed": sync.speed_sideward,
            "rpm": car.engine.actual_rpm,
            "gear": car.engine.gear,
            "gearbox_state": car.gearbox_state,
            "turbo": sync.is_turbo,
            "lateral_contact": car.has_any_lateral_contact,
        }

    if flags & SIM_HAS_SIMULATION_WHEELS:
        wheels = []
        for index, grounded in enumerate(wheel_contacts(state)):
            wheel = state.simulation_wheels[index]
            contact = wheel.real_time_state
            wheels.append({
                "index": index,
                "offset": list(wheel.offset_from_vehicle),
                "steerable": wheel.steerable,
                "ground_contact": bool(grounded),
                "sliding": contact.is_sliding,
                "material_id": contact.contact_material_id,
                "damper_absorb": contact.damper_absorb,
                "ground_contacts": contact.nb_ground_contacts,
            })
        record["wheels"] = wheels

    if flags & SIM_HAS_INPUT_STATE:
        record["inputs"] = {
            "accelerate": state.input_accelerate,
            "brake": state.input_brake,
            "left": state.input_left,
            "right": state.input_right,
            "steer": state.input_steer,
            "gas": state.input_gas,
        }

    if flags & SIM_HAS_PLAYER_INFO:
        player = state.player_info
        record["race"] = {
            "player_race_time_ms": player.race_time,
            "countdown_time_ms": player.countdown_time,
            "display_speed": player.display_speed,
            "respawns": player.min_respawns,
            "checkpoint": player.cur_checkpoint,
            "checkpoint_count": player.cur_cp_count,
            "lap_checkpoint_count": player.cur_lap_cp_count,
            "lap": player.cur_lap,
            "finished": player.race_finished,
            "checkpoint_data": checkpoint_data(state),
        }

    return record


def json_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


class ObservationRecorder:
    def __init__(self, track_dir):
        from race_environment.observations import DEFAULT_OBSERVATION_OPTIONS
        from trackmania_env import TrackmaniaEnv

        self.env = TrackmaniaEnv(track_dir, **DEFAULT_OBSERVATION_OPTIONS)
        self.fields = self.env.observation_fields()
        self.previous_time = None
        self.previous_respawns = None

    def capture(self, state, record):
        time_ms = record["race_time_ms"]
        race = record.get("race", {})
        if time_ms < 0 or race.get("finished"):
            self.previous_time = None
            return
        if not all(key in record for key in ("dynamics", "wheels", "race")):
            record["observation_error"] = "Missing required telemetry"
            return
        respawns = race["respawns"]
        if (self.previous_time is None or time_ms < self.previous_time
                or self.previous_respawns != respawns):
            self.env.road_guidance.reset()
        elif time_ms == self.previous_time:
            return
        self.previous_time = time_ms
        self.previous_respawns = respawns
        control_names = ("left", "right", "accelerate", "brake")
        inputs = record.get("inputs")
        controls = tuple(inputs[name] for name in control_names) if inputs is not None else (False,) * 4
        airborne = not any(wheel["ground_contact"] for wheel in record["wheels"])
        values = self.env.observation_from_state(state, controls, airborne=airborne)
        observation = dict(zip(self.fields, values.tolist(), strict=True))
        if inputs is None:
            for name in ("previous_left", "previous_right", "previous_gas", "previous_brake"):
                observation[name] = None
        record["observation"] = observation


def record_callbacks(client, output, step_ms, *, observation_recorder=None):
    client.connect()
    client.set_step_period(step_ms)
    client.acknowledge(MessageType.CONNECT)

    print("Recording is ready. Load a track and drive. Press Ctrl+C to stop recording.", flush=True)
    event_names = {
        MessageType.CHECKPOINT_CHANGED: "checkpoint",
        MessageType.LAP_CHANGED: "lap",
    }
    last_step_ms = None
    while True:
        # Stay connected in menus and between races. Once a message begins,
        # a socket timeout still aborts an incomplete packet.
        if not select.select([client.sock], [], [], 1)[0]:
            continue
        message = client.read_int()
        if message == MessageType.RUN_STEP:
            last_step_ms = client.read_int()
            state = client.get_state()
            client.acknowledge(message)
            record = describe_state(state, last_step_ms)
            if observation_recorder is not None:
                observation_recorder.capture(state, record)
        elif message in event_names:
            record = {
                "type": event_names[message],
                "last_step_ms": last_step_ms,
                "current": client.read_int(),
                "target": client.read_int(),
            }
            client.acknowledge(message)
        else:
            raise RuntimeError(f"Unexpected TMInterface callback: {message}")

        output.write(json.dumps(json_safe(record), allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step-ms", type=int, default=STEP_PERIOD_MS)
    parser.add_argument("--track-dir", type=Path,
                        help="Also record the current training inputs for this prepared track")
    args = parser.parse_args()
    if args.step_ms <= 0 or args.step_ms % 10 != 0:
        parser.error("--step-ms must be a positive multiple of 10")

    observation_recorder = ObservationRecorder(args.track_dir) if args.track_dir else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    client = TrackmaniaClient()
    with args.output.open("x", encoding="utf-8", buffering=1) as output:
        try:
            record_callbacks(client, output, args.step_ms, observation_recorder=observation_recorder)
        except KeyboardInterrupt:
            print(f"Saved to {args.output}")
        finally:
            client.disconnect()


if __name__ == "__main__":
    main()
