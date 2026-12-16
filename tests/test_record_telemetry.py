import io
import json
import struct
from unittest.mock import Mock

import pytest
from tminterface.constants import (
    SIM_HAS_DYNA,
    SIM_HAS_INPUT_STATE,
    SIM_HAS_PLAYER_INFO,
    SIM_HAS_SCENE_MOBIL,
    SIM_HAS_SIMULATION_WHEELS,
)
from tminterface.structs import SimStateData

from tools import record_telemetry
from trackmania_client import MessageType


def test_record_callbacks(monkeypatch):
    base = SimStateData()
    offset = base.cp_data.master_offset
    checkpoint_bytes = struct.pack("<9i", 0, 2, 1, 0, 2, 100, 0, 300, 0)
    state = SimStateData(base.data[:offset] + checkpoint_bytes)
    state.flags = (
        SIM_HAS_DYNA | SIM_HAS_INPUT_STATE | SIM_HAS_PLAYER_INFO
        | SIM_HAS_SCENE_MOBIL | SIM_HAS_SIMULATION_WHEELS
    )
    state.dyna.current_state.rotation = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    state.dyna.current_state.linear_speed = [50, 0, 0]
    state.simulation_wheels[1].real_time_state.has_ground_contact = True

    client = Mock()
    client.get_state.return_value = state
    client.read_int.side_effect = [
        MessageType.RUN_STEP, 100,
        MessageType.CHECKPOINT_CHANGED, 1, 3,
        MessageType.LAP_CHANGED, 1, 2,
        KeyboardInterrupt,
    ]
    monkeypatch.setattr(record_telemetry.select, "select", lambda *_: ([client.sock], [], []))
    output = io.StringIO()

    with pytest.raises(KeyboardInterrupt):
        record_telemetry.record_callbacks(client, output, 100)

    snapshot, checkpoint, lap = map(json.loads, output.getvalue().splitlines())
    assert snapshot["dynamics"]["velocity_by_rotation_transpose"] == [0, 0, 50]
    assert [wheel["ground_contact"] for wheel in snapshot["wheels"]] == [False, True, False, False]
    assert snapshot["race"]["checkpoint_data"] == {
        "passed": [True, False],
        "times": [{"time_ms": 100, "stunts_score": 0}, {"time_ms": 300, "stunts_score": 0}],
    }
    assert checkpoint == {"type": "checkpoint", "last_step_ms": 100, "current": 1, "target": 3}
    assert lap == {"type": "lap", "last_step_ms": 100, "current": 1, "target": 2}
    assert [call.args[0] for call in client.acknowledge.call_args_list] == [
        MessageType.CONNECT, MessageType.RUN_STEP,
        MessageType.CHECKPOINT_CHANGED, MessageType.LAP_CHANGED,
    ]


def test_absent_blocks_and_invalid_checkpoint_length():
    state = SimStateData()
    assert "race" not in record_telemetry.describe_state(state, 0)

    state.flags = SIM_HAS_PLAYER_INFO
    state.cp_data.cp_states_length = 100
    checkpoint = record_telemetry.describe_state(state, 0)["race"]["checkpoint_data"]
    assert checkpoint == {"error": "Invalid checkpoint state count", "state_count": 100}
