"""Decode checkpoint data from a TMInterface snapshot."""

from tminterface.structs import CheckpointData, CheckpointTime


def checkpoint_data(state):
    data = state.cp_data
    extra_bytes = len(state.data) - data.master_offset - CheckpointData.min_size
    state_count = data.cp_states_length
    if not 0 <= state_count <= extra_bytes // 4:
        return {"error": "Invalid checkpoint state count", "state_count": state_count}

    data.resize(CheckpointData.cp_states_field, state_count)
    time_count = data.cp_times_length
    if not 0 <= time_count <= (extra_bytes - state_count * 4) // CheckpointTime.min_size:
        return {"error": "Invalid checkpoint time count", "time_count": time_count}

    data.resize(CheckpointData.cp_times_field, time_count)
    times = []
    for index in range(time_count):
        entry = data.cp_times[index]
        times.append({"time_ms": entry.time, "stunts_score": entry.stunts_score})
    return {"passed": list(data.cp_states), "times": times}
