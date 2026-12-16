"""Validate the snapshot supplied over the TMInterface connection."""

from tminterface.constants import SIM_HAS_DYNA, SIM_HAS_PLAYER_INFO, SIM_HAS_SIMULATION_WHEELS

REQUIRED_FLAGS = SIM_HAS_DYNA | SIM_HAS_PLAYER_INFO | SIM_HAS_SIMULATION_WHEELS


def validated_state(state):
    if len(state.data) < state.min_size or (state.flags & REQUIRED_FLAGS) != REQUIRED_FLAGS:
        raise RuntimeError("TMInterface did not supply a complete race snapshot.")
    return state
