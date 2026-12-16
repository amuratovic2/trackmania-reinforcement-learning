"""Read vehicle and race facts shared by observation and episode processing."""


def wheel_contacts(state):
    return tuple(
        int(state.simulation_wheels[index].real_time_state.has_ground_contact)
        for index in range(4)
    )


def passed_checkpoint_count(player):
    return max(0, int(player.cur_cp_count) - int(player.race_finished))
