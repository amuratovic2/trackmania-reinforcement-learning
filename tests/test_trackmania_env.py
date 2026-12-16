from unittest.mock import Mock, call

import gymnasium as gym
import pytest
from tminterface.structs import SimStateData

from trackmania_client import MessageType
from map_processing.collision_query import RayHit
from reward_system.pace import PaceRewards
from trackmania_env import REQUIRED_FLAGS, TrackmaniaEnv, WallImpact


def test_wall_impact_charges_once_until_contact_clears():
    impact = WallImpact()
    impact.reset()
    assert impact.update(0, 200, False, False) == 0
    assert impact.update(100, 170, True, False) == 0
    assert impact.update(200, 100, True, False) == 0
    assert impact.update(300, 110, True, False) == -10
    assert impact.update(500, 90, True, False) == pytest.approx(-0.4)
    for time in (600, 700, 800):
        assert impact.update(time, 140, False, False) == 0
    assert impact.update(900, 120, True, True) == -2
    assert impact.count == 2

    impact.reset()
    assert impact.update(0, 200, False, False) == 0
    assert impact.update(100, 200, True, False) == 0
    assert impact.update(300, 200, True, False) == 0
    assert impact.update(400, 200, True, False) == pytest.approx(-0.2)
    assert impact.count == 0


@pytest.mark.parametrize(("elapsed_ms", "reward"), [
    (19_990, 0.1), (19_950, 0.5), (19_900, 1.0),
    (20_100, -1.0), (1_000, 190.0), (24_000, -30.0),
])
def test_speed_rewards_score_fractional_seconds(elapsed_ms, reward):
    pace = PaceRewards()
    pace.speed_references = {"checkpoint_1": 20_000, "finish": 20_000}
    assert pace.split_reward("checkpoint_1", elapsed_ms) == (pytest.approx(reward), 20_000)
    assert pace.split_reward("finish", elapsed_ms) == (pytest.approx(max(-30, 2 * reward)), 20_000)


def test_paced_rewards_use_first_ten_checkpoint_times_before_speed_phase(a01_directory):
    rewards = TrackmaniaEnv(a01_directory).rewards
    for index in range(10):
        rewards.reset()
        time_ms = 12_000 + 100 * index
        checkpoint = rewards.step(time_ms, checkpoint_times=[time_ms])
        finish = rewards.step(24_000, race_finished=True)
        assert checkpoint["pace_reward"] == finish["pace_reward"] == 0

    rewards.reset()
    checkpoint = rewards.step(10_000, checkpoint_times=[10_000])
    finish = rewards.step(24_000, race_finished=True)
    assert (checkpoint["pace_reward"], finish["pace_reward"]) == (4, 0)
    assert rewards.splits[0]["reference_ms"] == 12_000
    assert [split["elapsed_ms"] for split in rewards.splits] == [10_000, 14_000]
    assert finish["time_reward"] == 0
    assert finish["finish_reward"] == 100

    block = [{"race_finished": i < 16} for i in range(20)]
    rewards.pace.complete_generation(block)
    assert rewards.pace.finish_bonus == 100
    restored = TrackmaniaEnv(a01_directory).rewards
    restored.pace.restore(rewards.pace.snapshot())
    restored.pace.complete_generation(block)
    assert restored.pace.finish_bonus == 50
    assert restored.step(4_000, race_finished=True)["pace_reward"] == 0

    for time, off_track in ((18_000, True), (120_000, False)):
        restored.reset()
        result = restored.step(time, off_track=off_track)
        assert result["reward"] == -25
        assert result["truncated"] is (not off_track)


def test_forward_surface_distinguishes_connected_ground_and_wall(a01_directory):
    env = TrackmaniaEnv(a01_directory, forward_surface=True)
    sensor = env.forward_surface
    sid = env.tracker.start_segment
    point = env.tracker.polygons[sid].representative_point()
    y = env.tracker.segments[sid]["y_min"]
    triangle = next(i for i, valid in enumerate(sensor.drivable) if valid)
    hit = RayHit((point.x, y, point.y), 8.0, triangle, 0, (0.0, 0.8, 0.6))
    assert sensor.observation(hit) == 0.0
    env.tracker.localized = True
    assert sensor.observation(hit) == 1.0
    hit.normal = (0.0, 0.0, 1.0)
    assert sensor.observation(hit) == -1.0
    assert sensor.observation(None) == 0.0


def snapshot(position, *, finished=False, checkpoint=0, respawns=0):
    state = SimStateData()
    state.flags = REQUIRED_FLAGS
    state.position = position
    state.rotation_matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    state.player_info.cur_checkpoint = checkpoint
    state.player_info.min_respawns = respawns
    state.player_info.race_finished = finished
    return state


def test_horizontal_probe_ignores_a01_ramp_without_route_localization(a01_directory):
    env = TrackmaniaEnv(a01_directory, ignore_road_hits=True)
    state = snapshot((517.25, 77.42, 160.20))
    state.rotation_matrix = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]
    env._race_time = 41_200
    origin = (517.25, 78.42, 160.20)
    ramp = env.world.raycast(origin, (452.25, 78.42, 160.20))
    assert ramp is not None and ramp.distance == pytest.approx(2.09, abs=0.05)
    assert not env.tracker.localized
    fields = env.observation_fields()
    forward = fields.index("horizontal_+0_deg")
    assert env._observation(state, 0)[forward] == 1.0

    wall_id = next(i for i in env.world.triangle_ids if not env.horizontal_drivable[i])
    wall = RayHit(origin, 8.0, wall_id, 0, (1.0, 0.0, 0.0))
    env.world.raycast = Mock(return_value=wall)
    assert env._observation(state, 0)[forward] == pytest.approx(8.0 / 65.0)


def test_finish_reset_and_time_limit(a01_directory):
    env = TrackmaniaEnv(a01_directory, paced_rewards=False)
    client = env.client = Mock()
    client.is_in_menus.return_value = False
    client.read_int.side_effect = [
        MessageType.RUN_STEP, -100,
        MessageType.RUN_STEP, 0,
        MessageType.CHECKPOINT_CHANGED, 2, 3,
        MessageType.CHECKPOINT_CHANGED, 3, 3,
        MessageType.LAP_CHANGED, 1, 2,
        MessageType.RUN_STEP, 70,
        MessageType.RUN_STEP, 0,
        MessageType.RUN_STEP, 100,
        MessageType.RUN_STEP, 120_000,
    ]
    start = (171.2, 90.21, 688)
    original_start = snapshot(start)
    finish = snapshot(start)
    finish.player_info.race_time = 70
    client.get_state.side_effect = [
        original_start, finish, snapshot(start), snapshot(start),
    ]
    with pytest.raises(gym.error.ResetNeeded):
        env.step(1)
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)
    observation, reward, terminated, truncated, info = env.step(1)
    assert env.observation_space.contains(observation)
    assert terminated and not truncated
    assert info["race_time_ms"] == 70
    assert reward == pytest.approx(199.86)
    assert client.acknowledge.call_args.args == (MessageType.CHECKPOINT_CHANGED,)
    client.prevent_finish.assert_called_once()
    with pytest.raises(gym.error.ResetNeeded):
        env.step(1)

    _, reset_info = env.reset()
    assert reset_info["race_time_ms"] == 0
    client.give_up.assert_not_called()
    client.rewind_to_state.assert_called_once_with(original_start)
    calls = client.mock_calls
    prevent = calls.index(call.prevent_finish())
    rewind = calls.index(call.rewind_to_state(original_start))
    assert calls[prevent - 1] == call.get_state()
    assert calls.index(call.acknowledge(MessageType.CHECKPOINT_CHANGED), prevent) < rewind
    _, reward, terminated, truncated, info = env.step(1)
    assert (reward, terminated, truncated, info["race_time_ms"]) == (-0.1, False, False, 100)
    assert client.mock_calls[rewind + 1:rewind + 3] == [
        call.set_input(False, False, True, False), call.acknowledge(MessageType.RUN_STEP),
    ]
    _, reward, terminated, truncated, _ = env.step(0)
    assert not terminated and truncated
    assert reward == pytest.approx(-119.9)
    env.close()
    client.disconnect.assert_called_once()


def test_record_finish_waits_for_new_countdown(a01_directory):
    recorder = Mock(return_value=True)
    reload_map = '"Challenges/TrackmaniaRL/test.Challenge.Gbx"'
    env = TrackmaniaEnv(a01_directory, record_finish=recorder, reload_map=reload_map)
    client = env.client = Mock()
    client.is_in_menus.return_value = False
    client.wait_for_callback.side_effect = [True, False, True, True]
    client.read_int.side_effect = [
        MessageType.RUN_STEP, -100, MessageType.RUN_STEP, 0,
        MessageType.CHECKPOINT_CHANGED, 1, 1,
        MessageType.RUN_STEP, 100, MessageType.RUN_STEP, -100,
        MessageType.RUN_STEP, 0,
    ]
    start = (171.2, 90.21, 688)
    first_start = snapshot(start)
    finish = snapshot(start, finished=True)
    finish.player_info.race_time = 70
    next_start = snapshot(start)
    client.get_state.side_effect = [first_start, finish, next_start]

    env.reset()
    _, _, terminated, _, result = env.step(1)
    assert terminated and result["race_finished"]
    recorder.assert_called_once_with(client, 70)
    client.prevent_finish.assert_not_called()
    calls = client.mock_calls
    reload_command = call.execute_command(f"trackmania_rl_reload {reload_map}")
    assert calls.index(call.set_speed(1.0)) < calls.index(reload_command)
    assert calls.index(reload_command) < calls.index(call.acknowledge(MessageType.CHECKPOINT_CHANGED))

    _, info = env.reset()
    assert info["race_time_ms"] == 0
    assert env._start_state is next_start
    assert client.set_speed.call_args == call(env.speed)
    client.rewind_to_state.assert_not_called()
    client.give_up.assert_not_called()
    assert client.wait_for_callback.call_count == 4


def test_respawn_rolls_back_progress(a01_directory):
    env = TrackmaniaEnv(a01_directory)
    env.tracker = env.respawns.tracker = Mock()
    env.tracker.start_segment = 8
    env.tracker.update.side_effect = [76, 18, 76]
    env.respawns.reset()
    checkpoint = snapshot((976, 24, 304), checkpoint=7)

    env._race_time = 100
    first = env._process_state(checkpoint)
    env._race_time = 200
    advanced = env._process_state(checkpoint)
    env._race_time = 300
    respawn = env._process_state(snapshot((976, 24, 304), checkpoint=7, respawns=1))
    env.tracker.reset.assert_called_once_with(76)
    assert not respawn["unknown_respawn_anchor"]
    assert respawn["progress"] == first["progress"]
    assert respawn["reward"] == pytest.approx(first["progress"] - advanced["progress"])


def test_fall_ends_episode_and_reset_restarts(a01_directory):
    env = TrackmaniaEnv(a01_directory, paced_rewards=False)
    client = env.client = Mock()
    client.is_in_menus.return_value = False
    client.read_int.side_effect = [
        MessageType.RUN_STEP, -100,
        MessageType.RUN_STEP, 0,
        MessageType.RUN_STEP, 100,
        MessageType.RUN_STEP, 100,
    ]
    start = (171.2, 90.21, 688)
    falling = snapshot((171, env.falls.floor - 1, 740))
    falling.dyna.current_state.linear_speed = [0, -30, 0]
    original_start = snapshot(start)
    client.get_state.side_effect = [original_start, falling, snapshot(start)]

    env.reset()
    _, reward, terminated, truncated, info = env.step(1)
    assert terminated and not truncated
    assert info["end_reason"] == "off_track"
    assert not info["race_finished"]
    assert reward == pytest.approx(-120)
    _, info = env.reset()
    assert info["race_time_ms"] == 0
    client.give_up.assert_not_called()
    client.rewind_to_state.assert_called_once_with(original_start)
    assert env.step(1)[4]["race_time_ms"] == 100
    env.close()


def test_off_track_landing_must_persist(a01_directory):
    env = TrackmaniaEnv(a01_directory)
    detector = env.falls
    assert not detector.update(0, (171.2, 90.21, 688), 0, True)
    far = (2000, 50, 2000)
    assert not detector.update(1_000, far, -20, False)
    assert not detector.update(2_000, far, -20, False)
    assert not detector.update(2_100, far, 0, True)
    assert not detector.update(3_000, far, 0, True)
    assert detector.update(3_100, far, 0, True)


def test_upside_down_car_resets_only_after_settling(a01_directory):
    env = TrackmaniaEnv(a01_directory)
    state = snapshot((171.2, 90.21, 688))
    state.rotation_matrix = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]

    state.dyna.current_state.linear_speed = [20, 0, 0]
    for time in (100, 1600):
        env._race_time = time
        assert env._process_state(state)["end_reason"] is None

    state.dyna.current_state.linear_speed = [0, 0, 0]
    for time in (1700, 3100):
        env._race_time = time
        assert env._process_state(state)["end_reason"] is None

    env._race_time = 3200
    result = env._process_state(state)
    assert result["end_reason"] == "overturned"
    assert result["terminated"] and not result["race_finished"]
    assert result["total_reward"] == pytest.approx(-25)


def test_grounded_exit_at_same_height(a01_directory):
    env = TrackmaniaEnv(a01_directory)
    detector = env.falls
    spawn = (171.2, 90.21, 688)
    outside = (171.2, 90.21, 760)
    assert not detector.update(0, spawn, 0, True)
    assert not detector.update(1000, outside, 0, True)
    assert not detector.update(1900, outside, 0, True)
    assert not detector.update(2000, outside, 0, False)
    assert not detector.update(4000, outside, 0, True)
    assert not detector.update(4900, spawn, 0, True)
    assert not detector.update(5000, outside, 0, True)
    assert not detector.update(5900, outside, 0, True)
    assert detector.update(6000, outside, 0, True)


def test_checkpoint_split_bonus_survives_respawn_and_excludes_finish(a01_directory):
    import struct

    env = TrackmaniaEnv(a01_directory, paced_rewards=False)
    base = snapshot((976, 24, 304), checkpoint=7)

    def update(now, times, *, finished=False, respawns=0):
        passed = [int(time >= 0) for time in times]
        pairs = [value for time in times for value in (time, 0)]
        data = struct.pack("<12i", 0, 3, *passed, 3, *pairs)
        state = SimStateData(base.data[:base.cp_data.master_offset] + data)
        state.player_info.cur_cp_count = sum(passed)
        state.player_info.race_finished = finished
        state.player_info.min_respawns = respawns
        env._race_time = now
        return env._process_state(state)

    platform = update(21_200, [21_150, -1, -1])
    assert platform["checkpoint_reward"] == 10
    assert env.rewards.checkpoint_reference_times_ms == [21_150]

    ring = update(25_400, [21_150, 25_380, -1])
    assert ring["checkpoint_reward"] == 10
    assert env.rewards.checkpoint_reference_times_ms == [21_150, 4_230]

    respawn = update(29_800, [21_150, 25_380, -1], respawns=1)
    assert respawn["checkpoint_reward"] == 0

    finish = update(48_470, [21_150, 25_380, 48_470], finished=True, respawns=1)
    assert finish["checkpoint_reward"] == 0
    assert finish["finish_reward"] == 100
    assert finish["total_reward"] == pytest.approx(123.06)


def test_first_passage_sets_reference_for_any_number_of_checkpoints(a01_directory):
    env = TrackmaniaEnv(a01_directory, paced_rewards=False)
    rewards = env.rewards
    assert rewards.step(50_000, checkpoint_times=[10_000, 20_000, 30_000, 40_000, 50_000])[
        "checkpoint_reward"
    ] == 50
    assert rewards.checkpoint_reference_times_ms == [10_000] * 5

    rewards.reset()
    # One slow split and four faster splits.
    faster = rewards.step(47_000, checkpoint_times=[12_000, 21_500, 30_000, 39_000, 47_000])
    assert faster["checkpoint_reward"] == pytest.approx(60)
    assert rewards.checkpoint_reference_times_ms == [10_000] * 5
    assert rewards.step(48_000, race_finished=True)["finish_reward"] == 100


def test_finish_block_does_not_trigger_grounded_exit(a01_directory):
    env = TrackmaniaEnv(a01_directory)
    detector = env.falls
    assert not detector.update(48_100, (170, 113.4, 300), 0, True)
    assert detector.outside_footprint_since == 48_100
    assert not detector.update(49_200, (23.22, 113.36, 166.10), 0, True)
    assert detector.outside_footprint_since is None


def test_route_preview_observation_includes_angular_velocity_and_wheels(a01_directory):
    env = TrackmaniaEnv(a01_directory, centerline_guidance=True, extended_road_guidance=True,
                        compact_observation=True, revised_probes=True, route_preview_observation=True)
    state = snapshot([0., 0., 0.])
    state.rotation_matrix = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
    state.dyna.current_state.angular_speed = [1., 2., 3.]
    for i in range(4):
        state.simulation_wheels[i].real_time_state.has_ground_contact = i % 2
    values = env._observation(state, 0)
    assert values.shape == env.observation_space.shape == (69,)
    features = dict(zip(env.observation_fields(), values, strict=True))
    assert [features[f"angular_velocity_local_{axis}"] for axis in "xyz"] == pytest.approx(
        [-0.3, 0.2, 0.1]
    )
    assert [features[f"wheel_{i}_contact"] for i in range(4)] == [0, 1, 0, 1]
    assert "remaining_time" not in features
    assert "route_jump_15m" in features


def test_section_ends_at_confirmed_checkpoint_without_finish_bonus(a01_directory):
    import struct

    env = TrackmaniaEnv(a01_directory, section_end=1)
    state = snapshot((976, 24, 304), checkpoint=7)
    env._race_time = 21_200
    assert not env._process_state(state)["terminated"]

    data = struct.pack("<12i", 0, 3, 1, 0, 0, 3, 21_150, 0, -1, 0, -1, 0)
    state = SimStateData(state.data[:state.cp_data.master_offset] + data)
    state.player_info.cur_cp_count = 1
    result = env._process_state(state)
    assert result["terminated"] and not result["truncated"]
    assert not result["race_finished"] and result["finish_reward"] == 0
    assert result["end_reason"] == "CP1 reached"
    assert result["checkpoint_reward"] == 10


@pytest.mark.parametrize("target, times", [(1, [21_150]), (2, [16_900, 21_150])])
def test_checkpoint_capture_preserves_simulation_and_progress(a01_directory, tmp_path, target, times):
    import json

    import numpy as np

    from training.sections import save_checkpoint_capture

    env = TrackmaniaEnv(a01_directory, section_end=target, capture_checkpoint=True)
    state = snapshot((976, 24, 304), checkpoint=7)
    env._race_time = 21_200
    env.rewards.passed_checkpoints = times
    env.rewards.total_reward = 79.0
    observation = env._observation(state, 1)
    name = save_checkpoint_capture(tmp_path / f"cp{target}-states", env._checkpoint_snapshot(state, 1), observation, 2, 3, 13,
                            {"speed_kmh": 410.0}, {"wall_penalty": 0.0})
    with np.load(tmp_path / name, allow_pickle=False) as capture:
        assert capture["state"].tobytes() == bytes(state.data)
        np.testing.assert_array_equal(capture["observation"], observation)
        metadata = json.loads(capture["metadata"].item())
    assert metadata["checkpoint"] == target
    assert metadata["checkpoint_time_ms"] == times[-1]
    assert metadata["race_time_ms"] == 21_200
    assert metadata["previous_controls"] == [False, False, True, False]
    assert metadata["rewards"]["total_reward"] == 79.0

    env.section_starts = [tmp_path / name]
    env.section_end = None
    env.client = Mock()
    env._pending_callback = MessageType.RUN_STEP
    restored, info = env.reset()
    np.testing.assert_array_equal(restored, observation)
    assert info["race_time_ms"] == 21_200
    assert env.rewards.passed_checkpoints == times
    assert env.rewards.total_reward == 0.0
    restored_state = env.client.rewind_to_state.call_args.args[0]
    assert bytes(restored_state.data) == bytes(state.data)
