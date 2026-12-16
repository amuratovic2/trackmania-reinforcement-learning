import json

from training.phases import fastest_reference, speed_has_plateaued, stable_finishes


def write_generation(run, number, attempts, *, speed_rewards=True):
    directory = run / "generations" / f"{number:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "pace-results.json").write_text(json.dumps({
        "speed_rewards": speed_rewards,
        "attempts": attempts,
    }))


def finish(total, checkpoint, crossings):
    return {
        "race_finished": True,
        "race_time_ms": total,
        "splits": [
            {"name": "checkpoint_1", "elapsed_ms": checkpoint},
            {"name": "finish", "elapsed_ms": total - checkpoint},
        ],
        "virtual_crossings_ms": [crossings, []],
    }


def test_reference_uses_one_complete_race_from_latest_fifty_finishes(tmp_path):
    outside_window = finish(13_000, 6_000, [3_000])
    baseline = finish(22_000, 9_000, [4_000])
    quickest_complete = finish(20_000, 10_000, [5_000])
    incomplete = finish(18_000, 8_000, [])
    write_generation(tmp_path, 1, [outside_window] + [baseline] * 48)
    write_generation(tmp_path, 2, [quickest_complete, incomplete])

    assert fastest_reference(tmp_path, [[object()], []]) == (
        quickest_complete,
        ({"checkpoint_1": 10_000, "finish": 10_000}, {"0": [5_000, 5_000]}),
    )
    assert not stable_finishes(tmp_path)


def test_plateau_requires_three_stable_blocks_within_fifty_ms(tmp_path):
    failed = {"race_finished": False}

    def write_block(first, time):
        for generation in range(first, first + 50):
            write_generation(tmp_path, generation, [finish(time, 9_000, [])] * 8 + [failed] * 2)

    write_block(11, 21_000)
    write_block(61, 20_970)
    write_block(111, 20_940)

    assert stable_finishes(tmp_path)
    assert not speed_has_plateaued(tmp_path, 159, 10)
    # Two individually small improvements still add up to meaningful progress.
    assert not speed_has_plateaued(tmp_path, 160, 10)

    write_block(111, 21_080)
    assert not speed_has_plateaued(tmp_path, 160, 10)

    write_block(111, 20_980)
    assert speed_has_plateaued(tmp_path, 160, 10)

    write_generation(tmp_path, 160, [finish(20_980, 9_000, [])] * 7 + [failed] * 3)
    assert not speed_has_plateaued(tmp_path, 160, 10)
