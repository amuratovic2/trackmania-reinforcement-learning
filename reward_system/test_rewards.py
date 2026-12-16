import argparse
import numpy as np

from reward_system.reward_engine import RewardEngine
from reward_system.config import (
    TOTAL_PROGRESS_REWARD,
    FINISH_REWARD,
    FINISH_TIME_PENALTY_PER_SECOND,
    TIME_PENALTY_PER_SECOND
)


def check_rewards(root):
    engine = RewardEngine(root, paced_rewards=False)

    def closest_segment(value):
        return int(np.argmin(
            np.abs(engine.values - value)
        ))

    checkpoint = closest_segment(60.0)
    advanced = closest_segment(85.0)

    def step(name, time, segment=None, **kwargs):
        result = engine.step(
            race_time_ms=time,
            segment_id=segment,
            **kwargs
        )

        print(
            f"{name:24s} "
            f"reward={result['reward']:+8.2f} "
            f"progress={result['progress']:7.2f} "
            f"total={result['total_reward']:8.2f}"
        )

        return result

    step("Start", 0, engine.start_segment)

    step(
        "Checkpoint",
        15000,
        checkpoint,
        checkpoint_event={"checkpoint": 9}
    )

    step("Advance", 20000, advanced)

    step(
        "Respawn 1", 21000,
        respawn_event={"checkpoint": 9}
    )

    step("Advance again", 26000, advanced)

    step(
        "Respawn 2", 27000,
        respawn_event={"checkpoint": 9}
    )

    step("Advance again", 32000, advanced)

    result = step(
        "Finish", 40000,
        race_finished=True
    )

    expected = (
        TOTAL_PROGRESS_REWARD
        + FINISH_REWARD
        - 40 * FINISH_TIME_PENALTY_PER_SECOND
    )

    assert np.isclose(
        result["total_reward"], expected
    )

    assert result["terminated"]

    print()
    print("Expected total:", expected)
    print("Actual total:", result["total_reward"])
    print("Respawn rollback test: PASSED")

    # Forward/backward reward cancellation.
    engine.reset()

    engine.step(0, checkpoint)
    forward = engine.step(0, advanced)
    backward = engine.step(0, checkpoint)

    assert np.isclose(
        forward["reward"] + backward["reward"],
        0.0
    )

    print("Forward/backward test: PASSED")

    # Stationary time penalty.
    engine.reset()

    result = engine.step(
        10000, engine.start_segment
    )

    assert np.isclose(
        result["reward"],
        -10 * TIME_PENALTY_PER_SECOND
    )

    print("Stationary test: PASSED")

    # Unlocalized position preserves progress.
    engine.reset()
    engine.step(1000, checkpoint)

    before = engine.progress
    engine.step(2000, None)

    assert engine.progress == before

    print("Unlocalized test: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("track_directory")
    args = parser.parse_args()

    check_rewards(args.track_directory)
