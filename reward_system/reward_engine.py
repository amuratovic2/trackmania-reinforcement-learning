from pathlib import Path

import numpy as np

from reward_system.config import (
    TOTAL_PROGRESS_REWARD,
    FINISH_REWARD,
    CHECKPOINT_BONUS,
    CHECKPOINT_TIME_BONUS_PER_SECOND,
    TIME_PENALTY_PER_SECOND,
    FINISH_TIME_PENALTY_PER_SECOND,
    RESPAWN_PENALTY,
    MAX_EPISODE_SECONDS
)
from reward_system.pace import PaceRewards
from reward_system.virtual_pace import VirtualPace


class RewardEngine:

    def __init__(self, track_directory, *, paced_rewards=True, virtual_gates=()):
        path = Path(track_directory)

        with np.load(path / "reward_values.npz") as data:
            self.values = data["progress"]
            self.start_segment = int(data["start_segment"])

        self.checkpoint_reference_times_ms = []
        self.pace = PaceRewards() if paced_rewards else None
        self.virtual = VirtualPace(virtual_gates) if paced_rewards and any(virtual_gates) else None
        self.reset()

    def reset(self):
        self.progress = 0.0
        self.total_reward = 0.0
        self.previous_time = 0

        self.finished = False
        self.failed = False
        self.truncated = False

        self.checkpoint_progress = {0: 0.0}
        self.passed_checkpoints = []
        self.splits = []
        if self.virtual is not None:
            self.virtual.reset()

    def step(
        self,
        race_time_ms,
        segment_id=None,
        respawn_event=None,
        checkpoint_event=None,
        race_finished=False,
        off_track=False,
        checkpoint_times=(),
        wall_penalty=0.0,
        position=None,
    ):
        if self.finished or self.failed or self.truncated:
            raise RuntimeError("Episode already ended")

        if race_time_ms < self.previous_time:
            raise RuntimeError(
                "Race time reset without engine reset"
            )

        dt = (
            race_time_ms - self.previous_time
        ) / 1000.0

        self.previous_time = race_time_ms

        old_progress = self.progress
        finish_reward = 0.0
        checkpoint_reward = 0.0
        respawn_penalty = 0.0
        pace_reward = 0.0
        failure_reward = 0.0

        # Respawn rollback.
        if respawn_event is not None:
            checkpoint = respawn_event["checkpoint"]

            if checkpoint not in self.checkpoint_progress:
                raise RuntimeError(
                    f"Missing checkpoint state: {checkpoint}"
                )

            self.progress = self.checkpoint_progress[
                checkpoint
            ]

            respawn_penalty = -RESPAWN_PENALTY

        # Normal segment transition.
        elif segment_id is not None:
            self.progress = float(
                self.values[segment_id]
            )

        # Save progress at respawn checkpoint.
        if checkpoint_event is not None:
            checkpoint = checkpoint_event["checkpoint"]

            self.checkpoint_progress[checkpoint] = (
                self.progress
            )

        if self.virtual is not None and position is not None:
            self.virtual.observe(race_time_ms, position, len(self.passed_checkpoints),
                                 checkpoint_times or self.passed_checkpoints,
                                 respawn=respawn_event is not None)

        # Checkpoint race-order indices are distinct from respawn anchors.
        for time_ms in checkpoint_times[len(self.passed_checkpoints):]:
            previous = self.passed_checkpoints[-1] if self.passed_checkpoints else 0
            if not previous <= time_ms <= race_time_ms:
                break
            index = len(self.passed_checkpoints)
            split_time_ms = time_ms - previous
            self.passed_checkpoints.append(time_ms)
            if self.pace is not None:
                checkpoint_reward += CHECKPOINT_BONUS
                pace_reward += self.record_split(f"checkpoint_{index + 1}", split_time_ms,
                                                 index, previous)
                continue
            if index == len(self.checkpoint_reference_times_ms):
                self.checkpoint_reference_times_ms.append(split_time_ms)
            reference_ms = self.checkpoint_reference_times_ms[index]
            faster_seconds = max(0, reference_ms - split_time_ms) / 1000.0
            checkpoint_reward += CHECKPOINT_BONUS + CHECKPOINT_TIME_BONUS_PER_SECOND * faster_seconds

        if race_finished:
            self.progress = TOTAL_PROGRESS_REWARD
            finish_reward = FINISH_REWARD
            self.finished = True
        elif off_track:
            self.failed = True

        progress_reward = self.progress - old_progress

        self.truncated = not (self.finished or self.failed) and race_time_ms >= MAX_EPISODE_SECONDS * 1000
        time_reward = (
            -TIME_PENALTY_PER_SECOND * dt
        )
        if self.pace is not None:
            time_reward = 0.0
            if self.finished:
                finish_reward = self.pace.finish_bonus
                previous = self.passed_checkpoints[-1] if self.passed_checkpoints else 0
                pace_reward += self.record_split("finish", race_time_ms - previous,
                                                 len(self.passed_checkpoints), previous)
            elif self.failed or self.truncated:
                failure_reward = -25.0
            if not self.finished and self.virtual is not None:
                pace_reward += self.record_virtual_rewards(len(self.passed_checkpoints))
        elif race_finished:
            # Apply the extra time cost only once the game confirms the finish.
            time_reward -= (
                FINISH_TIME_PENALTY_PER_SECOND - TIME_PENALTY_PER_SECOND
            ) * race_time_ms / 1000.0
        elif self.failed:
            remaining_seconds = max(0.0, MAX_EPISODE_SECONDS - race_time_ms / 1000.0)
            time_reward -= TIME_PENALTY_PER_SECOND * remaining_seconds

        reward = (
            progress_reward
            + time_reward
            + respawn_penalty
            + checkpoint_reward
            + finish_reward
            + wall_penalty
            + pace_reward
            + failure_reward
        )

        self.total_reward += reward

        return {
            "reward": reward,
            "progress_reward": progress_reward,
            "time_reward": time_reward,
            "respawn_penalty": respawn_penalty,
            "finish_reward": finish_reward,
            "checkpoint_reward": checkpoint_reward,
            "wall_penalty": wall_penalty,
            "pace_reward": pace_reward,
            "failure_reward": failure_reward,
            "progress": self.progress,
            "total_reward": self.total_reward,
            "terminated": self.finished or self.failed,
            "truncated": self.truncated,
            "race_finished": self.finished,
            "end_reason": (
                "finish" if self.finished else "off_track" if self.failed
                else "time_limit" if self.truncated else None
            ),
        }

    def cumulative_reference(self, leg, name=None, crossing=None):
        refs = self.pace.speed_references
        if refs is None:
            return None
        virtual_refs = self.virtual.references if self.virtual is not None else {}
        total = 0.0
        for index in range(leg + 1):
            parts = virtual_refs.get(str(index))
            if parts is not None:
                total += sum(parts if index != leg or crossing is None else parts[:crossing + 1])
            else:
                key = name if index == leg else f"checkpoint_{index + 1}"
                if key not in refs:
                    return None
                total += refs[key]
        return total

    def record_virtual_rewards(self, leg):
        if leg >= len(self.virtual.crossings):
            return 0.0
        paid = self.virtual.paid_crossings[leg]
        total = 0.0
        for index, time_ms in enumerate(self.virtual.crossings[leg][len(paid):], start=len(paid)):
            reference_ms = self.cumulative_reference(leg, crossing=index)
            reward = None if reference_ms is None else (
                self.pace.points_per_second * (reference_ms - time_ms) / 1000.0
            )
            paid.append(reward)
            total += reward if reward is not None else 0.0
        return total

    def record_split(self, name, elapsed_ms, leg, start):
        virtual_reward = self.record_virtual_rewards(leg) if self.virtual is not None else 0.0
        reference_ms = self.cumulative_reference(leg, name=name)
        if reference_ms is None:
            measured_ms = start + elapsed_ms if self.pace.speed_references is None else elapsed_ms
            reward, reference_ms = self.pace.split_reward(name, measured_ms)
        else:
            reward = self.pace.split_rate(name) * (reference_ms - (start + elapsed_ms)) / 1000.0
        self.splits.append({
            "name": name, "elapsed_ms": elapsed_ms, "reference_ms": reference_ms, "reward": reward,
        })
        return virtual_reward + reward
