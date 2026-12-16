"""Per-run references and phase for split-based training rewards."""

from statistics import median

from reward_system.config import CHECKPOINT_TIME_BONUS_PER_SECOND


class PaceRewards:
    def __init__(self):
        self.samples = {}
        self.checkpoint_samples = {}
        self.block_attempts = 0
        self.block_finishes = 0
        self.good_blocks = 0
        self.refining = False
        self.speed_references = None

    @property
    def finish_bonus(self):
        if self.speed_references is not None:
            return 25.0
        return 50.0 if self.refining else 100.0

    @property
    def points_per_second(self):
        return 10.0 if self.speed_references is not None else CHECKPOINT_TIME_BONUS_PER_SECOND

    def split_rate(self, name):
        if name == "finish":
            return 2 * self.points_per_second if self.speed_references is not None else 0.0
        return self.points_per_second

    @property
    def slow_split_floor(self):
        return -30.0 if self.speed_references is not None else -10.0

    def split_reward(self, name, elapsed_ms):
        if self.speed_references is None:
            if not name.startswith("checkpoint_"):
                return 0.0, None
            samples = self.checkpoint_samples.setdefault(name, [])
            if len(samples) < 10:
                samples.append(elapsed_ms)
                return 0.0, None
            reference_ms = min(samples)
        elif name in self.speed_references:
            reference_ms = self.speed_references[name]
        else:
            samples = self.samples.setdefault(name, [])
            if len(samples) < 10:
                samples.append(elapsed_ms)
                return 0.0, None
            reference_ms = median(samples)
        reward = self.split_rate(name) * (reference_ms - elapsed_ms) / 1000.0
        return max(self.slow_split_floor, reward), reference_ms

    def complete_generation(self, results):
        if self.speed_references is not None:
            return
        for result in results:
            self.block_attempts += 1
            self.block_finishes += int(result["race_finished"])
            if self.block_attempts == 20:
                self.good_blocks = self.good_blocks + 1 if self.block_finishes >= 16 else 0
                self.refining |= self.good_blocks >= 2
                self.block_attempts = 0
                self.block_finishes = 0

    def snapshot(self):
        return dict(vars(self))

    def restore(self, state):
        for name in vars(self):
            if name in state:
                setattr(self, name, state[name])
