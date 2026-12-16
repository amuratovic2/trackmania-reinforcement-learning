import csv
import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from training import runner as trainer
from training.records import record_finishes, replay_best
from training.run_store import CHECKPOINT_REFERENCES, create_run
from tools.view_trajectories import load_trajectories


def test_session_record_saves_replay_without_triggering_map_finish(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    replays = tmp_path / "Library/TrackManiaMacOS/saves/tmnf/TmForever/Tracks/Replays"
    autosaves = replays / "Autosaves"
    autosaves.mkdir(parents=True)
    for uid, time in [("A01", 24900), ("another-map", 1000)]:
        header = f'<header type="replay"><challenge uid="{uid}"/><times best="{time}"/></header>'
        (autosaves / f"{uid}.Replay.gbx").write_bytes(b"GBX" + header.encode())
    track = tmp_path / "A01"
    track.mkdir()
    (track / "metadata.json").write_text(json.dumps({"map_uid": "A01"}))
    run = tmp_path / "runs" / "new-session"
    run.mkdir(parents=True)
    client = SimpleNamespace(save_replay=lambda name: (replays / name).write_bytes(b"GBX replay"))
    record = record_finishes(run, track)

    assert record(client, 40000) is False
    assert record(client, 24900) is False
    assert record(client, 24890) is True
    assert replay_best(run) == 24890


class ShortRaces(gym.Env):
    observation_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.attempts = 0
        self.interrupt = False
        self.rewards = SimpleNamespace(checkpoint_reference_times_ms=[])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.attempts += 1
        self.steps = 0
        return self.sample()

    def step(self, action):
        if self.interrupt:
            raise KeyboardInterrupt
        self.steps += 1
        obs, info = self.sample()
        done = info["end_reason"] is not None
        return obs, float(action), done and self.attempts % 2 == 0, done and self.attempts % 2 == 1, info

    def sample(self):
        done = self.steps == (self.attempts - 1) % 3 + 1
        info = {
            "position": (float(self.steps), 10, 20),
            "race_time_ms": 100 * self.steps,
            "progress": self.steps,
            "respawns": 0,
            "race_finished": done and self.attempts % 2 == 0,
            "end_reason": ("finish" if self.attempts % 2 == 0 else "time_limit") if done else None,
        }
        return np.array([self.steps / 3, 1], dtype=np.float32), info


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_generation_weights_continuation_and_interruption(tmp_path, monkeypatch):
    track_dir = Path("data/tracks/A01")
    run = create_run(tmp_path, track_dir, 20, 8478, 0)
    env = ShortRaces()
    observed_weights = []
    original_collect = trainer.collect_generation

    def check_collection(env, model, generation, trace, metrics, *, attempts, episode_offset, algorithm_name):
        first = [param.detach().clone() for param in model.policy.parameters()]
        if generation == 1:
            env.rewards.checkpoint_reference_times_ms.append(8000)
        else:
            assert env.rewards.checkpoint_reference_times_ms == [8000]
        buffer = original_collect(
            env, model, generation, trace, metrics,
            attempts=attempts, episode_offset=episode_offset, algorithm_name=algorithm_name,
        )
        assert all(torch.equal(a, b) for a, b in zip(first, model.policy.parameters()))
        assert int(buffer.episode_starts.sum()) == (5 if generation == 1 else 10)
        observed_weights.append(first)
        return buffer

    monkeypatch.setattr(trainer, "collect_generation", check_collection)
    trainer.train_generations(env, run, 1, 0, attempts=5)
    first_metrics = (run / "monitor.csv").read_bytes()
    assert len(read_csv(run / "monitor.csv")) == 5

    env.interrupt = True
    with pytest.raises(KeyboardInterrupt):
        trainer.train_generations(env, run, 1, 0)
    assert (run / "monitor.csv").read_bytes() == first_metrics
    assert len(list((run / "interrupted").glob("*/trajectories.csv"))) == 1

    # Simulate a partial aggregate write before resuming.
    with (run / "trajectories.csv").open("ab") as stream:
        stream.write(b"unfinished export")
    env.interrupt = False
    env.rewards.checkpoint_reference_times_ms = []
    trainer.train_generations(env, run, 1, 0)

    assert any(not torch.equal(a, b) for a, b in zip(*observed_weights))
    rows = read_csv(run / "monitor.csv")
    assert [int(row["generation"]) for row in rows] == [1] * 5 + [2] * 10
    assert [int(row["episode"]) for row in rows] == list(range(1, 16))
    assert (run / "monitor.csv").read_bytes().startswith(first_metrics)
    traces = read_csv(run / "trajectories.csv")
    assert len(traces) == len(rows) + sum(int(row["steps"]) for row in rows)
    assert all(row["generation"] in {"1", "2"} for row in traces)
    assert [row["training_step"] for row in traces if row["end_reason"]] == [
        row["training_step"] for row in rows
    ]
    assert len(list((run / "generations").glob("*/ppo.zip"))) == 2
    references = run / "generations" / "000002" / CHECKPOINT_REFERENCES
    assert json.loads(references.read_text()) == [8000]
    assert not (run / "checkpoint_splits.csv").exists()
    recordings = load_trajectories(run / "trajectories.csv")
    assert [recording.generation for recording in recordings] == [1] * 5 + [2] * 10
