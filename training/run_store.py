"""Create runs and publish logs from committed generations."""
import fcntl
import json
import shutil
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import torch

from race_environment.observations import DEFAULT_OBSERVATION_OPTIONS
from training.algorithms import get_algorithm
from training.observations import policy_observation_options


ATTEMPTS_PER_GENERATION = 10
TRACE_FIELDS = (
    "generation", "episode", "training_step", "race_time_ms",
    "x", "y", "z", "progress", "respawns", "end_reason",
)
METRIC_FIELDS = (
    "generation", "episode", "training_step", "steps", "race_time_ms",
    "reward", "progress", "respawns", "race_finished", "end_reason",
)
LOGS = {"trajectories.csv": TRACE_FIELDS, "monitor.csv": METRIC_FIELDS}
CHECKPOINT_REFERENCES = "checkpoint_reference_times_ms.json"
PACE_STATE = "pace-state.json"


@contextmanager
def exclusive_lock(path):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another trainer is already using {path}.") from error
        yield


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def save_random_state(path):
    _, keys, position, has_gaussian, cached = np.random.get_state()
    np.savez(path, keys=keys, position=position, has_gaussian=has_gaussian,
             cached=cached, torch_state=torch.get_rng_state().numpy())


def restore_random_state(path):
    with np.load(path) as state:
        np.random.set_state((
            "MT19937", state["keys"], int(state["position"]),
            int(state["has_gaussian"]), float(state["cached"]),
        ))
        torch.set_rng_state(torch.from_numpy(state["torch_state"]))


def create_run(root, track_dir, speed, port, seed, *, init_from=None, algorithm_name="ppo"):
    algorithm = get_algorithm(algorithm_name)
    observation_options = DEFAULT_OBSERVATION_OPTIONS
    if init_from is not None:
        observation_options = policy_observation_options(algorithm.load(init_from))
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
    run = root / f"{track_dir.name.lower()}-{timestamp}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "generations").mkdir()
    (run / "interrupted").mkdir()
    config = {
        "track_dir": str(track_dir.resolve()), "speed": speed,
        "port": port, "seed": seed, "attempts_per_generation": ATTEMPTS_PER_GENERATION,
        "reset_when_stuck": True, "algorithm": algorithm_name,
        **observation_options,
    }
    if init_from is not None:
        config["init_from"] = str(init_from.resolve())
    write_json(run / "config.json", config)
    return run


def publish_logs(run, completed):
    """Export committed logs. The per-generation directories are authoritative."""
    state_file = run / "published.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    published = state.get("generation", 0)
    sizes = state.get("sizes", {})
    rebuild = not (
        published <= completed
        and all((run / name).exists() and (run / name).stat().st_size == sizes.get(name)
                for name in LOGS)
    )
    if not rebuild and published == completed:
        return

    for name, fields in LOGS.items():
        target = run / name
        destination = target.with_suffix(".tmp") if rebuild else target
        with destination.open("wb" if rebuild else "ab") as output:
            if rebuild:
                output.write((",".join(fields) + "\n").encode())
            for generation in range(1 if rebuild else published + 1, completed + 1):
                part = run / "generations" / f"{generation:06d}" / name
                with part.open("rb") as source:
                    source.readline()
                    shutil.copyfileobj(source, output)
        if rebuild:
            destination.replace(target)

    write_json(state_file, {
        "generation": completed,
        "sizes": {name: (run / name).stat().st_size for name in LOGS},
    })
