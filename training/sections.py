"""Branch training runs and capture moving starts at checkpoints."""
import json
from pathlib import Path

import numpy as np

from training.algorithms import get_algorithm
from training.phases import SPEED_LEARNING_RATE
from training.run_store import PACE_STATE, create_run, exclusive_lock, write_json


def create_section_run(root, source, section_end, *, section_start=None):
    """Branch from the latest committed full-race policy and its reward references."""
    with exclusive_lock(source / ".trainer.lock"):
        config = json.loads((source / "config.json").read_text())
        algorithm_name = config.get("algorithm", "ppo")
        algorithm = get_algorithm(algorithm_name)
        checkpoint = max(
            (p for p in (source / "generations").glob(f"*/{algorithm.CHECKPOINT_NAME}") if p.parent.name.isdecimal()),
            default=None,
        )
        if checkpoint is None:
            raise ValueError(f"No completed generation in {source}.")
        run = create_run(root, Path(config["track_dir"]), config["speed"], config["port"],
                         config["seed"], init_from=checkpoint, algorithm_name=algorithm_name)
        branch = json.loads((run / "config.json").read_text())
        branch["section_end"] = section_end
        if section_start is not None:
            branch["section_start"] = section_start
        for name in ("speed_references_ms", "virtual_pace"):
            if name in config:
                branch[name] = config[name]
        if "speed_references_ms" in branch:
            results = json.loads(checkpoint.with_name("pace-results.json").read_text())
            branch["section_learning_rate"] = (
                results.get("learning_rate", SPEED_LEARNING_RATE)
                if results.get("speed_rewards") else SPEED_LEARNING_RATE
            )
        pace_path = checkpoint.with_name(PACE_STATE)
        if pace_path.is_file():
            pace_state = json.loads(pace_path.read_text())
            write_json(run / "initial-pace-state.json", {
                name: pace_state[name] for name in ("samples", "checkpoint_samples", "refining")
                if name in pace_state
            })
        write_json(run / "config.json", branch)
        return run


def save_checkpoint_capture(directory, snapshot, observation, generation, attempt, episode, info, parts):
    state, metadata = snapshot
    metadata.update(
        generation=generation, attempt=attempt, episode=episode,
        speed_kmh=info["speed_kmh"], wall_impacts=info.get("wall_impacts", 0),
        wall_penalty=parts["wall_penalty"] if parts is not None else None,
    )
    directory.mkdir(exist_ok=True)
    path = directory / f"attempt-{attempt:02d}.npz"
    np.savez_compressed(path, state=np.frombuffer(state, dtype=np.uint8),
                        observation=observation, metadata=json.dumps(metadata))
    return f"{directory.name}/{path.name}"


def prepare_section_starts(env, run, config):
    """Collect moving starts from the frozen source policy before training updates."""
    target = config["section_start"]
    directory = run / f"cp{target}-starts"
    directory.mkdir(exist_ok=True)
    paths = sorted(directory.glob("*.npz"))
    if len(paths) >= 12:
        return paths

    source = get_algorithm(config.get("algorithm", "ppo")).load(config["init_from"])
    env.section_end = target
    env.capture_checkpoint = True
    env.rewards.pace.speed_references = config.get("speed_references_ms")
    initial_pace = run / "initial-pace-state.json"
    if initial_pace.is_file():
        env.rewards.pace.restore(json.loads(initial_pace.read_text()))
    print(f"Collecting 12 starting states at CP{target} with fixed weights.", flush=True)
    try:
        for attempt in range(1, 61):
            obs, _ = env.reset()
            while True:
                action, _ = source.predict(obs, deterministic=False)
                obs, _, terminated, truncated, info = env.step(int(action))
                if terminated or truncated:
                    break
            if "checkpoint_snapshot" in info and info["respawns"] == 0:
                capture = len(paths) + 1
                save_checkpoint_capture(directory, info["checkpoint_snapshot"], obs, 0,
                                        capture, attempt, info, None)
                paths.append(directory / f"attempt-{capture:02d}.npz")
                print(f"  Saved {capture}/12 at {info['speed_kmh']:.0f} km/h.", flush=True)
                if len(paths) == 12:
                    return paths
        raise RuntimeError(f"Only {len(paths)} starting states could be captured at CP{target}.")
    finally:
        env.section_end = None
        env.capture_checkpoint = False
