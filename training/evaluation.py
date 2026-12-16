"""Archive generational checkpoints and drive with a frozen PPO policy."""

from pathlib import Path
import json
import re
import shutil
from tempfile import gettempdir

from training.algorithms import get_algorithm
from training.observations import policy_observation_options
from training.run_store import exclusive_lock
from trackmania_env import TrackmaniaEnv


def save_model(run, generation, name, model_dir=Path("models")):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Use letters, numbers, hyphens or underscores for the model name.")
    config_path = run / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    algorithm = get_algorithm(config.get("algorithm", "ppo"))
    source = run / "generations" / f"{generation:06d}" / algorithm.CHECKPOINT_NAME
    with source.open("rb") as checkpoint:
        model_dir.mkdir(parents=True, exist_ok=True)
        target = model_dir / f"{name}.zip"
        with target.open("xb") as archive:
            try:
                shutil.copyfileobj(checkpoint, archive)
            except BaseException:
                target.unlink()
                raise
    return target


def drive_model(path, track_dir, *, speed, port, attempts, sample_actions=False):
    model = get_algorithm().load(path)
    env = TrackmaniaEnv(
        track_dir, speed=speed, port=port, reset_when_stuck=True,
        mask_wheel_contacts=getattr(model, "mask_wheel_contacts", False),
        **policy_observation_options(model),
    )
    if (model.observation_space != env.observation_space
            or model.action_space != env.action_space):
        raise ValueError("The PPO checkpoint has incompatible observations or actions.")
    with exclusive_lock(Path(gettempdir()) / f"trackmania-rl-port-{port}.lock"):
        try:
            for attempt in range(1, attempts + 1):
                env.allow_finish = attempt == attempts
                observation, _ = env.reset()
                while True:
                    action, _ = model.predict(observation, deterministic=not sample_actions)
                    observation, _, terminated, truncated, info = env.step(int(action))
                    if terminated or truncated:
                        break
                reason = "valid finish" if info["race_finished"] else info["end_reason"]
                print(f"Attempt {attempt}/{attempts}: {reason}, "
                      f"{info['progress']:.2f}%, {info['race_time_ms'] / 1000:.3f} s.", flush=True)
        finally:
            env.close()
