"""Run attempts and write race, reward and sensor logs."""
from math import dist

from trackmania_env import ACTIONS
from training.algorithms import get_algorithm
from training.sections import save_checkpoint_capture

REWARD_PARTS = (
    "progress_reward", "checkpoint_reward", "pace_reward", "finish_reward",
    "failure_reward", "wall_penalty", "respawn_penalty", "time_reward",
)


def format_pace_splits(rewards):
    virtual = getattr(rewards, "virtual", None)
    splits = {split["name"]: split for split in rewards.splits}
    parts = []
    number = 0
    if virtual is not None:
        for leg, gates in enumerate(virtual.gates):
            paid = virtual.paid_crossings[leg]
            for index in range(len(gates)):
                number += 1
                value = "—"
                if index < len(paid):
                    value = "timed" if paid[index] is None else f"{paid[index]:+.2f}"
                parts.append(f"V{number} {value}")
            name = "finish" if leg == len(virtual.gates) - 1 else f"checkpoint_{leg + 1}"
            split = splits.pop(name, None)
            label = "Finish" if name == "finish" else f"CP{leg + 1}"
            parts.append(f"{label} {split['reward']:+.2f}" if split else f"{label} —")
    for name, split in splits.items():
        label = "Finish" if name == "finish" else f"CP{name.removeprefix('checkpoint_')}"
        parts.append(f"{label} {split['reward']:+.2f}")
    return " | ".join(parts)


def collect_generation(env, model, generation, trace, metrics, *, attempts,
                       episode_offset, pace_results=None, observation_log=None, observation_attempts=0,
                       capture_directory=None, algorithm_name="ppo"):
    """Collect a generation of attempts, including both kinds of episode ending."""
    algorithm = get_algorithm(algorithm_name)
    batch = algorithm.GenerationBatch(env, model, attempts, bootstrap_timeouts=pace_results is None)
    stationary_attempts = 0
    for attempt in range(1, attempts + 1):
        episode = episode_offset + attempt
        obs, info = env.reset()
        start_position = tuple(info["position"])
        max_displacement = 0.0
        accelerated = False
        episode_steps = 0
        episode_reward = 0.0
        parts = dict.fromkeys(REWARD_PARTS, 0.0) if pace_results is not None else None

        def record(sample):
            trace.writerow((
                generation, episode, model.num_timesteps, sample["race_time_ms"],
                *sample["position"], sample["progress"], sample["respawns"], sample["end_reason"],
            ))

        record(info)
        done = False
        while not done:
            action_index = batch.select_action(obs)
            accelerated |= ACTIONS[action_index][2]
            decision_time = info["race_time_ms"]
            decision_position = info["position"]
            wheel_contacts = info.get("wheel_contacts", ("",) * 4)
            next_obs, reward, terminated, truncated, info = env.step(action_index)
            if observation_log is not None and attempt <= observation_attempts:
                observation_log.writerow((
                    generation, episode, attempt, decision_time, *decision_position,
                    action_index, *map(int, ACTIONS[action_index]), info["race_time_ms"],
                    reward, info["end_reason"], *obs.tolist(), *wheel_contacts,
                    *info.get("wheel_contacts", ("",) * 4),
                ))
            max_displacement = max(max_displacement, dist(start_position, info["position"]))
            done = terminated or truncated
            episode_steps += 1
            episode_reward += reward
            if parts is not None:
                for name in parts:
                    parts[name] += info[name]
            batch.observe(obs, next_obs, reward, terminated, truncated, episode_steps == 1)
            record(info)
            obs = next_obs

        metrics.writerow((
            generation, episode, model.num_timesteps, episode_steps, info["race_time_ms"],
            episode_reward, info["progress"], info["respawns"], info["race_finished"],
            info["end_reason"],
        ))
        capture_log = {}
        if capture_directory is not None and "checkpoint_snapshot" in info:
            capture_log["checkpoint_capture"] = save_checkpoint_capture(
                capture_directory, info["checkpoint_snapshot"], obs, generation, attempt, episode, info, parts,
            )
        if parts is not None:
            virtual = getattr(env.rewards, "virtual", None)
            virtual_log = {"virtual_crossings_ms": virtual.crossings} if virtual is not None else {}
            pace_results.append({
                "generation": generation, "episode": episode, "attempt": attempt,
                "race_time_ms": info["race_time_ms"], "race_finished": info["race_finished"],
                "end_reason": info["end_reason"], "total_reward": episode_reward,
                "reward_parts": parts, "splits": env.rewards.splits,
                **virtual_log, **capture_log,
            })
        reason = "valid finish" if info["race_finished"] else info["end_reason"]
        if reason == "stuck" and accelerated and max_displacement < 0.5:
            stationary_attempts += 1
        splits = format_pace_splits(env.rewards) if parts is not None else ""
        suffix = f" | Pace {splits}" if splits else ""
        end_time = info["race_time_ms"]
        if reason.startswith("CP") and reason.endswith(" reached"):
            suffix += f" | {info['speed_kmh']:.1f} km/h"
            if env.rewards.passed_checkpoints:
                end_time = env.rewards.passed_checkpoints[-1]
        print(f"  {attempt}/{attempts} {reason} | {info['progress']:.1f}% | "
              f"{end_time / 1000:.3f} s | R {episode_reward:+.2f} | "
              f"Hits {info.get('wall_impacts', 0)}{suffix}", flush=True)

    if stationary_attempts == attempts:
        raise RuntimeError(
            "The car stayed at the start in every attempt despite throttle inputs. "
            "The model update was skipped. Restart TMNF, open the track, and resume training."
        )

    return batch.finish()
