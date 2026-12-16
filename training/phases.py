"""Select speed-training references and decide when to lower the learning rate."""

import csv
import json
from itertools import accumulate, islice
from statistics import mean

from reward_system.virtual_pace import VirtualPace
from training.run_store import write_json

SPEED_LEARNING_RATE = 5e-5
LATE_SPEED_LEARNING_RATE = 2.5e-5
FINISH_BLOCK_ATTEMPTS = 50
SPEED_ENTRY_MIN_FINISHES = 30
PLATEAU_MIN_FINISH_RATE = 0.80
REFERENCE_FINISHES = 50
MIN_COMPLETE_REFERENCES = 10
PLATEAU_BLOCK_GENERATIONS = 50
PLATEAU_BLOCK_COUNT = 3
PLATEAU_MAX_SPREAD_MS = 50


def recent_attempts(run):
    for path in sorted((run / "generations").glob("*/pace-results.json"), reverse=True):
        data = json.loads(path.read_text())
        for attempt in reversed(data["attempts"]):
            yield attempt, path


def stable_finishes(run):
    size = FINISH_BLOCK_ATTEMPTS
    attempts = list(islice(recent_attempts(run), 2 * size))
    if len(attempts) < 2 * size:
        return False
    older = sum(attempt["race_finished"] for attempt, _ in attempts[size:])
    newer = sum(attempt["race_finished"] for attempt, _ in attempts[:size])
    return min(older, newer) >= SPEED_ENTRY_MIN_FINISHES


def recover_crossings(path, attempt, gates, ends):
    virtual = VirtualPace(gates)
    leg, respawns = 0, 0
    with path.with_name("trajectories.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["episode"] != str(attempt["episode"]):
                continue
            time_ms = int(row["race_time_ms"])
            count = int(row["respawns"])
            active_ends = [end for end in ends[:-1] if end <= time_ms]
            position = tuple(float(row[axis]) for axis in ("x", "y", "z"))
            virtual.observe(time_ms, position, leg, active_ends, respawn=count != respawns)
            leg, respawns = len(active_ends), count
    return virtual.crossings


def reference_splits(attempt, path, gates, names):
    splits = attempt["splits"]
    if [split["name"] for split in splits] != names:
        return None
    elapsed = [split["elapsed_ms"] for split in splits]
    if any(time <= 0 for time in elapsed) or sum(elapsed) != attempt["race_time_ms"]:
        return None
    real = dict(zip(names, elapsed))
    if not any(gates):
        return real, {}

    ends = list(accumulate(elapsed))
    crossings = attempt.get("virtual_crossings_ms")
    if crossings is None:
        crossings = recover_crossings(path, attempt, gates, ends)
    if len(crossings) != len(gates):
        return None

    virtual = {}
    for leg, (gate_list, times) in enumerate(zip(gates, crossings)):
        if len(times) != len(gate_list):
            return None
        if not gate_list:
            continue
        timestamps = [ends[leg - 1] if leg else 0, *times, ends[leg]]
        durations = [end - start for start, end in zip(timestamps, timestamps[1:])]
        if min(durations) <= 0:
            return None
        virtual[str(leg)] = durations
    return real, virtual


def fastest_reference(run, gates):
    finishes = islice(((a, p) for a, p in recent_attempts(run) if a["race_finished"]),
                      REFERENCE_FINISHES)
    finishes = list(finishes)
    if not finishes:
        return None
    if gates:
        names = [f"checkpoint_{i}" for i in range(1, len(gates))] + ["finish"]
    else:
        longest = max((attempt["splits"] for attempt, _ in finishes), key=len)
        names = [split["name"] for split in longest]
    if not names or names[-1] != "finish":
        return None
    complete = []
    for attempt, path in finishes:
        references = reference_splits(attempt, path, gates, names)
        if references is not None:
            complete.append((attempt, references))
    if len(complete) < MIN_COMPLETE_REFERENCES:
        return None
    return min(complete, key=lambda item: item[0]["race_time_ms"])


def finish_block(run, first, last):
    times = []
    attempts = 0
    for generation in range(first, last + 1):
        path = run / "generations" / f"{generation:06d}" / "pace-results.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        if not data.get("speed_rewards"):
            return None
        results = data["attempts"]
        attempts += len(results)
        times.extend(attempt["race_time_ms"] for attempt in results if attempt["race_finished"])
    if not times or len(times) < attempts * PLATEAU_MIN_FINISH_RATE:
        return None
    return mean(times)


def speed_has_plateaued(run, completed, speed_start):
    size = PLATEAU_BLOCK_GENERATIONS
    if speed_start is None or completed - speed_start < PLATEAU_BLOCK_COUNT * size:
        return False

    averages = []
    for offset in range(PLATEAU_BLOCK_COUNT):
        last = completed - offset * size
        average = finish_block(run, last - size + 1, last)
        if average is None:
            return False
        averages.append(average)

    return max(averages) - min(averages) < PLATEAU_MAX_SPREAD_MS


def recover_checkpoint_samples(pace, committed):
    for path in sorted(committed.glob("*/pace-results.json")):
        for attempt in json.loads(path.read_text())["attempts"]:
            elapsed_ms = 0
            for split in attempt["splits"]:
                name = split["name"]
                if not name.startswith("checkpoint_"):
                    break
                elapsed_ms += split["elapsed_ms"]
                pace.split_reward(name, elapsed_ms)


def activate_speed_rewards(rewards, run, config, generation, *, force=False):
    if not force and not stable_finishes(run):
        return False
    virtual = rewards.virtual
    gates = virtual.gates if virtual is not None else []
    selected = fastest_reference(run, gates)
    if selected is None:
        if force:
            raise ValueError("Speed rewards need ten valid finishes with all timing splits.")
        return False

    attempt, (real_refs, virtual_refs) = selected
    config["speed_references_ms"] = real_refs
    config["speed_started_after_generation"] = generation
    config["speed_reference_attempt"] = {
        key: attempt[key] for key in ("generation", "attempt", "race_time_ms")
    }
    if virtual is not None:
        config["virtual_pace"] = {"gates": gates, "references_ms": virtual_refs}
    write_json(run / "config.json", config)

    rewards.pace.speed_references = real_refs
    if virtual is not None:
        virtual.references = virtual_refs
    print(f"Switching to speed rewards after generation {generation} | "
          f"reference lap {attempt['race_time_ms'] / 1000:.3f} s.", flush=True)
    return True


def speed_learning_rate(run, config, completed, override_rate):
    rate = override_rate
    if rate is None:
        if config is not None and "fine_tuning_started_after_generation" not in config:
            speed_start = config.get("speed_started_after_generation")
            if speed_has_plateaued(run, completed, speed_start):
                config["fine_tuning_started_after_generation"] = completed
                write_json(run / "config.json", config)
                print(f"Switching to fine-tuning after generation {completed}.", flush=True)
        fine_tuning = config is not None and "fine_tuning_started_after_generation" in config
        rate = LATE_SPEED_LEARNING_RATE if fine_tuning else SPEED_LEARNING_RATE
    return rate
