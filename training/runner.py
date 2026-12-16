"""Coordinate complete training generations and commit their results."""
import csv
import json
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import gettempdir

from map_processing.virtual_checkpoints import find_virtual_checkpoints, gate_edges
from race_environment.observations import observation_options
from reward_system.virtual_pace import timing_gates
from trackmania_env import TrackmaniaEnv
from training.algorithms import get_algorithm
from training.collection import collect_generation
from training.phases import (
    LATE_SPEED_LEARNING_RATE, activate_speed_rewards, recover_checkpoint_samples,
    speed_learning_rate as resolve_speed_learning_rate,
)
from training.records import prepare_reload_map, record_finishes
from training.run_store import (
    ATTEMPTS_PER_GENERATION, CHECKPOINT_REFERENCES, LOGS, PACE_STATE,
    exclusive_lock, publish_logs, restore_random_state, save_random_state, write_json,
)
from training.sections import prepare_section_starts


def train_generations(env, run, generations, seed, *, attempts=ATTEMPTS_PER_GENERATION,
                      init_from=None, speed_references=None, auto_speed_config=None,
                      speed_learning_rate=None, observation_attempts=0,
                      log_every_generation=False, force_speed=False, capture_checkpoint=False,
                      algorithm_name="ppo"):
    algorithm = get_algorithm(algorithm_name)
    pace = getattr(env.rewards, "pace", None)
    committed = run / "generations"
    completed = max((int(path.name) for path in committed.iterdir() if path.name.isdecimal()), default=0)
    initial = run / "initial.zip"
    episode_offset = 0
    pace_state = {}
    if completed:
        latest = committed / f"{completed:06d}"
        with (latest / "monitor.csv").open(newline="") as stream:
            episode_offset = max(int(row["episode"]) for row in csv.DictReader(stream))
        model = algorithm.load(latest / algorithm.CHECKPOINT_NAME, env=env)
        restore_random_state(latest / "rng.npz")
        references = latest / CHECKPOINT_REFERENCES
        if pace is not None and (latest / PACE_STATE).exists():
            pace_state = json.loads((latest / PACE_STATE).read_text())
            pace.restore(pace_state)
        elif pace is None and references.exists():
            env.rewards.checkpoint_reference_times_ms = json.loads(references.read_text())
    elif initial.exists():
        model = algorithm.load(initial, env=env)
        restore_random_state(run / "initial-rng.npz")
    else:
        model = algorithm.initialize_model(env, seed, init_from)
        model.mask_wheel_contacts = getattr(env, "mask_wheel_contacts", False)
        model.ignore_road_hits = getattr(env, "horizontal_drivable", None) is not None
        model.revised_probes = getattr(env, "revised_probes", False)
        model.extended_road_guidance = getattr(env, "extended_road_guidance", False)
        algorithm.save(model, run / "initial.tmp.zip")
        save_random_state(run / "initial-rng.npz")
        (run / "initial.tmp.zip").replace(initial)

    if pace is not None:
        initial_pace = run / "initial-pace-state.json"
        if not completed and initial_pace.is_file():
            pace.restore(json.loads(initial_pace.read_text()))
        pace.speed_references = speed_references
        if completed and speed_references is None and "checkpoint_samples" not in pace_state:
            recover_checkpoint_samples(pace, committed)
        if auto_speed_config is not None and speed_references is None:
            activate_speed_rewards(env.rewards, run, auto_speed_config, completed, force=force_speed)
        if (completed and speed_references is not None and auto_speed_config is not None
                and speed_learning_rate is None and model.learning_rate == LATE_SPEED_LEARNING_RATE
                and "fine_tuning_started_after_generation" not in auto_speed_config):
            # Runs already using the fine-tuning rate carry it forward on resume.
            auto_speed_config["fine_tuning_started_after_generation"] = completed
            write_json(run / "config.json", auto_speed_config)
    algorithm.configure_training(model)
    publish_logs(run, completed)
    for generation in range(completed + 1, completed + generations + 1):
        if pace is not None and pace.speed_references is not None:
            rate = resolve_speed_learning_rate(run, auto_speed_config, generation - 1, speed_learning_rate)
            algorithm.apply_speed_settings(model, rate, announce=generation == completed + 1)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
        pending = run / "interrupted" / f"generation-{generation:06d}-{timestamp}"
        pending.mkdir()
        pace_results = [] if pace is not None else None
        print(f"Generation {generation}: {attempts} attempts with fixed weights.", flush=True)
        capture = observation_attempts if log_every_generation or generation == completed + 1 else 0
        observation_file = ((pending / "observations.csv").open("w", newline="", buffering=1)
                            if capture else nullcontext())
        with (
            observation_file as observations,
            (pending / "trajectories.csv").open("w", newline="", buffering=1) as trace,
            (pending / "monitor.csv").open("w", newline="", buffering=1) as metrics,
        ):
            writers = [csv.writer(stream) for stream in (trace, metrics)]
            for writer, fields in zip(writers, LOGS.values()):
                writer.writerow(fields)
            collection_options = {
                "attempts": attempts,
                "episode_offset": episode_offset,
                "algorithm_name": algorithm_name,
            }
            if capture_checkpoint:
                collection_options["capture_directory"] = pending / f"cp{env.section_end}-states"
            if observations is not None:
                writer = csv.writer(observations)
                fields = env.observation_fields()
                if len(fields) != env.observation_space.shape[0]:
                    raise ValueError("Observation column count does not match model input.")
                writer.writerow((
                    "generation", "episode", "attempt", "race_time_ms", "x", "y", "z",
                    "action", "left", "right", "gas", "brake", "next_race_time_ms",
                    "reward", "end_reason", *fields,
                    *(f"telemetry_wheel_{i}_contact" for i in range(4)),
                    *(f"next_telemetry_wheel_{i}_contact" for i in range(4)),
                ))
                collection_options.update(observation_log=writer, observation_attempts=capture)
            if pace_results is not None:
                collection_options["pace_results"] = pace_results
            batch = collect_generation(env, model, generation, *writers, **collection_options)

        algorithm.update(model, batch)
        algorithm.save(model, pending / algorithm.CHECKPOINT_NAME)
        if pace is not None:
            write_json(pending / "pace-results.json", {
                "finish_bonus": pace.finish_bonus, "attempts": pace_results,
                "speed_rewards": pace.speed_references is not None,
                "points_per_second": pace.points_per_second,
                "finish_points_per_second": pace.split_rate("finish"),
                "slow_split_floor": pace.slow_split_floor,
                **algorithm.training_settings(model),
            })
            pace.complete_generation(pace_results)
            write_json(pending / PACE_STATE, pace.snapshot())
        else:
            write_json(pending / CHECKPOINT_REFERENCES, env.rewards.checkpoint_reference_times_ms)
        save_random_state(pending / "rng.npz")
        pending.rename(committed / f"{generation:06d}")
        episode_offset += attempts
        publish_logs(run, generation)
        print(f"Generation {generation} saved. Total steps: {model.num_timesteps}.", flush=True)
        if pace is not None and auto_speed_config is not None and pace.speed_references is None:
            activate_speed_rewards(env.rewards, run, auto_speed_config, generation)


def run_training(run, generations, *, speed_rewards=False,
                 speed_learning_rate=None, observation_attempts=0, log_every_generation=False,
                 capture_checkpoint=False):
    with exclusive_lock(run / ".trainer.lock"):
        config_path = run / "config.json"
        config = json.loads(config_path.read_text())
        port = config["port"]
        with exclusive_lock(Path(gettempdir()) / f"trackmania-rl-port-{port}.lock"):
            if config.get("attempts_per_generation") != ATTEMPTS_PER_GENERATION:
                config["attempts_per_generation"] = ATTEMPTS_PER_GENERATION
                write_json(config_path, config)
            section_end = config.get("section_end")
            section_start = config.get("section_start")
            section_run = section_end is not None or section_start is not None
            if capture_checkpoint and section_end is None:
                raise ValueError("Checkpoint capture requires a section run.")
            if section_run and speed_rewards:
                raise ValueError("Section runs inherit their source reward phase.")
            speed_references = config.get("speed_references_ms")
            if speed_references is not None:
                print(f"Speed rewards: finish +25, reference times (ms) {speed_references}", flush=True)
            track_dir = Path(config["track_dir"])
            legs, _ = find_virtual_checkpoints(track_dir, by_leg=True)
            gates = timing_gates(legs)
            virtual_config = config.get("virtual_pace")
            if virtual_config is not None:
                gates = virtual_config["gates"]
            edges = gate_edges(track_dir, gates)
            gates = [[(*gate[:5], *bounds) for gate, bounds in zip(leg, leg_edges)]
                     for leg, leg_edges in zip(gates, edges)]
            env = TrackmaniaEnv(
                track_dir, speed=config["speed"], port=port,
                **observation_options(config),
                reset_when_stuck=config.get("reset_when_stuck", False),
                section_end=section_end, capture_checkpoint=capture_checkpoint,
                record_finish=record_finishes(run, track_dir) if not section_run else None,
                reload_map=prepare_reload_map(track_dir) if not section_run else None,
                virtual_gates=gates,
            )
            if speed_references is not None and virtual_config is not None:
                env.rewards.virtual.references = virtual_config["references_ms"]
                print(f"Virtual checkpoints: fixed reference times (ms) {env.rewards.virtual.references}",
                      flush=True)
            try:
                if section_start is not None:
                    env.section_starts = prepare_section_starts(env, run, config)
                train_generations(
                    env, run, generations, config["seed"],
                    init_from=config.get("init_from"),
                    speed_references=speed_references,
                    auto_speed_config=config if not section_run else None,
                    speed_learning_rate=speed_learning_rate or config.get("section_learning_rate"),
                    observation_attempts=observation_attempts,
                    log_every_generation=log_every_generation,
                    force_speed=speed_rewards, capture_checkpoint=capture_checkpoint,
                    algorithm_name=config.get("algorithm", "ppo"),
                )
            except KeyboardInterrupt:
                print("Training stopped. Partial generations are saved in interrupted/.", flush=True)
            finally:
                env.close()
