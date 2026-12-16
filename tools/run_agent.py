"""Train, save or drive a generational PPO model in TMNF."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

from trackmania_env import TrackmaniaEnv


def smoke(env, steps, seed):
    env.action_space.seed(seed)
    for mode in ("scripted", "random"):
        observation, info = env.reset(seed=seed)
        assert env.observation_space.contains(observation)
        assert info["race_time_ms"] == 0
        started = perf_counter()
        peak_speed = 0.0
        peak_progress = 0.0
        for index in range(steps):
            if mode == "scripted":
                action = 1 if index < 40 else (1, 2, 3, 4)[(index - 40) // 10 % 4]
            else:
                action = env.action_space.sample()
            observation, _, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(observation)
            peak_speed = max(peak_speed, info["speed_kmh"])
            peak_progress = max(peak_progress, info["progress"])
            if terminated or truncated:
                break
        print(
            f"{mode}: {index + 1} steps, race={info['race_time_ms']} ms, "
            f"progress={info['progress']:.2f}, reward={info['total_reward']:.2f}, "
            f"peak_progress={peak_progress:.2f}, peak_speed={peak_speed:.1f} km/h, "
            f"terminated={terminated}, truncated={truncated}, "
            f"end={info['end_reason']}, "
            f"{(index + 1) / (perf_counter() - started):.0f} steps/s",
            flush=True,
        )
        if mode == "scripted" and steps >= 40 and peak_speed < 5:
            raise RuntimeError("The scripted acceleration did not move the car.")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


TRACKS = Path("data/tracks")
RUNS = Path("runs")


def prepared_track(parser, name, directory, *, default=None):
    if name is not None and directory is not None:
        parser.error("Specify either a track name or --track-dir.")
    if name is not None:
        directory = next(
            (path for path in sorted(TRACKS.glob("*"))
             if path.name.casefold() == name.casefold()),
            None,
        )
        if directory is None:
            parser.error(f"Unknown track: {name}.")
    directory = directory or default
    if directory is None:
        parser.error("Specify a track, for example A01.")
    if not (directory / "geometry_enriched.npz").is_file():
        parser.error(f"Missing prepared track geometry in {directory}.")
    return directory


def latest_run(track_dir, runs_dir, *, section_end=None, section_start=None):
    candidates = []
    for config in runs_dir.glob("*/config.json"):
        run = config.parent
        if not (run / "generations").is_dir():
            continue
        try:
            settings = json.loads(config.read_text())
            if (settings.get("section_end") != section_end
                    or settings.get("section_start") != section_start):
                continue
            saved_track = Path(settings["track_dir"])
            if saved_track.resolve() != track_dir.resolve():
                continue
            latest = max(
                (path for path in (run / "generations").glob("*/ppo.zip")
                 if path.parent.name.isdecimal()),
                default=config,
            )
            candidates.append((latest.stat().st_mtime_ns, run))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return max(candidates)[1] if candidates else None


def add_game_arguments(parser, *, default_track=TRACKS / "A01"):
    parser.add_argument("--track-dir", type=Path, default=default_track)
    parser.add_argument("--speed", type=float, default=20.0)
    parser.add_argument("--port", type=int, default=8478)
    parser.add_argument("--seed", type=int, default=0)


def add_observation_logging(parser):
    parser.add_argument("--log-observations", type=positive_int, choices=range(1, 11),
                        metavar="ATTEMPTS", help="Record model inputs for the first 1–10 attempts")
    parser.add_argument("--log-every-generation", action="store_true",
                        help="Apply --log-observations to every generation in this invocation")


def add_resume_arguments(parser):
    parser.add_argument("--speed-rewards", action="store_true",
                        help="Switch this run to speed-focused rewards using recent finish splits")
    parser.add_argument("--speed-learning-rate", type=float,
                        help="Override the PPO learning rate in speed rewards mode")
    add_observation_logging(parser)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)

    new = commands.add_parser("new", help="Create a new training run")
    new.add_argument("generations", type=positive_int)
    new.add_argument("track", nargs="?", metavar="TRACK")
    new.add_argument("--runs-dir", type=Path, default=RUNS)
    new.add_argument("--init-from", type=Path, help="Copy policy weights from an SB3 PPO checkpoint")
    add_game_arguments(new, default_track=None)
    add_observation_logging(new)

    resume = commands.add_parser("resume", help="Append generations to an existing run")
    resume.add_argument("run", type=Path)
    resume.add_argument("generations", type=positive_int)
    add_resume_arguments(resume)

    continuation = commands.add_parser("continue", help="Continue the most recently saved training run for a track")
    continuation.add_argument("generations", type=positive_int)
    continuation.add_argument("track", metavar="TRACK")
    continuation.add_argument("--runs-dir", type=Path, default=RUNS)
    add_resume_arguments(continuation)

    section = commands.add_parser("section", help="Train from the start to a mandatory checkpoint")
    section.add_argument("generations", type=positive_int)
    section.add_argument("track", metavar="TRACK")
    section.add_argument("--start", type=str.upper, metavar="CP")
    section.add_argument("--end", required=True, type=str.upper, metavar="CP|FINISH")
    section.add_argument("--runs-dir", type=Path, default=RUNS)
    section.add_argument("--resume", action="store_true")
    section.add_argument("--capture", action="store_true",
                         help="Save restorable simulation snapshots at the --end checkpoint")
    section.add_argument("--capture-cp1", action="store_true",
                         help="Save restorable simulation snapshots when --end is CP1")
    section.add_argument("--speed-learning-rate", type=float,
                         help="Override the PPO learning rate in speed rewards mode")
    add_observation_logging(section)

    save = commands.add_parser("save-model", help="Archive a completed generation under a model name")
    save.add_argument("run", type=Path)
    save.add_argument("generation", type=positive_int)
    save.add_argument("name")

    drive = commands.add_parser("drive", help="Drive a prepared map with a frozen model")
    drive.add_argument("model", type=Path)
    drive.add_argument("track", nargs="?", metavar="TRACK")
    drive.add_argument("--track-dir", type=Path)
    drive.add_argument("--speed", type=float, default=1.0)
    drive.add_argument("--port", type=int, default=8478)
    drive.add_argument("--attempts", type=positive_int, default=1)
    drive.add_argument("--sample-actions", action="store_true",
                       help="Sample actions from the policy instead of choosing its most likely action")

    test = commands.add_parser("smoke", help="Verify game communication")
    test.add_argument("--steps", type=positive_int, default=120)
    add_game_arguments(test)
    args = parser.parse_args()

    if args.mode in ("save-model", "drive"):
        from training.evaluation import drive_model, save_model

        if args.mode == "save-model":
            try:
                print(f"Model saved: {save_model(args.run, args.generation, args.name)}")
            except (OSError, ValueError) as error:
                parser.error(str(error))
        else:
            track_dir = prepared_track(parser, args.track, args.track_dir)
            model = args.model
            if model == Path(model.name):
                archive = Path("models") / (model.name if model.suffix else f"{model.name}.zip")
                if archive.is_file() and not (model.is_file() or Path(f"{model}.zip").is_file()):
                    model = archive
            try:
                drive_model(model, track_dir, speed=args.speed,
                            port=args.port, attempts=args.attempts,
                            sample_actions=args.sample_actions)
            except (OSError, ValueError) as error:
                parser.error(str(error))
        return

    if args.mode == "smoke":
        env = TrackmaniaEnv(
            args.track_dir, speed=args.speed, port=args.port,
            centerline_guidance=True, reset_when_stuck=True, compact_observation=True,
            ignore_road_hits=True, revised_probes=True,
        )
        try:
            smoke(env, args.steps, args.seed)
        finally:
            env.close()
        return

    rate = getattr(args, "speed_learning_rate", None)
    if rate is not None and (not math.isfinite(rate) or rate <= 0):
        parser.error("--speed-learning-rate must be finite and positive")
    if args.mode == "new":
        track_dir = prepared_track(parser, args.track, args.track_dir, default=TRACKS / "A01")
        if args.init_from is not None and not args.init_from.is_file():
            parser.error(f"Missing PPO checkpoint: {args.init_from}")
        from training.run_store import create_run

        run = create_run(
            args.runs_dir, track_dir, args.speed, args.port, args.seed,
            init_from=args.init_from,
        )
    elif args.mode == "section":
        from training.sections import create_section_run

        track_dir = prepared_track(parser, args.track, None)
        waypoints = json.loads((track_dir / "waypoints.json").read_text())
        count = sum(w["type"] == "Checkpoint" for w in waypoints)
        targets = {f"CP{i}": i for i in range(1, count + 1)}
        start = targets.get(args.start)
        if args.start is not None and start is None:
            parser.error(f"Unknown starting checkpoint {args.start} on {track_dir.name}.")
        if start is not None and args.end != "FINISH":
            parser.error("--start currently requires --end finish.")
        if args.end not in targets and not (start is not None and args.end == "FINISH"):
            parser.error(f"Unknown mandatory checkpoint {args.end} on {track_dir.name}.")
        target = targets.get(args.end)
        if (args.capture or args.capture_cp1) and target is None:
            parser.error("--capture requires a checkpoint as --end.")
        if args.capture_cp1 and target != 1:
            parser.error("--capture-cp1 requires --end CP1.")
        run = latest_run(track_dir, args.runs_dir, section_end=target, section_start=start) if args.resume else None
        if run is None:
            if args.resume:
                parser.error(f"No section run for {track_dir.name} ending at {args.end}.")
            source = latest_run(track_dir, args.runs_dir, section_end=start)
            if source is None:
                parser.error(f"No source training run for {track_dir.name} ({args.start or 'full race'}).")
            try:
                run = create_section_run(args.runs_dir, source, target, section_start=start)
            except (OSError, ValueError, RuntimeError) as error:
                parser.error(str(error))
    elif args.mode == "continue":
        track_dir = prepared_track(parser, args.track, None)
        run = latest_run(track_dir, args.runs_dir)
        if run is None:
            parser.error(f"No training run for {track_dir.name} in {args.runs_dir}.")
    else:
        run = args.run
        if not (run / "config.json").is_file():
            parser.error(f"Not a generational training directory: {run}")
    from training.runner import run_training

    print(f"Run: {run}", flush=True)
    run_training(run, args.generations, speed_rewards=getattr(args, "speed_rewards", False),
                 speed_learning_rate=rate,
                 observation_attempts=getattr(args, "log_observations", None) or 0,
                 log_every_generation=getattr(args, "log_every_generation", False),
                 capture_checkpoint=getattr(args, "capture", False) or getattr(args, "capture_cp1", False))


if __name__ == "__main__":
    main()
