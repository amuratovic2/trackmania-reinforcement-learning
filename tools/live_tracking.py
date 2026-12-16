import argparse
import csv
import time
from pathlib import Path
from collections import Counter

from trackmania_client import (
    TrackmaniaClient,
    MessageType
)

from map_processing.respawn_tracker import RespawnTracker
from map_processing.segment_tracker import SegmentTracker
from reward_system.config import STEP_PERIOD_MS
from reward_system.reward_engine import RewardEngine


stats = Counter()

previous_time = None
previous_localized = None
checkpoint_count = 0
run_id = 0

tracking_times = []


def process_step(race_time, writer, client, tracker, respawn_tracker, reward_engine):
    global previous_time
    global previous_localized
    global checkpoint_count
    global run_id

    # Detect a restarted race.
    if (
        previous_time is not None
        and race_time < previous_time
    ):
        tracker.reset()
        respawn_tracker.reset()
        reward_engine.reset()

        previous_localized = None
        checkpoint_count = 0
        run_id += 1

        print("\n--- Race restarted ---", flush=True)

    previous_time = race_time

    if race_time < 0:
        return

    telemetry = client.get_telemetry()

    info = (
        telemetry["min_respawns"],
        telemetry["cur_checkpoint"],
        telemetry["race_finished"]
    )

    if info != getattr(process_step, "last_info", None):
        print(
            f"[{race_time / 1000:.2f}s] "
            f"Respawns={info[0]} | "
            f"Checkpoint={info[1]} | "
            f"Finished={info[2]}",
            flush=True
        )

        process_step.last_info = info

    position = tuple(
        float(v) for v in telemetry["position"]
    )

    speed = telemetry["speed"]

    respawn_event = respawn_tracker.before_update(
        telemetry
    )

    if respawn_event is not None:
        source = respawn_event["old_segment"]
        target = respawn_event["target_segment"]
        checkpoint = respawn_event["checkpoint"]

        stats["respawns"] += 1

        print(
            f"[{race_time / 1000:.2f}s] "
            f"RESPAWN: {source} -> {target} | "
            f"Checkpoint {checkpoint}",
            flush=True
        )

        if target is None:
            stats["unmapped_respawns"] += 1

    old_segment = tracker.current_segment

    start = time.perf_counter_ns()

    segment = tracker.update(position)

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1000

    checkpoint_event = respawn_tracker.after_update(
        telemetry, segment
    )

    if checkpoint_event is not None:
        checkpoint = checkpoint_event["checkpoint"]
        saved_segment = checkpoint_event["segment"]

        print(
            f"[{race_time / 1000:.2f}s] "
            f"RESPAWN POINT SAVED: "
            f"Checkpoint {checkpoint} -> "
            f"Segment {saved_segment}",
            flush=True
        )

    if not reward_engine.finished and not reward_engine.truncated:
        result = reward_engine.step(
            race_time_ms=race_time,
            segment_id=segment,
            respawn_event=respawn_event,
            checkpoint_event=checkpoint_event,
            race_finished=telemetry["race_finished"]
        )

        stats["reward_steps"] += 1

        if (
            abs(result["progress_reward"]) > 0.000001
            or respawn_event is not None
            or result["terminated"]
            or result["truncated"]
        ):
            print(
                f"[{race_time / 1000:.2f}s] "
                f"REWARD={result['reward']:+.3f} | "
                f"Progress={result['progress']:.2f}% | "
                f"Total={result['total_reward']:.3f}",
                flush=True
            )

        if result["terminated"] or result["truncated"]:
            print(
                "\n--- EPISODE RESULT ---\n"
                f"Finished: {result['terminated']}\n"
                f"Truncated: {result['truncated']}\n"
                f"Race time: {race_time / 1000:.3f}s\n"
                f"Progress: {result['progress']:.2f}\n"
                f"Total reward: {result['total_reward']:.3f}\n",
                flush=True
            )

    tracking_times.append(elapsed)

    stats["snapshots"] += 1
    stats["checks"] += tracker.last_checks

    prefix = f"[{race_time / 1000:7.2f}s]"

    if segment is None:
        stats["unlocalized"] += 1

        if previous_localized is not False:
            print(
                f"{prefix} UNLOCALIZED | "
                f"Last segment: {old_segment} | "
                f"{speed:.0f} km/h",
                flush=True
            )

    else:
        stats["localized"] += 1

        if previous_localized is not True:
            print(
                f"{prefix} LOCALIZED: {segment} | "
                f"{speed:.0f} km/h",
                flush=True
            )

        if segment != old_segment and respawn_event is None:
            stats["transitions"] += 1

            if segment in tracker.forward[old_segment]:
                direction = "FORWARD"

            elif segment in tracker.backward[old_segment]:
                direction = "BACKWARD"

            else:
                direction = "MULTI-SEGMENT"

            print(
                f"{prefix} "
                f"{old_segment} -> {segment} | "
                f"{direction} | "
                f"{speed:.0f} km/h",
                flush=True
            )

    previous_localized = tracker.localized

    writer.writerow([
        run_id,
        race_time,
        *position,
        speed,
        -1 if segment is None else segment,
        tracker.current_segment,
        int(tracker.localized),
        checkpoint_count,
        tracker.last_checks,
        round(elapsed, 3)
    ])


def main():
    global checkpoint_count

    parser = argparse.ArgumentParser()
    parser.add_argument("--track-dir", type=Path, default=Path("data/tracks/A01"))
    parser.add_argument("--output", type=Path, default=Path("runs/live_tracking.csv"))
    args = parser.parse_args()

    tracker = SegmentTracker(args.track_dir)
    respawn_tracker = RespawnTracker(tracker)
    reward_engine = RewardEngine(args.track_dir)
    client = TrackmaniaClient()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "run_id",
            "race_time_ms",
            "x",
            "y",
            "z",
            "speed_kmh",
            "segment_id",
            "last_known_segment",
            "localized",
            "checkpoint_count",
            "checks",
            "tracker_us"
        ])

        try:
            client.connect()
            client.set_speed(1.0)
            client.set_step_period(STEP_PERIOD_MS)
            client.acknowledge(MessageType.CONNECT)

            print(f"Drive {args.track_dir.name} manually.")
            print("Press Ctrl+C to stop.\n")

            while True:
                message = client.read_int()

                if message == MessageType.RUN_STEP:
                    race_time = client.read_int()

                    process_step(
                        race_time, writer, client, tracker,
                        respawn_tracker, reward_engine
                    )

                    client.acknowledge(message)

                elif message == MessageType.CHECKPOINT_CHANGED:
                    current = client.read_int()
                    target = client.read_int()

                    checkpoint_count = current

                    print(
                        f"CHECKPOINT: {current}/{target}",
                        flush=True
                    )

                    client.acknowledge(message)

                    file.flush()

                elif message == MessageType.LAP_CHANGED:
                    current = client.read_int()
                    target = client.read_int()

                    print(
                        f"LAP: {current}/{target}",
                        flush=True
                    )

                    client.acknowledge(message)

                else:
                    raise RuntimeError(
                        f"Unexpected message: {message}"
                    )

        except KeyboardInterrupt:
            print("\nStopping live tracking.")

        finally:
            file.flush()

            if client.sock:
                try:
                    client.disconnect()
                except OSError:
                    pass

    print("\n--- Tracking report ---")

    for name, value in stats.items():
        print(f"{name}: {value}")

    if stats["snapshots"]:
        accuracy = (
            stats["localized"]
            / stats["snapshots"]
            * 100
        )

        print(f"Localization coverage: {accuracy:.2f}%")

        print(
            f"Average checks: "
            f"{stats['checks'] / stats['snapshots']:.2f}"
        )

    if tracking_times:
        import numpy as np

        print(
            f"Mean tracker time: "
            f"{np.mean(tracking_times):.2f} us"
        )

        print(
            f"P99 tracker time: "
            f"{np.percentile(tracking_times, 99):.2f} us"
        )

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
