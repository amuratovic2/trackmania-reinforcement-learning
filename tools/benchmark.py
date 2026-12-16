import time

from reward_system.config import STEP_PERIOD_MS
from trackmania_client import TrackmaniaClient, MessageType


SPEEDS = [1, 2, 5, 10, 20, 50]
DURATION_MS = 10_000


def main():
    client = TrackmaniaClient()

    results = []

    test_index = 0
    phase = "reset"
    reset_confirmed = False

    start_race_time = None
    start_wall_time = None
    previous_race_time = None

    steps = 0
    max_speed = 0.0

    try:
        client.connect()

        client.set_timeout(10000)
        client.set_step_period(STEP_PERIOD_MS)
        client.acknowledge(MessageType.CONNECT)

        while test_index < len(SPEEDS):

            message = client.read_int()

            if message in (
                MessageType.CHECKPOINT_CHANGED,
                MessageType.LAP_CHANGED
            ):
                current = client.read_int()
                target = client.read_int()

                client.acknowledge(message)
                continue

            if message != MessageType.RUN_STEP:
                raise RuntimeError(f"Unexpected message: {message}")

            race_time = client.read_int()

            if phase == "reset":
                print(f"\nPreparing {SPEEDS[test_index]}x test...")

                client.set_input()
                client.set_speed(1)
                client.give_up()

                previous_race_time = race_time
                reset_confirmed = False
                phase = "waiting"

            elif phase == "waiting":

                if race_time < 0 or race_time < previous_race_time:
                    reset_confirmed = True

                previous_race_time = race_time

                if reset_confirmed and race_time >= 0:
                    print("Automatic reset successful")

                    client.set_speed(SPEEDS[test_index])

                    start_race_time = race_time
                    start_wall_time = time.perf_counter()

                    steps = 0
                    max_speed = 0.0

                    client.set_input(accelerate=True)

                    phase = "running"

            elif phase == "running":

                elapsed_ms = race_time - start_race_time

                if race_time < previous_race_time or elapsed_ms < 0:
                    raise RuntimeError("Unexpected race reset")

                previous_race_time = race_time

                telemetry = client.get_telemetry()

                steps += 1
                max_speed = max(max_speed, telemetry["speed"])

                if elapsed_ms >= DURATION_MS:

                    wall_time = time.perf_counter() - start_wall_time
                    sim_time = elapsed_ms / 1000

                    actual_speed = sim_time / wall_time
                    steps_per_second = steps / wall_time

                    results.append((
                        SPEEDS[test_index],
                        wall_time,
                        actual_speed,
                        steps_per_second,
                        max_speed
                    ))

                    print(f"Requested speed: {SPEEDS[test_index]}x")
                    print(f"Real duration:   {wall_time:.3f}s")
                    print(f"Actual speed:    {actual_speed:.2f}x")
                    print(f"Steps/second:    {steps_per_second:.2f}")
                    print(f"Max car speed:   {max_speed:.2f} km/h")

                    client.set_input()
                    client.set_speed(1)

                    test_index += 1
                    phase = "reset"

                    if test_index == len(SPEEDS):
                        break

            client.acknowledge(message)

    finally:
        client.disconnect()


    print("\n" + "=" * 76)
    print("BENCHMARK RESULTS")
    print("=" * 76)

    print(
        f"{'Target':>8}"
        f"{'Real time':>12}"
        f"{'Actual':>12}"
        f"{'Steps/s':>12}"
        f"{'Max km/h':>14}"
    )

    for target, duration, actual, sps, speed in results:
        print(
            f"{target:>7}x"
            f"{duration:>11.3f}s"
            f"{actual:>11.2f}x"
            f"{sps:>12.2f}"
            f"{speed:>14.2f}"
        )

    print("=" * 76)


if __name__ == "__main__":
    main()
