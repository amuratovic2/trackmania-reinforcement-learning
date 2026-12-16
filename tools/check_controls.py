from reward_system.config import STEP_PERIOD_MS
from trackmania_client import TrackmaniaClient, MessageType


def main():
    client = TrackmaniaClient()

    try:
        client.connect()

        client.set_step_period(STEP_PERIOD_MS)
        client.acknowledge(MessageType.CONNECT)

        start_time = None

        while True:
            message = client.read_int()

            if message == MessageType.RUN_STEP:

                race_time = client.read_int()

                if race_time < 0:
                    client.acknowledge(message)
                    continue

                if start_time is None:
                    start_time = race_time

                elapsed = race_time - start_time

                telemetry = client.get_telemetry()

                print(
                    f"Time: {elapsed / 1000:.1f}s | "
                    f"Speed: {telemetry['speed']:.2f} km/h"
                )

                if elapsed < 3000:
                    client.set_input(accelerate=True)

                elif elapsed < 5000:
                    client.set_input(
                        accelerate=True,
                        right=True
                    )

                elif elapsed < 8000:
                    client.set_input(brake=True)

                else:
                    client.set_input()
                    print("Control test completed")
                    break

                client.acknowledge(message)

            elif message in (
                MessageType.CHECKPOINT_CHANGED,
                MessageType.LAP_CHANGED
            ):
                current = client.read_int()
                target = client.read_int()

                client.acknowledge(message)

            else:
                raise RuntimeError(
                    f"Unexpected message: {message}"
                )

    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
