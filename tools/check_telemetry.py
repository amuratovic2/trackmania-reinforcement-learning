from trackmania_client import TrackmaniaClient


def main():
    client = TrackmaniaClient()
    try:
        client.connect()
        # Query state while the CONNECT callback is still pending.
        telemetry = client.get_telemetry()
        for name, value in telemetry.items():
            print(f"{name}: {value}")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
