from trackmania_client import MessageType, TrackmaniaClient


def main():
    client = TrackmaniaClient()
    try:
        client.connect()
        client.acknowledge(MessageType.CONNECT)
        print("TMInterface handshake successful.")
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()
