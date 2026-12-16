import socket
import struct

HOST = "127.0.0.1"
PORT = 8478


def receive_int(sock):
    data = bytearray()

    while len(data) < 4:
        chunk = sock.recv(4 - len(data))

        if not chunk:
            raise ConnectionError("Connection closed")

        data.extend(chunk)

    return struct.unpack("<i", data)[0]


with socket.create_connection((HOST, PORT), timeout=5) as sock:
    print("Connected to Trackmania!")

    message = receive_int(sock)
    print(f"Received message: {message}")

    if message == 5:
        print("TMInterface handshake successful!")

        sock.sendall(struct.pack("<i", 5))
    else:
        print("Unexpected message")

    sock.sendall(struct.pack("<i", 13))