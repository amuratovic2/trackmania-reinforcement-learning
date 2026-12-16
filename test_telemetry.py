import socket
import struct
import math

from tminterface.structs import SimStateData, CheckpointData

HOST = "127.0.0.1"
PORT = 8478


def receive_exact(sock, size):
    data = bytearray()

    while len(data) < size:
        chunk = sock.recv(size - len(data))

        if not chunk:
            raise ConnectionError("Connection closed")

        data.extend(chunk)

    return bytes(data)


def receive_int(sock):
    return struct.unpack("<i", receive_exact(sock, 4))[0]


def send_int(sock, value):
    sock.sendall(struct.pack("<i", value))


with socket.create_connection((HOST, PORT), timeout=10) as sock:

    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    print("Connected to Trackmania")

    message = receive_int(sock)

    if message != 5:
        raise RuntimeError(f"Unexpected handshake: {message}")

    print("Handshake successful")

    try:
        send_int(sock, 9)

        state_length = receive_int(sock)

        if not 0 < state_length < 10_000_000:
            raise ValueError(f"Invalid state length: {state_length}")

        raw_state = receive_exact(sock, state_length)

        print(f"Received {state_length} bytes")

        state = SimStateData(raw_state)

        state.cp_data.resize(
            CheckpointData.cp_states_field,
            state.cp_data.cp_states_length
        )

        state.cp_data.resize(
            CheckpointData.cp_times_field,
            state.cp_data.cp_times_length
        )

        position = state.position
        velocity = state.velocity
        speed = math.sqrt(sum(v * v for v in velocity)) * 3.6

        print(f"Position: {position}")
        print(f"Velocity: {velocity}")
        print(f"Speed: {speed:.2f} km/h")

    finally:
        send_int(sock, 13)