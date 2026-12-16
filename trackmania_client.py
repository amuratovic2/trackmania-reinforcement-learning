import socket
import struct
import math

from enum import IntEnum
from tminterface.structs import SimStateData


class MessageType(IntEnum):
    RUN_STEP = 1
    CHECKPOINT_CHANGED = 2
    LAP_CHANGED = 3
    CONNECT = 5
    SET_SPEED = 6
    GET_STATE = 9
    SET_INPUT = 10
    GIVE_UP = 11
    SHUTDOWN = 13
    SET_TIMEOUT = 15
    SET_STEP_PERIOD = 19


class TrackmaniaClient:

    def __init__(self, host="127.0.0.1", port=8478):
        self.host = host
        self.port = port
        self.sock = None

    def connect(self):
        self.sock = socket.create_connection(
            (self.host, self.port),
            timeout=10
        )

        self.sock.setsockopt(
            socket.IPPROTO_TCP,
            socket.TCP_NODELAY,
            1
        )

        message = self.read_int()

        if message != MessageType.CONNECT:
            raise RuntimeError(f"Unexpected handshake: {message}")

        print("Connected to Trackmania")

    def receive_exact(self, size):
        data = bytearray()

        while len(data) < size:
            chunk = self.sock.recv(size - len(data))

            if not chunk:
                raise ConnectionError("Connection closed")

            data.extend(chunk)

        return bytes(data)

    def read_int(self):
        return struct.unpack(
            "<i", self.receive_exact(4)
        )[0]

    def send_int(self, value):
        self.sock.sendall(struct.pack("<i", value))

    def acknowledge(self, message):
        self.send_int(message)

    def get_state(self):
        self.send_int(MessageType.GET_STATE)

        length = self.read_int()

        if not 0 < length < 10_000_000:
            raise ValueError(f"Invalid state size: {length}")

        return SimStateData(self.receive_exact(length))

    def get_telemetry(self):
        state = self.get_state()

        position = state.position
        velocity = state.velocity

        speed = math.sqrt(
            sum(v * v for v in velocity)
        ) * 3.6

        return {
            "position": position,
            "velocity": velocity,
            "speed": speed,
            "min_respawns": int(state.player_info.min_respawns),
            "cur_checkpoint": int(state.player_info.cur_checkpoint)
        }

    def set_input(
        self,
        left=False,
        right=False,
        accelerate=False,
        brake=False
    ):
        self.sock.sendall(
            struct.pack(
                "<iBBBB",
                MessageType.SET_INPUT,
                left,
                right,
                accelerate,
                brake
            )
        )

    def set_speed(self, speed):
        self.sock.sendall(
            struct.pack(
                "<if",
                MessageType.SET_SPEED,
                speed
            )
        )

    def set_step_period(self, period):
        self.sock.sendall(
            struct.pack(
                "<ii",
                MessageType.SET_STEP_PERIOD,
                period
            )
        )

    def give_up(self):
        self.send_int(MessageType.GIVE_UP)

    def set_timeout(self, milliseconds):
        self.sock.sendall(
            struct.pack("<iI", MessageType.SET_TIMEOUT, milliseconds)
        )

    def disconnect(self):
        if self.sock:
            try:
                self.send_int(MessageType.SHUTDOWN)
            finally:
                self.sock.close()
                self.sock = None