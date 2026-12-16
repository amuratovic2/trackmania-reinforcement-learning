"""Ordered timing gates with fixed speed-training references."""
from math import hypot


GATE_HEIGHT_TOLERANCE_METRES = 50.0


def timing_gates(legs):
    gates = []
    for leg in legs:
        planes = []
        for _, (x, y, z), (dx, _, dz) in leg:
            length = hypot(dx, dz)
            planes.append((float(x), float(y), float(z), dx / length, dz / length))
        gates.append(planes)
    return gates


class VirtualPace:
    def __init__(self, gates):
        self.gates = gates
        self.references = {}
        self.reset()

    def reset(self):
        self.previous = None
        self.crossings = [[] for _ in self.gates]
        self.paid_crossings = [[] for _ in self.gates]

    def observe(self, time_ms, position, leg, checkpoint_times, *, respawn=False):
        previous = self.previous
        self.previous = (time_ms, tuple(position))
        if previous is None or respawn or time_ms <= previous[0]:
            return
        end_times = checkpoint_times
        while leg < len(self.gates):
            lower = end_times[leg - 1] if leg else 0
            upper = end_times[leg] if leg < len(end_times) else time_ms
            times = self.crossings[leg]
            lower = max(lower, times[-1]) if times else lower
            for gate in self.gates[leg][len(times):]:
                crossing = crossing_time(gate, previous, self.previous)
                if crossing is None or not lower < crossing <= upper:
                    break
                times.append(crossing)
                lower = crossing
            if leg >= len(end_times):
                break
            leg += 1



def crossing_time(gate, previous, current):
    x, y, z, dx, dz, *edges = gate
    left, right = edges or (-20, 20)
    t0, (x0, y0, z0) = previous
    t1, (x1, y1, z1) = current
    before = (x0 - x) * dx + (z0 - z) * dz
    after = (x1 - x) * dx + (z1 - z) * dz
    if not before < 0 <= after:
        return None
    fraction = -before / (after - before)
    cross_x = x0 + fraction * (x1 - x0)
    cross_z = z0 + fraction * (z1 - z0)
    cross_y = y0 + fraction * (y1 - y0)
    lateral = (cross_z - z) * dx - (cross_x - x) * dz
    if left <= lateral <= right and abs(cross_y - y) <= GATE_HEIGHT_TOLERANCE_METRES:
        return t0 + fraction * (t1 - t0)
    return None
