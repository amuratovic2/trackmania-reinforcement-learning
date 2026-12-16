from types import SimpleNamespace

import numpy as np

from map_processing.forward_jumps import simulate_flight


class UphillLanding:
    def raycast(self, start, end):
        # The road rises more steeply than the car's trajectory at contact.
        before = start[1] - (0.5 * start[0] - 1.5)
        after = end[1] - (0.5 * end[0] - 1.5)
        if not before > 0 >= after:
            return None
        fraction = before / (before - after)
        point = start + fraction * (end - start)
        normal = np.array([-0.5, 1.0, 0.0]) / np.sqrt(1.25)
        return SimpleNamespace(position=point, normal=normal,
                               distance=np.linalg.norm(point - start))


def test_car_can_land_on_uphill_road_while_ascending():
    flight, status = simulate_flight(UphillLanding(), np.zeros(3), np.array([40., 15., 0.]))
    assert status == "landing"
    assert flight["velocity"][1] > 0
    assert np.dot(flight["velocity"], flight["normal"]) < 0
