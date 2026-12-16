import numpy as np

from map_processing import road_guidance


def test_extended_guidance_marks_jump_and_tracks_car_over_landing(monkeypatch):
    points = np.array([
        [0., 25., 0.], [0., 25., 20.], [0., 9., 36.],
        [0., 9., 56.], [0., 9., 90.], [0., 9., 150.],
    ])
    links = [(i, i + 1) for i in range(len(points) - 1)]
    monkeypatch.setattr(road_guidance, "road_sections",
                        lambda *args, **kwargs: [(points, links, [(1, 2)])])
    class WideRoad:
        def __init__(self, root):
            pass

        def measure(self, point, angle):
            return 53.0, 40.0

    monkeypatch.setattr(road_guidance, "RoadWidth", WideRoad)
    guidance = road_guidance.RoadGuidance(None, extended=True)
    forward = np.array([0., 0., 1.])
    velocity = 80 * forward

    def observe(y, z, *, airborne=False):
        values = guidance.observation(np.array([0., y, z]), forward, velocity, airborne=airborne)
        return dict(zip(guidance.observation_fields(), values, strict=True))

    approach = observe(25, 10)
    assert approach["route_jump_15m"] == 1
    assert approach["route_jump_40m"] == 1
    assert approach["route_height_40m"] == -0.4
    assert approach["road_turn_100m"] == 0
    for x, expected in [(-50, -50 / 53), (-16, -16 / 53), (30, 30 / 40)]:
        values = guidance.observation(np.array([x, 25, 10]), forward, velocity)
        features = dict(zip(guidance.observation_fields(), values, strict=True))
        assert features["road_valid"] == 1
        assert features["road_lateral_offset"] == expected
    assert observe(24, 38)["road_valid"] == 1
    landing = observe(9, 60)
    assert landing["road_valid"] == 1
    assert landing["route_jump_15m"] == 0

    guidance.reset()
    assert observe(24, 56)["road_valid"] == 0
    assert observe(59, 56, airborne=True)["road_valid"] == 0
    assert observe(9, 56)["road_valid"] == 1
    assert observe(59, 75)["road_valid"] == 0
    assert observe(59, 75, airborne=True)["road_valid"] == 1
    assert observe(60, 90, airborne=True)["road_valid"] == 0
    assert observe(9, 90)["road_valid"] == 1


def test_route_preview_uses_local_coordinates_and_masks_points_past_end():
    s = np.array([0., 170.])
    road = np.array([[0., 0., 0.], [0., 0., 170.]])
    position = np.array([3., 2., 20.])
    rotation = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    preview = road_guidance.route_preview(s, road, 20., position, rotation, 100.)
    preview = preview.reshape(8, 4)
    np.testing.assert_allclose(preview[:7, :3] * road_guidance.ROUTE_PREVIEW_SCALE_METRES,
                               [[-distance, -2., -3.] for distance in (5, 10, 20, 40, 60, 90, 120)])
    np.testing.assert_array_equal(preview[:, 3], [1, 1, 1, 1, 1, 1, 1, 0])
    np.testing.assert_array_equal(preview[-1], [0, 0, 0, 0])


def test_geometry_masks_jump_and_route_join_but_keeps_preview_position():
    from map_processing.preview_geometry import PreviewGeometry

    class KnownWidth:
        def connected_widths(self, point, angle):
            return 8.0, 12.0

    s = np.arange(0., 102., 2.)
    road = np.column_stack((np.zeros_like(s), np.zeros_like(s), s))
    jumps = s[:-1] == 20.
    geometry = PreviewGeometry(s, road, jumps, KnownWidth(), joins=(30,))
    values, valid = geometry.sample(np.array([5., 19., 21., 30., 58., 70.]))
    np.testing.assert_array_equal(valid, [True, False, False, True, False, True])
    np.testing.assert_allclose(values[valid], [[0., 8., 12.]] * 3)
    preview = road_guidance.route_preview(s, road, 16., road[8], np.eye(3), 0., geometry)
    assert preview.reshape(8, 8)[0, 3] == 1
    assert preview.reshape(8, 8)[0, 7] == 0


def test_current_edges_are_signed_and_masked_on_jump():
    from types import SimpleNamespace

    guidance = SimpleNamespace(
        flight_segments=[False, True],
        current_road_edges=SimpleNamespace(connected_widths=lambda center, angle: (5., 5.)),
    )
    position = np.array([6., 3., 0.])
    right = np.array([1., 0.])
    s = np.array([0., 10.])
    heights = np.zeros(2)
    measure = road_guidance.RoadGuidance.edge_observation
    assert measure(guidance, position, right, 0., 6., 0, 0., s, heights) == (
        11. / road_guidance.WIDTH_SCALE_METRES, -1. / road_guidance.WIDTH_SCALE_METRES, 1.,
    )
    assert measure(guidance, position, right, 0., 6., 1, 0., s, heights) == (0., 0., 0.)
