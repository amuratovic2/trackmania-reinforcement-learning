from map_processing.segment_tracker import SegmentTracker
from map_processing.test_collision import check_collision
from map_processing.test_segment_tracker import load_test_points, run_tests
from reward_system.test_rewards import check_rewards


def test_collision(a01_directory):
    check_collision(a01_directory)


def test_segment_tracker(a01_directory):
    tracker = SegmentTracker(a01_directory)
    run_tests(tracker, load_test_points(a01_directory, tracker))


def test_jump_can_localize_from_side_of_launch_rim(a01_directory):
    tracker = SegmentTracker(a01_directory)
    # Positions from episode 594 before and after clearing the gap.
    tracker.reset(71)
    assert tracker.update((479.2, 88.6, 158.5)) == 65
    assert tracker.update((478.4, 89.0, 158.4)) == 63


def test_high_flight_follows_the_route_and_ignores_unrelated_segments(a01_directory):
    tracker = SegmentTracker(a01_directory)
    tracker.reset(72)
    high_landing = (479.2, 138.0, 158.5)
    assert tracker.update(high_landing) is None
    assert tracker.update(high_landing, airborne=True) == 65

    tracker.reset(72)
    x, y, z = load_test_points(a01_directory, tracker)[0]
    assert tracker.update((x, y + 45, z), airborne=True) is None
    assert tracker.current_segment == 72


def test_rewards(a01_directory):
    check_rewards(a01_directory)
