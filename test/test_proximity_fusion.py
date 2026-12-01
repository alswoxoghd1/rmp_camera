"""Delayed-frame fusion of accepted observations; no hardware or ROS graph."""
from collections import deque
import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rmp_camera.proximity_fusion import VisionHistory, VisionObservation, vision_fraction


def point(distance, source="dynamic", angle=0., y=0.):
    return VisionObservation(source, distance, angle, (distance, y, 0.))


def test_bearing_is_measured_from_sensor_forward_in_common_frame():
    pose = dict(position=np.array([2., 1., 0.]), forward=np.array([0., 1., 0.]))
    hit = SimpleNamespace(endpoint=np.array([2.3, 1.4, 0.]), distance_m=.5)
    sample = VisionObservation.from_hit("static", hit, pose)
    assert sample.bearing_deg == pytest.approx(36.869898)
    assert [vision_fraction(a, 15.) for a in (0., 15., 30., 45.)] == pytest.approx(
        [.2, 1/3, .8, 128/129])


@pytest.mark.parametrize("span, right", [
    (.5, point(.44)), (.2, point(.44, "human")), (.2, point(.44, y=.4)),
    (.2, point(.95))])
def test_does_not_interpolate_long_gaps_or_target_changes(span, right):
    history = VisionHistory(2., 100)
    history.add(1_000_000_000, point(.40))
    history.add(1_000_000_000 + int(span * 1e9), right)
    sample = history.sample(1_100_000_000, 30_000_000, 320_000_000, .10)
    assert math.isnan(sample.distance)


def test_delayed_ros_outputs_match_range_at_middle_frame_and_keep_links_independent():
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import Range
    from std_msgs.msg import Header
    from rmp_camera.proximity_voxel_distance_node import ProximityVoxelDistanceNode, stamp_ns
    from rmp_camera.proximity_time_sync_core import StampedRangeBuffer

    class Harness:
        _range_report = ProximityVoxelDistanceNode._range_report
        _publish_fusion = ProximityVoxelDistanceNode._publish_fusion
        _clear_fusion = ProximityVoxelDistanceNode._clear_fusion

    n = Harness()
    captured = [[] for _ in range(4)]
    n.__dict__.update(fusion_type=SimpleNamespace, fusion_ticks=deque(maxlen=3),
        fusion_histories=[VisionHistory(2.,100) for _ in captured],
        range_histories=[StampedRangeBuffer(2.,100) for _ in captured],
        fusion_pubs=[SimpleNamespace(publish=out.append) for out in captured],
        sensor_frames=list("LFRU"), range_topics=list("1234"), range_scale=.001,
        max_range_age_s=.5, future_stamp_tolerance_s=.05, max_cloud_range_stamp_delta_s=.03,
        fusion_max_span_s=.32, fusion_max_step_m=.10, fusion_angle_scale_deg=15.,
        fusion_proximity_half_fov_deg=50.)
    for i, distance in enumerate([.4, None, .44, .46]):
        stamp = Time(sec=100, nanosec=i*100_000_000)
        header = Header(stamp=stamp)
        tick = stamp_ns(stamp)
        for link, history in enumerate(n.range_histories):
            # Link 4 has no temporally matching range at the middle frame.
            if not (i == 1 and link == 3):
                history.add(tick, dict(message=Range(header=header, range=float(500+i*10),
                            min_range=0., max_range=1000.), received=time.monotonic()))
        n._publish_fusion(header, [(tick, point(distance, angle=a) if distance else None)
                                   for a in (0., 30., 60., 0.)])
    assert all(len(out) == 2 for out in captured)
    middle = [out[-1] for out in captured]
    assert [m.header.frame_id for m in middle] == list("LFRU")
    assert all(m.header.stamp.nanosec == 100_000_000 for m in middle)
    assert all(m.vision_method == "interpolated" for m in middle)
    assert all(m.vision_distance_m == pytest.approx(.42) for m in middle)
    assert middle[0].proximity_distance_m == pytest.approx(.510)
    assert [m.fused_distance_m for m in middle[:3]] == pytest.approx([.492, .438, .42])
    assert middle[2].status == "vision_only_outside_fov"
    assert math.isnan(middle[3].fused_distance_m)
    assert middle[3].status == "range_vision_time_mismatch"
