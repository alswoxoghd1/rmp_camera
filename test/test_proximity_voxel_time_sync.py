"""Offline ROS-message tests. No ROS node, sockets or hardware are created."""

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("rclpy")
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import Range
from std_msgs.msg import Header, MultiArrayLayout
from visualization_msgs.msg import MarkerArray

from rmp_camera.proximity_time_sync_core import CloudComparisonGate, StampedRangeBuffer
from rmp_camera.proximity_voxel_distance_core import observation_rows, voxel_observations
from rmp_camera.proximity_voxel_distance_node import ProximityVoxelDistanceNode as Node


def stamped(ns):
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def range_entry(ns, value):
    return {"message": Range(header=Header(stamp=stamped(ns), frame_id="range_frame"),
                             range=float(value), min_range=0., max_range=8000.),
            "received": time.monotonic() - .1}


class Capture:
    def __init__(self): self.messages = []
    def publish(self, value): self.messages.append(value)


class Offline(SimpleNamespace):
    _cloud_age_limit = Node._cloud_age_limit
    _cloud = Node._cloud
    _cloud_sensor_poses = Node._cloud_sensor_poses
    _source = Node._source
    _fresh = Node._fresh
    _sensors = Node._sensors
    _range_report = Node._range_report
    _compare_range = Node._compare_range
    _compare_cloud_range = Node._compare_cloud_range
    _publish = Node._publish
    _sensor_markers = Node._sensor_markers
    def _workspace_marker(self, *args): pass
    def _sensor_tf_markers(self, *args): return MarkerArray()
    def _layout(self): return MultiArrayLayout()


def harness():
    latest = range_entry(100_180_000_000, 900)
    histories = [StampedRangeBuffer(2, 2000) for _ in range(4)]
    for history in histories:
        history.add(99_980_000_000, range_entry(99_980_000_000, 510))
        history.add(100_002_000_000, range_entry(100_002_000_000, 520))
        history.add(100_180_000_000, latest)
    n = Offline(range_histories=histories, latest_ranges=[latest] * 4,
        cloud_comparison_gate=CloudComparisonGate(), range_topics=["/range"] * 4,
        range_scale=.001, max_range_age_s=.5, future_stamp_tolerance_s=.05,
        max_cloud_age_s=.5, max_dynamic_cloud_age_s=.8,
        max_comparison_stamp_delta_s=.2, max_cloud_range_stamp_delta_s=.03,
        clouds={"dynamic": {"message": SimpleNamespace(header=Header(stamp=stamped(100_000_000_000)))}})
    return n


def test_nearest_cloud_range_is_historical_not_latest_and_reuse_is_suppressed():
    n = harness()
    now = time.monotonic()
    matched = n._compare_cloud_range(0, .5, 100.2, now, "dynamic")
    assert matched["comparison_status"] == "valid"
    assert matched["sensor_distance_m"] == pytest.approx(.52)
    assert matched["distance_error_m"] == pytest.approx(-.02)
    assert matched["range_vision_stamp_delta_s"] == pytest.approx(.002)
    static = n._compare_range(0, .5, 100.2, now)
    assert static["sensor_distance_m"] == pytest.approx(.9)
    assert static["distance_error_m"] == pytest.approx(-.4)
    repeated = n._compare_cloud_range(0, .5, 100.2, now, "dynamic")
    assert repeated["comparison_status"] == "reused_vision_frame"
    assert not repeated["comparison_sample_is_new"]
    assert math.isnan(repeated["distance_error_m"])


def test_missing_input_can_retry_and_time_mismatch_does_not_become_valid():
    n = harness()
    n.range_histories[0] = StampedRangeBuffer(2, 2000)
    assert n._compare_cloud_range(0, .5, 100.2, time.monotonic(), "dynamic")["comparison_status"] == "no_range"
    n.range_histories[0].add(100_050_000_000, range_entry(100_050_000_000, 500))
    assert n._compare_cloud_range(0, .5, 100.2, time.monotonic(), "dynamic")["comparison_status"] == "range_vision_time_mismatch"
    n.range_histories[0].add(100_001_000_000, range_entry(100_001_000_000, 550))
    assert n._compare_cloud_range(0, .5, 100.2, time.monotonic(), "dynamic")["comparison_status"] == "valid"


def test_historical_tf_uses_exact_nanoseconds_and_cloud_age_limit():
    n = harness()
    target = stamped(1_791_273_423_490_610_123)
    requested = []
    class Buffer:
        def lookup_transform(self, target_frame, frame, at_time, **kwargs):
            requested.append(at_time.nanoseconds)
            t = TransformStamped(header=Header(stamp=target))
            t.transform.translation.x = .3
            t.transform.rotation.w = 1.
            return t
    n.tf_buffer = Buffer()
    n.target_frame = "base_link"
    n.sensor_frames = ["L", "F", "R", "U"]
    n.offsets = np.zeros((4, 3))
    n.forward_local = np.array([1., 0., 0.])
    n.max_cloud_age_s = .5
    n.max_sensor_tf_age_s = .15
    poses = n._sensors(target.sec + target.nanosec * 1e-9 + .3, target)
    assert requested == [1_791_273_423_490_610_123] * 4
    assert all(p["status"] == "ready" for p in poses)
    np.testing.assert_allclose(poses[0]["position"], [.3, 0, 0])
    # A fresh-enough dynamic cloud must not be rejected by the historical TF's
    # former shared 0.5s limit; human keeps that limit.
    ros_now = target.sec + target.nanosec * 1e-9 + .6
    dynamic = n._sensors(ros_now, target, max_age_s=n._cloud_age_limit("dynamic"))
    human = n._sensors(ros_now, target, max_age_s=n._cloud_age_limit("human"))
    assert all(p["status"] == "ready" for p in dynamic)
    assert all(p["position"] is None for p in human)


@pytest.mark.parametrize("source,header_age,receive_age,usable", [
    ("dynamic", .6, .6, True),
    ("dynamic", .79, .79, True),
    ("dynamic", .81, .3, False),
    ("dynamic", .3, .81, False),
    ("human", .6, .6, False),
    ("human", .49, .49, True),
])
def test_source_freshness_relaxes_only_dynamic(source, header_age, receive_age, usable):
    n = harness()
    now = time.monotonic()
    n.__dict__.update(voxel_size_m=.05, origin=np.zeros(3),
        workspace_min=np.full(3, -1.), workspace_max=np.full(3, 2.),
        max_search_distance_m=1.5)
    n._geometry_at = lambda stamp: (stamp, now, np.empty((0, 3)), np.empty(0))
    n.clouds = {source: {
        "message": SimpleNamespace(header=Header(stamp=stamped(100_000_000_000))),
        "received": now - receive_age,
        "indices": np.array([[10, 0, 0]]), "input_point_count": 1,
    }}
    indices, report = n._source(source, np.zeros((1, 3)), now, 100. + header_age, True)
    assert (indices is not None) == usable
    assert report["status"] == ("ready" if usable else "stale_cloud")
    assert report["max_age_s"] == (.8 if source == "dynamic" else .5)


@pytest.mark.parametrize("source,retained", [("dynamic", 2), ("human", 1)])
def test_cloud_history_uses_each_sources_age_limit(monkeypatch, source, retained):
    n = harness()
    n.cloud_histories = {}
    n.cloud_history_max_frames = 32
    wall_now = [10.]
    monkeypatch.setattr("rmp_camera.proximity_voxel_distance_node.time.monotonic", lambda: wall_now[0])
    n._cloud(source, SimpleNamespace(header=Header(stamp=stamped(100_000_000_000))))
    wall_now[0] += .6
    n._cloud(source, SimpleNamespace(header=Header(stamp=stamped(100_600_000_000))))
    assert len(n.cloud_histories[source]) == retained


def test_newest_cloud_waits_for_tf_without_starving_available_earlier_frame():
    n = harness()
    n.cloud_histories = {}
    n.cloud_history_max_frames = 32
    n.max_cloud_age_s = .5
    old = SimpleNamespace(header=Header(stamp=stamped(99_950_000_000)))
    new = SimpleNamespace(header=Header(stamp=stamped(100_020_000_000)))
    n._cloud("dynamic", old)
    n._cloud("dynamic", new)
    n._cloud("dynamic", old)
    assert len(n.cloud_histories["dynamic"]) == 2
    def poses(ros_now, stamp, *, max_age_s):
        assert max_age_s == .8
        ready = stamp.nanosec != 20_000_000
        return [{"position": np.zeros(3) if ready else None} for _ in range(4)]
    n._sensors = poses
    result = n._cloud_sensor_poses(100.1, time.monotonic())
    assert n.clouds["dynamic"]["message"] is old
    assert result["dynamic"][0]["position"] is not None
    n._sensors = lambda *args, **kwargs: [{"position": np.zeros(3)} for _ in range(4)]
    n._cloud_sensor_poses(100.1, time.monotonic())
    assert n.clouds["dynamic"]["message"] is new


@pytest.mark.parametrize("method", ["nearest_centroid", "huber"])
@pytest.mark.parametrize("source", ["dynamic", "human"])
def test_four_sensor_publish_uses_historical_pose_and_suppresses_duplicate_scalar_samples(method, source):
    n = harness()
    if source == "human":
        n.clouds[source] = n.clouds.pop("dynamic")
    n.__dict__.update(voxel_size_m=.05, origin=np.zeros(3), min_component_voxels=10,
        max_search_distance_m=1.5, max_source_sensor_delta_s=.35,
        workspace_min=np.full(3, -1.), workspace_max=np.full(3, 2.),
        use_point_representatives=True, offsets=np.zeros((4, 3)), sequence=1,
        cloud_distance_method=method, huber_local_radius_m=.05, huber_delta_m=.01, huber_min_points=5,
        huber_track_region=True, huber_region_match_distance_m=.08, huber_switch_margin_m=.03,
        huber_switch_frames=3, huber_track_max_gap_s=.5, huber_trackers={},
        workspace_bounds_source="config", workspace_bounds_topic="", workspace_bounds_stamp=1.,
        robot_radius_shrink_m=0., robot_filter_margin_m=0., forward_local=np.array([1, 0, 0]),
        distance_rate_hz=10., publish_merged_voxels=False, last_log=time.monotonic())
    for key in ("distance_pub", "range_distance_pub", "error_pub", "status_pub", "marker_pub", "sensor_tf_marker_pub"):
        setattr(n, key, Capture())
    for key in ("scalar_pubs", "range_scalar_pubs", "error_scalar_pubs",
                "raw_min_scalar_pubs", "raw_min_error_scalar_pubs"):
        setattr(n, key, [Capture() for _ in range(4)])
    points = np.array([[.501 + .05*i, .011, .011] for i in range(10)])
    if method == "huber":
        points = np.vstack((points, np.tile([.52, .011, .011], (20, 1))))
    indices, means, counts = voxel_observations(points, .05, np.zeros(3))
    n.clouds[source].update(indices=indices, representatives=means, point_counts=counts,
                               points=points, point_rows=observation_rows(
                                   np.floor(points/.05).astype(int), indices))
    latest = [dict(frame=f"tof{i}", position=np.array([.1, 0, 0]), forward=np.array([1, 0, 0]),
                   stamp=100.18, status="ready") for i in range(4)]
    historical = [dict(p, position=np.zeros(3), stamp=100.) for p in latest]
    header = Header(stamp=stamped(100_200_000_000), frame_id="base_link")
    reports = {source: {"status": "ready", "stamp_s": 100.}}
    args = (header, latest, indices, np.full(len(indices), 2 if source == "dynamic" else 4,
                                           dtype=np.uint8), reports, True, 0, 0.,
            {source: historical})
    n._publish(*args)
    expected = float(np.linalg.norm([.52, .011, .011] if method == "huber" else points[0]))
    np.testing.assert_allclose(n.distance_pub.messages[-1].data, [expected]*4, rtol=1e-6)
    np.testing.assert_allclose(n.error_pub.messages[-1].data, [expected-.52]*4, rtol=1e-6)
    first_values = {v.key: v.value for v in n.status_pub.messages[-1].status[0].values}
    if method == "huber":
        assert first_values["representative_method"] == "observed_point_nearest_local_huber_distance"
        assert float(first_values["raw_min_distance_m"]) == pytest.approx(np.linalg.norm(points[0]))
        # The baseline error uses the same historical .52m range as Huber.
        assert n.raw_min_error_scalar_pubs[0].messages[-1].data == pytest.approx(
            np.linalg.norm(points[0])-.52, abs=1e-7)
        assert first_values[source + "_huber_status"] == "ready"
        assert first_values["huber_tracking_status"] == "acquired"
        assert set(n.huber_trackers) == {(i, source) for i in range(4)}
    for line in (m for m in n.marker_pub.messages[-1].markers if m.ns == "distance_segments"):
        assert line.points[0].x == 0  # Historical reference, not latest x=.1.
    n._publish(*args)
    np.testing.assert_allclose(n.distance_pub.messages[-1].data, [expected]*4, rtol=1e-6)
    assert all(len(pub.messages) == 1 for pub in n.error_scalar_pubs)
    assert all(len(pub.messages) == 1 for pub in n.raw_min_error_scalar_pubs)
    assert all(math.isnan(v) for v in n.error_pub.messages[-1].data)
    values = {v.key: v.value for v in n.status_pub.messages[-1].status[0].values}
    assert values["comparison_status"] == "reused_vision_frame"
    assert values["sensor_tf_stamp_s"] == "100.0"
    if method == "huber":
        assert values["huber_tracking_status"] == "reused_frame"
    # Static retains the latest pose/range and repeated-cache comparison policy.
    n.static = {"lo": np.full(3, -1.), "hi": np.full(3, 2.)}
    static_args = (header, latest, indices, np.full(len(indices), 1, dtype=np.uint8),
                   {"static": {"status": "ready"}}, True, 0, 0., {})
    n._publish(*static_args)
    n._publish(*static_args)
    center = np.array([.525, .025, .025])
    static_distance = float(np.linalg.norm(center - [.1, 0, 0]))
    np.testing.assert_allclose(n.distance_pub.messages[-1].data, [static_distance]*4, rtol=1e-6)
    np.testing.assert_allclose(n.range_distance_pub.messages[-1].data, [.9]*4, rtol=1e-6)
    assert all(len(pub.messages) == 3 for pub in n.error_scalar_pubs)
    values = {v.key: v.value for v in n.status_pub.messages[-1].status[0].values}
    assert values["comparison_policy"] == "latest_fresh_range_at_distance_tick"
    assert values["comparison_sample_is_new"] == "True"
    assert values["representative_method"] == "voxel_center"
    assert math.isnan(float(values["raw_min_distance_m"]))
