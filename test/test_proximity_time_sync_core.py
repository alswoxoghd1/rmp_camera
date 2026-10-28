from rmp_camera.proximity_time_sync_core import CloudComparisonGate, StampedRangeBuffer


def test_nearest_uses_timestamp_not_arrival_order_or_distance_and_prefers_earlier_tie():
    history = StampedRangeBuffer(2, 20)
    history.add(1_200_000_000, "latest")
    history.add(990_000_000, "earlier")
    history.add(1_010_000_000, "later")
    assert history.nearest(1_000_000_000) == "earlier"
    assert history.nearest(1_009_000_000) == "later"
    assert history.nearest(2_000_000_000) == "latest"
    history.add(1_010_000_000, "replacement")
    assert len(history.entries) == 3
    assert history.nearest(1_009_000_000) == "replacement"


def test_history_limits_duration_and_count_and_ignores_invalid_stamp():
    history = StampedRangeBuffer(1, 2)
    assert history.nearest(1) is None
    for stamp in (0, 100_000_000, 200_000_000, 300_000_000):
        history.add(stamp, stamp)
    assert history.stamps == [200_000_000, 300_000_000]
    history.add(2_000_000_000, "new")
    history.add(100_000_000, "late old sample")
    assert history.entries == ["new"]


def test_cloud_gate_retries_missing_inputs_then_counts_one_success_per_sensor_and_source():
    gate = CloudComparisonGate()
    assert gate.is_new(0, "dynamic", 100, "no_range")
    assert not gate.is_new(0, "dynamic", 100, "no_range")
    assert gate.is_new(0, "dynamic", 100, "valid")
    assert not gate.is_new(0, "dynamic", 100, "valid")
    assert not gate.is_new(0, "dynamic", 99, "valid")
    assert gate.is_new(1, "dynamic", 100, "valid")
    assert gate.is_new(0, "human", 100, "valid")
    assert gate.is_new(0, "dynamic", 101, "valid")
