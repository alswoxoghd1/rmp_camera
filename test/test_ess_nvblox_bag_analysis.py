from collections import defaultdict
import struct
from types import SimpleNamespace

from rmp_camera.ess_nvblox_bag_analysis import SECOND, cdr_header_ns, distance_rows, intervals, timing


def test_cdr_reads_only_the_ros_header_stamp():
    for encapsulation, endian in ((b"\x00\x00\x00\x00", ">"), (b"\x00\x01\x00\x00", "<")):
        prefix = encapsulation + struct.pack(endian + "iI", 42, 17)
        assert cdr_header_ns(prefix) == 42 * SECOND + 17


def test_timing_distinguishes_window_throughput_and_inter_message_gaps():
    result = timing([0, SECOND // 10, SECOND // 2], 0, SECOND // 10, 0, SECOND)

    assert result["gap_count"] == 1
    assert result["gaps"][0]["duration_s"] == 0.4
    assert result["mean_hz"] == 4
    assert result["window_hz"] == 3


def test_invalid_intervals_end_at_recovery_and_split_at_silence():
    samples = [(0, "invalid"), (10, ""), (20, "invalid"), (30, "invalid"), (80, "invalid"), (90, "")]

    assert intervals(samples, "state", 0, 20) == [
        {"state": "invalid", "start_s": 0, "end_s": 10 / SECOND, "duration_s": 10 / SECOND},
        {"state": "invalid", "start_s": 20 / SECOND, "end_s": 30 / SECOND, "duration_s": 10 / SECOND},
        {"state": "invalid", "start_s": 80 / SECOND, "end_s": 90 / SECOND, "duration_s": 10 / SECOND},
    ]


def test_raw_ecan_range_is_retained_and_scaled_to_meters():
    stamp = SimpleNamespace(sec=1, nanosec=0)
    sample = SimpleNamespace(header=SimpleNamespace(stamp=stamp), range=750.0)
    messages = defaultdict(list, {"/proximity_distance3": [(SECOND, sample)]})

    rows, _ = distance_rows(messages, 3, SECOND, SECOND // 10, .001)

    assert rows["range"][0]["proximity_raw"] == 750.0
    assert rows["range"][0]["proximity_m"] == .75
