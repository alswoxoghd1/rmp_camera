import csv
import io
import json
import math

import pytest

from rmp_camera.proximity_distance_analysis_core import (
    DistanceAnalysisRecorder, SensorStatistics, error_statistics,
)


def values(vision, sensor, error, source="human", status="valid"):
    return {"distance_m": str(vision), "sensor_distance_m": str(sensor),
            "distance_error_m": str(error), "selected_source": source,
            "comparison_status": status, "distance_definition": "test",
            "sequence": "12", "human_stamp_s": "100.1"}


def test_statistics_and_steps_identify_sensor_vs_vision_changes_and_reset_at_invalid_row():
    stats = SensorStatistics()
    stats.add(values(.5, .55, -.05), "partial_sources")
    delta = stats.add(values(.5, .6, -.1), "partial_sources")
    assert delta["vision"] == 0
    assert delta["sensor"] == pytest.approx(.05)
    stats.add(values(.6, .6, 0, "static"), "valid")
    stats.add(values("nan", .6, "nan", status="vision_distance_unavailable"), "missing_sensor_tf")
    delta = stats.add(values(1.0, .98, .02, "static"), "valid")
    assert all(math.isnan(v) for v in delta.values())
    result = stats.summary()
    assert result["total_rows"] == 5
    assert result["valid_samples"] == 4
    assert result["invalid_rows"] == 1
    assert result["mean_error_m"] == pytest.approx(-.0325)
    assert result["mae_m"] == pytest.approx(.0425)
    assert result["within_5cm_samples"] == 3
    assert result["negative_samples"] == 2
    assert result["source_changes_between_consecutive_valid_rows"] == 1
    assert result["max_consecutive_valid_step_m"]["vision"] == pytest.approx(.1)
    assert result["max_consecutive_valid_step_m"]["sensor"] == pytest.approx(.05)
    assert result["by_selected_source"]["human"]["mae_m"] == pytest.approx(.075)
    assert result["by_selected_source"]["static"]["mae_m"] == pytest.approx(.01)


def test_txt_keeps_coherent_rows_missing_stamps_and_raw_details_then_appends_summary(tmp_path):
    path = tmp_path / "experiment.txt"
    recorder = DistanceAnalysisRecorder(path, {"sensor_id": 0})
    raw = values(.5, .55, -.05)
    raw["sensor_frame"] = "tof6_1_R"
    raw["note"] = '한글\t"quoted"'
    recorder.record(3, 100.2, raw, "partial_sources", 1.0)
    recorder.record(4, 100.2, values("nan", .5, "nan", "none", "missing_range"), "missing_tf", 1.0)
    recorder.record(3, 100.3, values(.6, .6, 0, "static"), "valid", 1.1)
    recorder.finish()
    recorder.finish()
    text = path.read_text()
    assert text.count("# SUMMARY_BEGIN") == 1
    data = text.split("# SUMMARY_BEGIN")[0]
    rows = list(csv.DictReader(io.StringIO("\n".join(
        line for line in data.splitlines() if not line.startswith("#"))), delimiter="\t"))
    assert len(rows) == 3
    assert rows[0]["calculation_stamp_s"] == "100.2"
    assert rows[0]["vision_distance_m"] == "0.5"
    assert rows[0]["sensor_distance_m"] == "0.55"
    assert rows[0]["distance_error_m"] == "-0.05"
    assert rows[0]["source_stamp_s"] == "100.1"
    assert rows[2]["source_stamp_s"] == ""  # ESDF query time is not observation time.
    assert json.loads(rows[0]["details_json"]) == raw
    summary = json.loads(text.split("# SUMMARY_JSON_BEGIN\n")[1].split("\n# SUMMARY_END")[0])
    assert summary["sensors"]["3"]["valid_samples"] == 2
    assert summary["sensors"]["4"]["valid_samples"] == 0
    assert summary["sensors"]["4"]["invalid_reasons"] == {"missing_range": 1}
    with pytest.raises(FileExistsError):
        DistanceAnalysisRecorder(path, {})


def test_no_input_and_invalid_numeric_values_produce_no_misleading_zero_error(tmp_path):
    recorder = DistanceAnalysisRecorder(tmp_path / "empty.txt", {})
    assert recorder.summary()["sensors"] == {}
    recorder.finish()
    assert "수신한 센서 결과 없음" in recorder.path.read_text()
    stats = SensorStatistics()
    stats.add(values("nan", .5, 0), "partial_sources")
    assert stats.summary()["valid_samples"] == 0
    assert "mae_m" not in stats.summary()
    assert stats.summary()["invalid_reasons"] == {"invalid_numeric_values": 1}
    assert error_statistics([]) == {"valid_samples": 0}


def test_reused_cloud_rows_are_not_saved_or_counted_but_static_rows_remain(tmp_path):
    recorder = DistanceAnalysisRecorder(tmp_path / "deduplicated.txt", {})
    sample = values(.5, .55, -.05, "dynamic")
    sample.update(comparison_sample_is_new="True", vision_sample_id="dynamic:100000000000",
                  range_vision_stamp_delta_s="0.002", range_vision_abs_stamp_delta_s="0.002")
    recorder.record(3, 100.1, sample, "valid", 1.)
    repeated = dict(sample, comparison_sample_is_new="False", comparison_status="reused_vision_frame")
    recorder.record(3, 100.2, repeated, "valid", 1.1)
    recorder.record(3, 100.3, repeated, "valid", 1.2)
    static = dict(sample, selected_source="static", comparison_sample_is_new="False")
    recorder.record(3, 100.4, static, "valid", 1.3)
    recorder.record(3, 100.5, static, "valid", 1.4)
    assert recorder.summary()["sensors"]["3"]["valid_samples"] == 3
    assert recorder.summary()["skipped_reused_cloud_rows"] == {"3": 2}
    recorder.finish()
    data = recorder.path.read_text().split("# SUMMARY_BEGIN")[0]
    rows = list(csv.DictReader(io.StringIO("\n".join(
        line for line in data.splitlines() if not line.startswith("#"))), delimiter="\t"))
    assert len(rows) == 3
    assert rows[0]["range_vision_stamp_delta_s"] == "0.002"


def test_huber_txt_and_summary_compare_baselines_on_the_same_cloud_sample(tmp_path):
    recorder = DistanceAnalysisRecorder(tmp_path / "huber.txt", {})
    sample = values(.50, .51, -.01, "dynamic")
    sample.update(representative_method="observed_point_nearest_local_huber_distance",
                  cloud_distance_method="huber", raw_min_distance_m="0.47",
                  raw_min_distance_error_m="-0.04", legacy_centroid_distance_m="0.48",
                  huber_estimate_distance_m="0.499", huber_endpoint_snap_m="0.001",
                  huber_local_point_count="20", huber_status="ready", huber_track_region="True",
                  huber_tracking_status="closer_region_pending", huber_pending_switch_frames="2",
                  huber_region_anchor_m="[0.5, 0.0, 0.0]")
    recorder.record(3, 100., sample, "partial_sources", 1.)
    recorder.record(3, 100.1, dict(sample, comparison_sample_is_new="False"), "partial_sources", 1.1)
    recorder.record(3, 100.2, values(.5, .51, -.01, "static"), "valid", 1.2)
    paired = recorder.summary()["sensors"]["3"]["huber_same_frame_comparison"]
    assert paired["representative"]["valid_samples"] == 1
    assert paired["representative"]["mae_m"] == pytest.approx(.01)
    assert paired["raw_min"]["mae_m"] == pytest.approx(.04)
    assert paired["legacy_centroid"]["mae_m"] == pytest.approx(.03)
    recorder.finish()
    text = recorder.path.read_text()
    data = text.split("# SUMMARY_BEGIN")[0]
    rows = list(csv.DictReader(io.StringIO("\n".join(
        line for line in data.splitlines() if not line.startswith("#"))), delimiter="\t"))
    assert len(rows) == 2
    assert rows[0]["huber_estimate_distance_m"] == "0.499"
    assert rows[0]["raw_min_distance_error_m"] == "-0.04"
    assert rows[0]["huber_tracking_status"] == "closer_region_pending"
    assert rows[0]["huber_pending_switch_frames"] == "2"
    assert "동일 프레임 Huber 비교 1행" in text
