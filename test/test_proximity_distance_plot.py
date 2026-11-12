import pytest

pytest.importorskip("matplotlib")

from rmp_camera.proximity_distance_analysis_core import DistanceAnalysisRecorder
from rmp_camera.proximity_distance_plot import save_distance_plots


def test_completed_record_creates_one_png_per_recorded_sensor(tmp_path):
    path = tmp_path / "all_test.txt"
    recorder = DistanceAnalysisRecorder(path, {"sensor_id": 0})
    sample = {"distance_m": "0.23", "sensor_distance_m": "0.25",
              "distance_error_m": "-0.02", "selected_source": "dynamic",
              "comparison_status": "valid", "dynamic_distance_m": "0.23",
              "static_distance_m": "0.3", "static_mesh_distance_m": "0.3",
              "legacy_static_center_distance_m": "0.35", "legacy_static_center_error_m": "0.10",
              "static_comparison_status": "valid"}
    recorder.record(3, 100., sample, "valid", 1.)
    recorder.record(4, 100., dict(sample, comparison_status="no_range"), "partial_sources", 1.)
    recorder.finish()
    paths = save_distance_plots(path)
    assert [p.name for p in paths] == ["all_test_sensor3_analysis.png", "all_test_sensor4_analysis.png"]
    assert all(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for p in paths)
    with pytest.raises(FileExistsError):
        save_distance_plots(path)


def test_empty_record_creates_no_graph(tmp_path):
    recorder = DistanceAnalysisRecorder(tmp_path / "empty.txt", {})
    recorder.finish()
    assert save_distance_plots(recorder.path) == []
