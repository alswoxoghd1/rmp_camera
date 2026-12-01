import math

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


def test_fusion_plot_uses_frame_time_and_preserves_invalid_frames(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    path = tmp_path / "fusion.txt"
    recorder = DistanceAnalysisRecorder(path, {})
    comparison = {"distance_m": ".4", "sensor_distance_m": ".5", "distance_error_m": "-.1",
                  "comparison_status": "valid", "selected_source": "dynamic"}
    recorder.record(3, 100., comparison, "valid", 1.)
    recorder.record(3, 100.1, dict(comparison, comparison_sample_is_new="False"), "valid", 1.1)
    for frame, delay, distance, method in [
        (100_000_000_000, 1.20, .48, "observed"),
        (100_100_000_000, 1.32, .44, "interpolated"),
        (100_200_000_000, 1.41, math.nan, "unavailable"),
        (100_300_000_000, 1.52, .46, "observed"),
    ]:
        recorder.record_fusion(3, frame, {"fused_distance_m": distance, "vision_method": method}, delay)
    recorder.finish()
    result = recorder.summary()
    assert result["sensors"]["3"]["total_rows"] == 1
    assert result["fusion"]["3"] == {
        "total_rows": 4, "finite_distance_rows": 3, "interpolated_vision_rows": 1,
    }
    assert "# FUSION\t1.32\t100100000000\t3\t" in path.read_text()

    plot_results = {}
    original_plot, original_scatter = Axes.plot, Axes.scatter

    def plot(axis, x, y, *args, **kwargs):
        if kwargs.get("label") == "Fused distance":
            plot_results["fused"] = (x, y)
        return original_plot(axis, x, y, *args, **kwargs)

    def scatter(axis, x, y, *args, **kwargs):
        if kwargs.get("label") == "Fused with interpolated vision":
            plot_results["interpolated"] = (x, y)
        return original_scatter(axis, x, y, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", plot)
    monkeypatch.setattr(Axes, "scatter", scatter)
    assert save_distance_plots(path)[0].name == "fusion_sensor3_analysis.png"
    times, distances = plot_results["fused"]
    assert times == pytest.approx([0., .1, .2, .3])
    assert distances == pytest.approx([48., 44., math.nan, 46.], nan_ok=True)
    times, distances = plot_results["interpolated"]
    assert times == pytest.approx([.1])
    assert distances == pytest.approx([44.])
