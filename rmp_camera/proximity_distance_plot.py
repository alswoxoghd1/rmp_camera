"""Create per-sensor diagnostic and fusion plots from an experiment record."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path

from rmp_camera.proximity_distance_analysis_core import FUSION_HEADER, FUSION_ROW, number


def _read_distance_rows(path):
    comparisons, fusion = defaultdict(list), defaultdict(list)
    columns, fusion_columns = (), ()
    with path.open(encoding="utf-8", newline="") as stream:
        for fields in csv.reader(stream, delimiter="\t"):
            if not fields:
                continue
            first = fields[0]
            if first == "# SUMMARY_BEGIN":
                break
            if first == FUSION_HEADER:
                fusion_columns = fields[1:]
                continue
            if first == FUSION_ROW:
                row = dict(zip(fusion_columns, fields[1:]))
                destination = fusion
            elif first.startswith("#"):
                continue
            elif not columns:
                columns = fields
                continue
            else:
                row = dict(zip(columns, fields))
                destination = comparisons
            sensor_id = row.get("sensor_id", "")
            if sensor_id.isdigit():
                destination[int(sensor_id)].append(row)
    return comparisons, fusion


def save_distance_plots(path, *, overwrite=False):
    # The recorder may run on a machine without a display server.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    comparisons, fusion = _read_distance_rows(path)
    sensors = sorted(comparisons.keys() | fusion.keys())
    paths = []
    colors = {"static": "tab:blue", "dynamic": "tab:orange", "human": "tab:green"}
    for sensor_id in sensors:
        samples = comparisons.get(sensor_id, [])
        fusion_samples = fusion.get(sensor_id, [])
        times = [number(row.get("elapsed_s")) for row in samples]
        xlabel = "Elapsed recording time (s)"
        if fusion_samples:
            # Both streams describe the same calculation clock. A fusion
            # message arrives later, but is plotted at the frame it represents.
            calculation_stamps = [number(row.get("calculation_stamp_s")) for row in samples]
            fusion_stamps = [number(row.get("frame_stamp_ns")) / 1e9 for row in fusion_samples]
            origin = min((s for s in calculation_stamps + fusion_stamps if math.isfinite(s)), default=0.)
            times = [s - origin for s in calculation_stamps]
            fusion_times = [s - origin for s in fusion_stamps]
            xlabel = "Elapsed calculation time (s)"
        valid = [row.get("comparison_status") == "valid" for row in samples]
        # Show every recorded range independently of the vision/comparison
        # result. Missing or nonfinite values remain gaps; do not synthesize data.
        sensor = [number(row.get("sensor_distance_m")) * 100 for row in samples]
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
        try:
            axes[0].plot(times, sensor, color="black", linewidth=1.2, label="Proximity sensor")
            axes[2].plot(times, sensor, color="black", linewidth=1.2, label="Proximity sensor")
            axes[1].axhspan(-3, 3, color="green", alpha=.10, label="±3 cm")
            axes[1].axhline(0, color="black", linewidth=.7)
            details = []
            for row in samples:
                try:
                    details.append(json.loads(row.get("details_json") or "{}"))
                except (TypeError, ValueError):
                    details.append({})
            for source, color in colors.items():
                selected = [ok and row.get("selected_source") == source
                            for row, ok in zip(samples, valid)]
                axes[0].scatter([t for t, keep in zip(times, selected) if keep],
                                [number(r.get("vision_distance_m")) * 100
                                 for r, keep in zip(samples, selected) if keep],
                                s=10, color=color, label=f"Vision: {source}")
                axes[1].scatter([t for t, keep in zip(times, selected) if keep],
                                [number(r.get("distance_error_m")) * 100
                                 for r, keep in zip(samples, selected) if keep],
                                s=10, color=color, label=source)
                candidates = [number(d.get(source + "_distance_m")) * 100 for d in details]
                axes[2].plot(times, candidates, color=color, linewidth=.9,
                             label=f"{source}: eligible candidate")
            legacy = [number(d.get("legacy_static_center_distance_m"))*100 for d in details]
            if any(math.isfinite(value) for value in legacy):
                axes[2].plot(times, legacy, color="gray", linestyle="--", linewidth=1.1,
                             label="Static: legacy ESDF center")
                errors = [number(d.get("legacy_static_center_error_m"))*100
                          if d.get("static_comparison_status") == "valid" else math.nan for d in details]
                axes[1].plot(times, errors, color="gray", linestyle="--", linewidth=.9,
                             label="Legacy static error (same-tick range)")
            if fusion_samples:
                fused = [number(row.get("fused_distance_m")) * 100 for row in fusion_samples]
                axes[0].plot(fusion_times, fused, color="tab:purple", linewidth=1.35,
                             marker=".", markersize=3, label="Fused distance")
                interpolated = [(t, d) for t, d, row in zip(fusion_times, fused, fusion_samples)
                                if row.get("vision_method") == "interpolated" and math.isfinite(d)]
                if interpolated:
                    xt, yt = zip(*interpolated)
                    axes[0].scatter(xt, yt, marker="D", s=18, color="tab:purple",
                                    zorder=4, label="Fused with interpolated vision")
            title = "proximity, vision and fusion" if fusion_samples else "proximity and vision distance"
            axes[0].set_title(f"Sensor {sensor_id}: {title}")
            axes[0].set_ylabel("Distance (cm)")
            axes[1].set_ylabel("Vision − sensor (cm)")
            axes[2].set_ylabel("Candidate distance (cm)")
            axes[2].set_xlabel(xlabel)
            for axis in axes:
                axis.grid(alpha=.25)
                axis.legend(loc="best", fontsize="small")
            output = path.with_name(f"{path.stem}_sensor{sensor_id}_analysis.png")
            with output.open("wb" if overwrite else "xb") as stream:
                fig.savefig(stream, format="png", dpi=150)
            paths.append(output)
        finally:
            plt.close(fig)
    return paths
