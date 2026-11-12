"""Create per-sensor plots from the completed diagnostic TXT record."""

import csv
import json
import math
from itertools import takewhile
from pathlib import Path

from rmp_camera.proximity_distance_analysis_core import number


def save_distance_plots(path, *, overwrite=False):
    # The recorder may run on a machine without a display server.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    with path.open(encoding="utf-8", newline="") as stream:
        data_lines = takewhile(lambda line: not line.startswith("# SUMMARY_BEGIN"), stream)
        rows = list(csv.DictReader((line for line in data_lines
                                    if line.strip() and not line.startswith("#")),
                                   delimiter="\t"))
    sensors = sorted({int(row["sensor_id"]) for row in rows
                      if row.get("sensor_id", "").isdigit()})
    paths = []
    colors = {"static": "tab:blue", "dynamic": "tab:orange", "human": "tab:green"}
    for sensor_id in sensors:
        samples = [row for row in rows if row.get("sensor_id") == str(sensor_id)]
        times = [number(row.get("elapsed_s")) for row in samples]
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
            axes[0].set_title(f"Sensor {sensor_id}: proximity and vision distance")
            axes[0].set_ylabel("Distance (cm)")
            axes[1].set_ylabel("Vision − sensor (cm)")
            axes[2].set_ylabel("Candidate distance (cm)")
            axes[2].set_xlabel("Elapsed recording time (s)")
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
