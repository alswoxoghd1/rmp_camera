"""Analyze the timing and sensor fusion in a full or timing ESS debug bag."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sqlite3
import struct

import numpy as np

from rmp_camera.proximity_distance_analysis_core import error_statistics, number


SECOND = 1_000_000_000
CAMERA = "/camera0/camera"
ESS = "/rmp_camera/ess"
DISTANCE = "/rmp_camera/proximity_voxel_distance"
EDGE_DEPTH = "/rmp_camera/edge_filtered_depth/image_rect_raw"
EDGE_STATUS = "/rmp_camera/depth_edge_filter/status"
DYNAMIC = "/nvblox_node/dynamic_points"
VOXELS = f"{DISTANCE}/voxels"
MARKERS = f"{DISTANCE}/markers"
STATUS = f"{DISTANCE}/status"
ROSOUT = "/rosout"

# In a timing bag the second topic is a proxy. Never pool image and info counts.
STEREO = {
    "Camera IR left": (f"{CAMERA}/infra1/image_rect_raw", f"{CAMERA}/infra1/camera_info"),
    "Camera IR right": (f"{CAMERA}/infra2/image_rect_raw", f"{CAMERA}/infra2/camera_info"),
    "ESS input left": (f"{ESS}/left/image_rect", f"{ESS}/left/camera_info"),
    "ESS input right": (f"{ESS}/right/image_rect", f"{ESS}/right/camera_info"),
    "ESS disparity": (f"{ESS}/disparity", f"{ESS}/camera_info"),
    "ESS depth": (f"{ESS}/depth/image_rect_raw", f"{ESS}/depth/camera_info"),
}
DIAGNOSTIC_REASONS = {
    "no_fresh_depth", "stale_cloud", "stale_sensor_tf", "robot_geometry_unavailable",
    "no_component_meets_min_size", "target_jump_pending",
}


@dataclass
class Topic:
    type_name: str
    received: list = field(default_factory=list)
    headers: list = field(default_factory=list)


def stamp_ns(stamp):
    return stamp.sec * SECOND + stamp.nanosec


def cdr_header_ns(data):
    """Read the leading std_msgs/Header timestamp from plain ROS 2 CDR."""
    endian = {b"\x00\x00": ">", b"\x00\x01": "<"}.get(data[:2])
    if endian is None or len(data) < 12:
        raise ValueError("Expected a plain CDR message with a leading ROS Header")
    sec, nanosec = struct.unpack_from(endian + "iI", data, 4)
    if nanosec >= SECOND:
        raise ValueError("Invalid CDR header timestamp")
    return sec * SECOND + nanosec


def read_bag(path, sensor_id):
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    parts = [path] if path.is_file() and path.suffix == ".db3" else sorted(path.glob("*.db3"))
    if not parts:
        raise ValueError(f"No SQLite .db3 files found in {path}")
    ranges = f"/proximity_distance{sensor_id}"
    fusion = f"{DISTANCE}/sensor{sensor_id}/fusion"
    full_payloads = {ranges, fusion, STATUS, EDGE_STATUS, DYNAMIC, VOXELS, MARKERS, ROSOUT}
    header_types = {"sensor_msgs/msg/Image", "sensor_msgs/msg/CameraInfo",
                    "stereo_msgs/msg/DisparityImage"}
    topics = {}
    messages = defaultdict(list)
    resolved_types = {}
    for part in parts:
        with closing(sqlite3.connect(part.as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("PRAGMA temp_store = MEMORY")
            by_id, header_ids, payload_types = {}, [], {}
            for topic_id, name, type_name, encoding in db.execute(
                "SELECT id, name, type, serialization_format FROM topics"
            ):
                topic = topics.setdefault(name, Topic(type_name))
                if topic.type_name != type_name:
                    raise ValueError(f"Topic type changed between bag parts: {name}")
                by_id[topic_id] = name
                if name in full_payloads or type_name in header_types:
                    if encoding != "cdr":
                        raise ValueError(f"Unsupported encoding {encoding!r} for {name}")
                if name in full_payloads:
                    payload_types[topic_id] = type_name
                elif type_name in header_types:
                    header_ids.append(topic_id)

            # Read only timestamps for general topics and 12 bytes for image headers.
            # Split SQLite bags assign their own topic IDs.
            payload_sql = ",".join(map(str, payload_types)) or "NULL"
            header_sql = ",".join(map(str, header_ids)) or "NULL"
            for topic_id, received, data in db.execute(f"""
                SELECT topic_id, timestamp, CASE
                    WHEN topic_id IN ({payload_sql}) THEN data
                    WHEN topic_id IN ({header_sql}) THEN substr(data, 1, 12)
                END
                FROM messages ORDER BY timestamp
            """):
                name = by_id[topic_id]
                topic = topics[name]
                topic.received.append(received)
                if topic_id in payload_types:
                    type_name = payload_types[topic_id]
                    if type_name not in resolved_types:
                        resolved_types[type_name] = get_message(type_name)
                    message = deserialize_message(data, resolved_types[type_name])
                    if name in (DYNAMIC, VOXELS):
                        message = message.width * message.height
                    messages[name].append((received, message))
                elif data is not None:
                    topic.headers.append((received, cdr_header_ns(data)))

    for topic in topics.values():
        topic.received.sort()
    for rows in messages.values():
        rows.sort(key=lambda row: row[0])
    return topics, messages


def window(timestamps, start, end):
    return timestamps[bisect_left(timestamps, start):bisect_right(timestamps, end)]


def timing(timestamps, origin, gap_ns, start, end):
    intervals = np.diff(np.asarray(timestamps, dtype=np.int64))
    span = timestamps[-1] - timestamps[0] if timestamps else 0
    gaps = [(a, b) for a, b in zip(timestamps, timestamps[1:]) if b - a > gap_ns]
    return {
        "messages": len(timestamps),
        "window_hz": len(timestamps) * SECOND / (end - start) if end > start else None,
        "mean_hz": len(intervals) * SECOND / span if span > 0 else None,
        "median_interval_ms": float(np.median(intervals)) / 1e6 if len(intervals) else None,
        "p95_interval_ms": float(np.percentile(intervals, 95)) / 1e6 if len(intervals) else None,
        "max_interval_ms": float(max(intervals)) / 1e6 if len(intervals) else None,
        "gap_count": len(gaps),
        "gaps": [{"start_s": (a - origin) / SECOND, "end_s": (b - origin) / SECOND,
                  "duration_s": (b - a) / SECOND} for a, b in gaps],
        "first_s": (timestamps[0] - origin) / SECOND if timestamps else None,
        "last_s": (timestamps[-1] - origin) / SECOND if timestamps else None,
    }


def stamp_match(source, result):
    matches = source & result
    return {"source_unique_frames": len(source), "result_unique_frames": len(result),
            "matching_frames": len(matches),
            "return_fraction": len(matches) / len(source) if source else None}


def intervals(rows, key, origin, gap_ns):
    """Join consecutive observations of the same state without bridging missing messages."""
    runs = []
    current = ""
    previous = 0
    for timestamp, state in rows:
        contiguous = 0 <= timestamp - previous <= gap_ns
        if current and contiguous:
            runs[-1][2] = timestamp
        if state and (state != current or not contiguous):
            runs.append([state, timestamp, timestamp])
        current = state
        previous = timestamp
    return [{key: state, "start_s": (start - origin) / SECOND,
             "end_s": (end - origin) / SECOND, "duration_s": (end - start) / SECOND}
            for state, start, end in runs]


def distance_rows(messages, sensor_id, origin, gap_ns, range_scale):
    diag, fusion, ranges = [], [], []
    for received, msg in messages[STATUS]:
        for status in msg.status:
            if status.name != f"proximity_voxel_distance/sensor_{sensor_id}":
                continue
            values = {item.key: item.value for item in status.values}
            diag.append({"received_ns": received, "stamp_ns": stamp_ns(msg.header.stamp),
                         "status": status.message, "source": values.get("selected_source", ""),
                         "vision_m": number(values.get("distance_m")),
                         "proximity_m": number(values.get("sensor_distance_m")),
                         "comparison_status": values.get("comparison_status"),
                         "error_m": number(values.get("distance_error_m")),
                         "reasons": sorted({status.message, *values.values()} & DIAGNOSTIC_REASONS)})
    for received, msg in messages[f"{DISTANCE}/sensor{sensor_id}/fusion"]:
        fusion.append({"received_ns": received, "stamp_ns": stamp_ns(msg.header.stamp),
                       "status": msg.status, "source": msg.vision_source, "method": msg.vision_method,
                       "proximity_m": msg.proximity_distance_m, "vision_m": msg.vision_distance_m,
                       "fused_m": msg.fused_distance_m, "vision_fraction": msg.vision_fraction,
                       "bearing_deg": msg.bearing_deg, "vision_before_ns": stamp_ns(msg.vision_before),
                       "vision_after_ns": stamp_ns(msg.vision_after),
                       "proximity_stamp_ns": stamp_ns(msg.proximity_stamp)})
    for received, msg in messages[f"/proximity_distance{sensor_id}"]:
        ranges.append({"received_ns": received, "stamp_ns": stamp_ns(msg.header.stamp),
                       "proximity_raw": msg.range, "proximity_m": msg.range * range_scale})
    fusion.sort(key=lambda row: row["stamp_ns"])

    methods = Counter(row["method"] for row in fusion)
    comparison_errors = [r["error_m"] for r in diag if r["comparison_status"] == "valid"
                         and all(math.isfinite(r[k]) for k in ("vision_m", "proximity_m", "error_m"))]
    fused_pairs = [r for r in fusion if r["status"] == "fused" and all(
        math.isfinite(r[k]) for k in ("vision_m", "proximity_m", "fused_m"))]
    switches = {}
    for name, rows, distance in (("vision", diag, "vision_m"), ("fusion", fusion, "fused_m")):
        switches[name] = [
            {"tick_s": (b["stamp_ns"] - origin) / SECOND, "from": a["source"], "to": b["source"],
             "before_m": a[distance], "after_m": b[distance], "step_m": b[distance] - a[distance]}
            for a, b in zip(rows, rows[1:])
            if a["source"] and b["source"] and a["source"] != b["source"]
            and 0 < b["stamp_ns"] - a["stamp_ns"] <= gap_ns
            and math.isfinite(a[distance]) and math.isfinite(b[distance])
        ]
    result = {
        "raw_range_messages": len(ranges), "diagnostic_messages": len(diag), "fusion_messages": len(fusion),
        "finite_fusion_messages": sum(math.isfinite(r["fused_m"]) for r in fusion),
        "fusion_status_counts": dict(Counter(r["status"] for r in fusion)),
        "vision_methods": {method: {"count": methods[method],
                                    "fraction": methods[method] / len(fusion) if fusion else None}
                           for method in sorted({"observed", "interpolated", "unavailable", *methods})},
        "source_switches": switches,
        "vision_minus_proximity": accuracy(comparison_errors),
        "fused_minus_aligned_proximity": accuracy([r["fused_m"] - r["proximity_m"] for r in fused_pairs]),
        "invalid_fusion_intervals": intervals(
            [(r["stamp_ns"], "invalid" if not math.isfinite(r["fused_m"]) else "") for r in fusion],
            "state", origin, gap_ns),
        "diagnostic_intervals": {reason: intervals(
            [(r["received_ns"], reason if reason in r["reasons"] else "") for r in diag],
            "reason", origin, gap_ns) for reason in sorted(DIAGNOSTIC_REASONS)},
    }
    return {"range": ranges, "vision": diag, "fusion": fusion}, result


def accuracy(errors):
    result = error_statistics(errors)
    result["within_3cm_fraction"] = result["within_3cm_samples"] / len(errors) if errors else None
    return result


def pipeline_report(topics, sensor_id, start, end, gap_ns):
    fusion = f"{DISTANCE}/sensor{sensor_id}/fusion"
    stages = {label: next((name for name in candidates if name in topics and topics[name].received),
                          candidates[0]) for label, candidates in STEREO.items()}
    stages.update({"Filtered depth": EDGE_DEPTH, "nvblox dynamic": DYNAMIC, "Distance status": STATUS,
                   "RViz voxels": VOXELS, "RViz markers": MARKERS, f"Sensor {sensor_id} fusion": fusion})
    coverage = [topics[name].received for name in stages.values() if name in topics and topics[name].received]
    common = (max(t[0] for t in coverage), min(t[-1] for t in coverage)) if coverage else (end, start)
    common_window = common if common[0] < common[1] else None
    all_timing = {name: timing(t.received, start, gap_ns, start, end) for name, t in topics.items()}
    stage_report = {label: {"topic": name, "camera_info_proxy": name.endswith("/camera_info"),
                            "recorded": bool(name in topics and topics[name].received)}
                    for label, name in stages.items()}

    # List observed silences in time order and retain evidence from the upstream stage.
    # Both IR streams are peers, as are the two ESS inputs and the RViz outputs.
    parents = {
        "ESS input left": ("Camera IR left", "Camera IR right"),
        "ESS input right": ("Camera IR left", "Camera IR right"),
        "ESS disparity": ("ESS input left", "ESS input right"), "ESS depth": ("ESS disparity",),
        "Filtered depth": ("ESS depth",), "nvblox dynamic": ("Filtered depth", "ESS depth"),
        "Distance status": ("nvblox dynamic",), "RViz voxels": ("Distance status",),
        "RViz markers": ("Distance status",), f"Sensor {sensor_id} fusion": ("Distance status",),
    }
    events = []
    for label, name in stages.items():
        if not stage_report[label]["recorded"]:
            continue
        received = topics[name].received
        for a, b in zip([start, *received], [*received, end]):
            if b - a <= gap_ns:
                continue
            upstream_counts = {}
            for parent in parents.get(label, ()):
                parent_name = stages[parent]
                if stage_report[parent]["recorded"]:
                    stamps = topics[parent_name].received
                    upstream_counts[parent] = bisect_left(stamps, b) - bisect_right(stamps, a)
            events.append({"stage": label, "topic": name,
                           "kind": "startup" if b == received[0] else "tail" if a == received[-1] else "gap",
                           "start_s": (a - start) / SECOND, "end_s": (b - start) / SECOND,
                           "duration_s": (b - a) / SECOND, "upstream_messages": upstream_counts})
    events.sort(key=lambda event: event["start_s"])
    return {
        "stages": stage_report, "timing_all": all_timing,
        "common_active_window_s": [(t - start) / SECOND for t in common] if common_window else None,
        "timing_common": {name: timing(window(t.received, *common), start, gap_ns, *common)
                          for name, t in topics.items()} if common_window else {},
        "header_matches": header_matches(topics, stages, start, end),
        "header_matches_common": header_matches(topics, stages, *common) if common_window else {},
        "stage_silences": events,
    }


def header_matches(topics, stages, start, end):
    frames = {label: {stamp for received, stamp in topics[name].headers if start <= received <= end and stamp}
              for label, name in stages.items() if name in topics}
    raw_left, raw_right, ess_left, ess_right, disparity, depth = (frames.get(label, set()) for label in STEREO)
    paired_raw, paired_ess = raw_left & raw_right, ess_left & ess_right
    return {
        "camera_left_to_right": stamp_match(raw_left, raw_right),
        "ess_left_to_right": stamp_match(ess_left, ess_right),
        "camera_pairs_to_ess_pairs": stamp_match(paired_raw, paired_ess),
        "ess_pairs_to_disparity": stamp_match(paired_ess, disparity),
        "disparity_to_depth": stamp_match(disparity, depth),
        "depth_to_filtered_depth": stamp_match(depth, frames.get("Filtered depth", set())),
    }


def display_report(messages, sensor_id, origin, gap_ns):
    empty = {}
    for name in (DYNAMIC, VOXELS):
        rows = messages[name]
        empty[name] = {"recorded_frames": len(rows), "zero_point_frames": sum(count == 0 for _, count in rows),
                       "empty_intervals": intervals([(t, "empty" if count == 0 else "") for t, count in rows],
                                                    "state", origin, gap_ns)}
    marker_rows = []
    for received, msg in messages[MARKERS]:
        cleared, selected = False, False
        for marker in msg.markers:
            if marker.action == marker.DELETEALL:
                cleared, selected = True, False
            elif marker.id == sensor_id - 1 and marker.ns.endswith("/nearest_voxel"):
                selected = marker.action == marker.ADD
        marker_rows.append((received, "cleared_without_selected_voxel" if cleared and not selected else ""))
    return {
        "point_clouds": empty, "marker_arrays": len(marker_rows),
        "marker_clears_without_selected_voxel": sum(bool(state) for _, state in marker_rows),
        "marker_clear_intervals": intervals(marker_rows, "state", origin, gap_ns),
        "edge_filter_status": [{"received_s": (received - origin) / SECOND, "status": status.message,
                                "fields": {item.key: item.value for item in status.values}}
                               for received, msg in messages[EDGE_STATUS] for status in msg.status],
        "pipeline_logs": [{"received_s": (received - origin) / SECOND, "node": msg.name,
                           "level": msg.level, "message": msg.msg}
                          for received, msg in messages[ROSOUT]
                          if any(key in msg.name.lower() for key in ("ess", "nvblox", "edge_filter", "proximity"))],
    }


def write_sensor_csv(path, rows, origin):
    columns = ("stream", "received_s", "tick_s", "received_ns", "stamp_ns", "status", "source", "method",
               "proximity_raw", "proximity_m", "vision_m", "fused_m", "error_m", "comparison_status", "vision_fraction",
               "bearing_deg", "vision_before_ns", "vision_after_ns", "proximity_stamp_ns", "reasons")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        samples = sorted((row["received_ns"], name, index, row)
                         for name, series in rows.items() for index, row in enumerate(series))
        for _, name, _, row in samples:
            writer.writerow({**row, "stream": name, "received_s": (row["received_ns"] - origin) / SECOND,
                             "tick_s": (row["stamp_ns"] - origin) / SECOND,
                             "reasons": ",".join(row.get("reasons", []))})


def save_timeline(output, topics, rows, report, start, end, sensor_id, gap_ns, zoom):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pipeline, display, sensor = (report[key] for key in ("pipeline", "display", "sensor"))
    stages = dict(pipeline["stages"])
    rgb = f"{CAMERA}/color/image_raw"
    if rgb not in topics or not topics[rgb].received:
        rgb = f"{CAMERA}/color/camera_info"
    for label, name in {"RGB": rgb, "TF": "/tf",
                        "Robot spheres": "/rmp_camera/robot_collision_sphere_markers"}.items():
        stages[label] = {"topic": name, "camera_info_proxy": name.endswith("/camera_info")}
    canvas, (arrivals, distance) = plt.subplots(
        2, 1, sharex=True, figsize=(15, 9), gridspec_kw={"height_ratios": [1.3, 1]}, constrained_layout=True)
    try:
        labels = []
        empty_voxels = display["point_clouds"][VOXELS]["empty_intervals"]
        for i, (label, stage) in enumerate(stages.items()):
            topic = topics.get(stage["topic"])
            samples = topic.received if topic else []
            if samples:
                arrivals.plot([(t - start) / SECOND for t in samples], [i] * len(samples), "|",
                              color="tab:blue", markersize=6)
            labels.append(label + (" (info)" if stage["camera_info_proxy"] else "") +
                          (" (missing)" if not samples else ""))
            for event in pipeline["stage_silences"]:
                if event["stage"] == label:
                    shade(arrivals, event, "tab:red", y=i)
            if label == "RViz voxels":
                for event in empty_voxels:
                    shade(arrivals, event, "tab:orange", y=i)
            if label == "RViz markers":
                for event in display["marker_clear_intervals"]:
                    shade(arrivals, event, "tab:orange", y=i)
        arrivals.set_yticks(range(len(labels)), labels)
        arrivals.invert_yaxis()
        arrivals.set_title("Bag arrivals · red: silence · orange: empty voxels or missing selected marker")

        for stream, field, color, label in (("range", "proximity_m", "black", "Raw proximity"),
                                            ("vision", "vision_m", "tab:blue", "Vision estimate"),
                                            ("fusion", "fused_m", "tab:purple", "Fused distance")):
            times, values = [], []
            for row in sorted(rows[stream], key=lambda r: r["stamp_ns"]):
                tick = (row["stamp_ns"] - start) / SECOND
                if times and tick - times[-1] > gap_ns / SECOND:
                    times.append(tick)
                    values.append(math.nan)
                times.append(tick)
                values.append(row[field] * 100)
            distance.plot(times, values, color=color, label=label, linewidth=1)
        interpolated = [r for r in rows["fusion"] if r["method"] == "interpolated" and math.isfinite(r["fused_m"])]
        if interpolated:
            distance.scatter([(r["stamp_ns"] - start) / SECOND for r in interpolated],
                             [r["fused_m"] * 100 for r in interpolated], marker="D", s=14,
                             color="tab:purple", label="Interpolated vision")
        for event in sensor["invalid_fusion_intervals"]:
            shade(distance, event, "tab:red")
        distance.set_title(f"Sensor {sensor_id} on ROS message / fusion tick time · red: invalid fusion")
        distance.set_ylabel("Distance (cm)")
        distance.set_xlabel("Seconds relative to bag start")
        distance.legend(loc="upper right", ncol=2)
        for axis in (arrivals, distance):
            axis.grid(axis="x", alpha=.25)
        distance.set_xlim(*(zoom if zoom else (0, (end - start) / SECOND)))
        canvas.savefig(output, dpi=140)
    finally:
        plt.close(canvas)


def shade(axis, event, color, *, y=None):
    start, end = event["start_s"], event["end_s"]
    if y is not None and end > start:
        axis.broken_barh([(start, end - start)], (y - .33, .66), color=color, alpha=.28, zorder=1)
    elif y is not None:
        axis.vlines(start, y - .33, y + .33, color=color, alpha=.6, linewidth=1)
    elif end > start:
        axis.axvspan(start, end, color=color, alpha=.16, linewidth=0)
    else:
        axis.axvline(start, color=color, alpha=.22, linewidth=.8)


def choose_zoom(report, duration):
    candidates = [event for event in report["pipeline"]["stage_silences"] if event["kind"] != "startup"]
    events = candidates + report["sensor"]["invalid_fusion_intervals"]
    if not events:
        return None
    event = max(events, key=lambda item: item["duration_s"])
    return max(0, event["start_s"] - 1), min(duration, event["start_s"] + 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path, help="SQLite rosbag directory or .db3 file")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for the report and plots")
    parser.add_argument("--sensor", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--gap-ms", type=float, default=100., help="Flag intervals strictly above this threshold")
    parser.add_argument("--range-scale", type=float, default=.001,
                        help="Scale raw proximity Range.range to meters (default: ECAN millimeters)")
    parser.add_argument("--zoom", nargs=2, type=float, metavar=("START_S", "END_S"),
                        help="Choose a zoom window in seconds from bag start")
    args = parser.parse_args()
    if not math.isfinite(args.gap_ms) or args.gap_ms <= 0:
        parser.error("--gap-ms must be finite and positive")
    if not math.isfinite(args.range_scale) or args.range_scale <= 0:
        parser.error("--range-scale must be finite and positive")
    gap_ns = int(args.gap_ms * 1e6)
    bag = args.bag.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    paths = [output / name for name in ("summary.json", f"sensor{args.sensor}.csv", "timeline.png", "zoom.png")]
    if any(path.exists() for path in paths):
        parser.error(f"report files already exist in {output}")
    try:
        topics, messages = read_bag(bag, args.sensor)
    except (ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
    observed = [t.received for t in topics.values() if t.received]
    if not observed:
        parser.error("the bag contains no messages")
    start, end = min(t[0] for t in observed), max(t[-1] for t in observed)
    duration = (end - start) / SECOND
    if args.zoom and not 0 <= args.zoom[0] < args.zoom[1] <= duration:
        parser.error("--zoom requires 0 <= START_S < END_S <= bag duration")
    rows, sensor = distance_rows(messages, args.sensor, start, gap_ns, args.range_scale)
    report = {
        "bag": str(bag), "bag_start_ns": start, "duration_s": duration, "gap_ms": args.gap_ms,
        "sensor_id": args.sensor, "range_scale": args.range_scale, "sensor": sensor,
        "pipeline": pipeline_report(topics, args.sensor, start, end, gap_ns),
        "display": display_report(messages, args.sensor, start, gap_ns),
    }
    zoom = args.zoom or choose_zoom(report, duration)
    report["zoom_s"] = zoom
    output.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
    write_sensor_csv(paths[1], rows, start)
    save_timeline(paths[2], topics, rows, report, start, end, args.sensor, gap_ns, None)
    if zoom:
        save_timeline(paths[3], topics, rows, report, start, end, args.sensor, gap_ns, zoom)
    print(f"Analyzed {duration:.3f} s with {sensor['fusion_messages']} sensor {args.sensor} fusion messages. Report: {output}")


if __name__ == "__main__":
    main()
