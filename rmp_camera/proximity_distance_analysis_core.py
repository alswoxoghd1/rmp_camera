"""TXT experiment records and statistics from coherent distance diagnostics."""

from collections import Counter
import csv
from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np


FUSION_HEADER = "# FUSION_COLUMNS"
FUSION_ROW = "# FUSION"


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return float("nan")


def error_statistics(errors):
    if not errors:
        return {"valid_samples": 0}
    values = np.asarray(errors, dtype=float)
    absolute = np.abs(values)
    return {
        "valid_samples": len(values), "mean_error_m": float(values.mean()),
        "median_error_m": float(np.median(values)), "mae_m": float(absolute.mean()),
        "rmse_m": float(np.sqrt(np.mean(values * values))),
        "std_error_m": float(values.std()), "min_error_m": float(values.min()),
        "max_error_m": float(values.max()), "p95_absolute_error_m": float(np.quantile(absolute, .95)),
        "negative_samples": int(np.count_nonzero(values < 0)),
        "within_3cm_samples": int(np.count_nonzero(absolute <= .03)),
        "within_5cm_samples": int(np.count_nonzero(absolute <= .05)),
        "within_10cm_samples": int(np.count_nonzero(absolute <= .10)),
    }


class SensorStatistics:
    def __init__(self):
        self.total = 0
        self.errors = []
        self.by_source = {}
        self.huber_pairs = {key: [] for key in ("representative", "raw_min", "legacy_centroid")}
        self.invalid_reasons = Counter()
        self.vision_statuses = Counter()
        self.endpoint_definitions = Counter()
        self.previous = None
        self.max_steps = {key: 0.0 for key in ("vision", "sensor", "error")}
        self.source_changes = 0

    def add(self, values, vision_status):
        self.total += 1
        self.vision_statuses[vision_status] += 1
        self.endpoint_definitions[values.get("distance_definition", "unknown")] += 1
        vision, sensor, error = (number(values.get(key)) for key in
                                 ("distance_m", "sensor_distance_m", "distance_error_m"))
        status = values.get("comparison_status", "missing_comparison_status")
        if status != "valid" or not all(math.isfinite(v) for v in (vision, sensor, error)):
            self.invalid_reasons[status if status != "valid" else "invalid_numeric_values"] += 1
            self.previous = None
            return {"vision": float("nan"), "sensor": float("nan"), "error": float("nan")}
        source = values.get("selected_source", "unknown")
        self.errors.append(error)
        self.by_source.setdefault(source, []).append(error)
        # Compare the same source/frame/reference/range, not unrelated scalar topics.
        raw_error = number(values.get("raw_min_distance_error_m"))
        legacy_distance = number(values.get("legacy_centroid_distance_m"))
        if (source in ("dynamic", "human")
                and values.get("representative_method") == "observed_point_nearest_local_huber_distance"
                and math.isfinite(raw_error) and math.isfinite(legacy_distance)):
            self.huber_pairs["representative"].append(error)
            self.huber_pairs["raw_min"].append(raw_error)
            self.huber_pairs["legacy_centroid"].append(legacy_distance-sensor)
        current = {"vision": vision, "sensor": sensor, "error": error, "source": source}
        deltas = {key: float("nan") for key in self.max_steps}
        if self.previous is not None:
            for key in deltas:
                deltas[key] = current[key] - self.previous[key]
                self.max_steps[key] = max(self.max_steps[key], abs(deltas[key]))
            self.source_changes += source != self.previous["source"]
        self.previous = current
        return deltas

    def summary(self):
        return {"total_rows": self.total, "invalid_rows": sum(self.invalid_reasons.values()),
                **error_statistics(self.errors), "invalid_reasons": dict(self.invalid_reasons),
                "vision_statuses": dict(self.vision_statuses),
                "endpoint_definitions": dict(self.endpoint_definitions),
                "max_consecutive_valid_step_m": dict(self.max_steps),
                "source_changes_between_consecutive_valid_rows": self.source_changes,
                "huber_same_frame_comparison": {key: error_statistics(errors)
                                                 for key, errors in self.huber_pairs.items()},
                "by_selected_source": {key: error_statistics(errors)
                                       for key, errors in self.by_source.items()}}


class DistanceAnalysisRecorder:
    COLUMNS = (
        "received_wall_time", "elapsed_s", "calculation_stamp_s", "sequence", "sensor_id",
        "sensor_frame", "vision_status", "comparison_status", "range_topic",
        "vision_distance_m", "sensor_distance_m", "distance_error_m", "selected_source",
        "distance_definition", "range_stamp_s", "sensor_tf_stamp_s", "source_stamp_s",
        "comparison_policy", "comparison_sample_is_new", "vision_sample_id", "vision_stamp_s",
        "vision_stamp_ns", "comparison_reference_stamp_s", "range_vision_stamp_delta_s",
        "range_vision_abs_stamp_delta_s",
        "range_message_age_s", "range_receive_age_s", "source_header_age_s",
        "static_cache_age_s", "representative_point_count", "voxel_center_m", "distance_endpoint_m",
        "cloud_distance_method", "raw_min_distance_m", "raw_min_distance_error_m",
        "legacy_centroid_distance_m", "huber_estimate_distance_m", "huber_endpoint_snap_m",
        "huber_local_point_count", "huber_local_voxel_count", "huber_downweighted_point_count",
        "huber_local_radius_m", "huber_delta_m", "huber_min_points", "huber_status",
        "huber_track_region", "huber_tracking_status", "huber_pending_switch_frames",
        "huber_region_anchor_m", "huber_region_center_m", "huber_region_association_distance_m",
        "huber_region_match_distance_m", "huber_switch_margin_m", "huber_switch_frames",
        "huber_track_max_gap_s",
        "vision_step_m", "sensor_step_m", "error_step_m", "details_json",
    )
    FUSION_COLUMNS = (
        "received_elapsed_s", "frame_stamp_ns", "sensor_id", "sensor_frame", "fusion_status",
        "vision_method", "vision_source", "fused_distance_m", "vision_distance_m",
        "proximity_distance_m", "bearing_deg", "vision_fraction",
        "vision_before_ns", "vision_after_ns", "proximity_stamp_ns",
    )

    def __init__(self, path, metadata):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.path.open("x", encoding="utf-8", newline="")
        self.writer = csv.writer(self.file, delimiter="\t", lineterminator="\n")
        self.metadata = dict(metadata)
        self.metadata["started_wall_time"] = datetime.now().astimezone().isoformat()
        self.sensors = {}
        self.fusion_counts = {}
        self.skipped_reused_cloud_rows = Counter()
        self.closed = False
        self.file.write("# Proximity distance analysis v5 — UTF-8 tab-separated data\n")
        self.file.write("# 거리 단위=m, 오차=비전 거리-선택된 근접센서 거리\n")
        self.file.write("# 각 행은 하나의 /status 계산 결과. 사람/동적 점군의 중복 비교는 기록하지 않습니다.\n")
        self.file.write("# 정적 ESDF의 기존 최신 센서값 비교와 캐시 반복 기록은 유지합니다.\n")
        self.file.write("# Huber/원래 점 최소/기존 복셀 평균점은 선택된 동일 소스·프레임·센서값으로 비교합니다.\n")
        self.file.write("# 통계는 comparison_status=valid이고 세 거리값이 유한한 행만 사용합니다.\n")
        self.file.write("# source_stamp_s는 정적 ESDF 관측 시각을 뜻하지 않으며 static은 비워둡니다.\n")
        self.file.write("# FUSION 행은 별도 퓨전 메시지이며 frame_stamp_ns는 대상 프레임 시각입니다.\n")
        self.file.write("# metadata=" + json.dumps(self.metadata, ensure_ascii=False, allow_nan=False) + "\n")
        self.writer.writerow((FUSION_HEADER, *self.FUSION_COLUMNS))
        self.writer.writerow(self.COLUMNS)
        self.file.flush()

    def record(self, sensor_id, calculation_stamp, values, vision_status, elapsed_s):
        if self.closed:
            return
        if (values.get("selected_source") in ("dynamic", "human")
                and str(values.get("comparison_sample_is_new", "true")).lower() == "false"):
            self.skipped_reused_cloud_rows[sensor_id] += 1
            return
        statistics = self.sensors.setdefault(sensor_id, SensorStatistics())
        deltas = statistics.add(values, vision_status)
        source = values.get("selected_source", "none")
        row = {
            "received_wall_time": datetime.now().astimezone().isoformat(),
            "elapsed_s": elapsed_s, "calculation_stamp_s": calculation_stamp,
            "sensor_id": sensor_id, "vision_status": vision_status,
            "vision_distance_m": values.get("distance_m", "nan"),
            "source_stamp_s": values.get(source + "_stamp_s", "") if source != "static" else "",
            "source_header_age_s": values.get(source + "_header_age_s", ""),
            "static_cache_age_s": values.get("static_cache_age_s", ""),
            **{key + "_step_m": delta for key, delta in deltas.items()},
            "details_json": json.dumps(values, ensure_ascii=False, allow_nan=False),
        }
        for column in self.COLUMNS:
            if column not in row:
                row[column] = values.get(column, "")
        self.writer.writerow([row[column] for column in self.COLUMNS])
        self.file.flush()

    def record_fusion(self, sensor_id, frame_stamp_ns, values, received_elapsed_s):
        if self.closed:
            return
        row = dict(values, sensor_id=sensor_id, frame_stamp_ns=frame_stamp_ns,
                   received_elapsed_s=received_elapsed_s)
        self.writer.writerow((FUSION_ROW, *(row.get(column, "") for column in self.FUSION_COLUMNS)))
        self.file.flush()
        counts = self.fusion_counts.setdefault(sensor_id, Counter())
        counts["total_rows"] += 1
        counts["finite_distance_rows"] += math.isfinite(number(values.get("fused_distance_m")))
        counts["interpolated_vision_rows"] += values.get("vision_method") == "interpolated"

    def summary(self):
        return {"metadata": self.metadata,
                "skipped_reused_cloud_rows": {str(key): count for key, count
                                              in sorted(self.skipped_reused_cloud_rows.items())},
                "sensors": {str(key): value.summary() for key, value in sorted(self.sensors.items())},
                "fusion": {str(key): dict(counts) for key, counts in sorted(self.fusion_counts.items())}}

    def finish(self):
        if self.closed:
            return
        summary = self.summary()
        summary["finished_wall_time"] = datetime.now().astimezone().isoformat()
        self.file.write("\n# SUMMARY_BEGIN\n")
        for sensor_id, count in sorted(self.skipped_reused_cloud_rows.items()):
            self.file.write(f"# 센서 {sensor_id}: 사람/동적 중복 비교 {count}행 제외\n")
        if not self.sensors:
            self.file.write("# 수신한 센서 결과 없음 (/status). 거리 노드와 status_topic을 확인하세요.\n")
        for sensor_id, counts in sorted(self.fusion_counts.items()):
            self.file.write(
                f"# 센서 {sensor_id} 퓨전: 전체 {counts['total_rows']}행, "
                f"유한 거리 {counts['finite_distance_rows']}행, "
                f"비전 보간 {counts['interpolated_vision_rows']}행\n")
        for sensor_id, stats in sorted(self.sensors.items()):
            result = stats.summary()
            count = result["valid_samples"]
            self.file.write(f"# 센서 {sensor_id}: 전체 {stats.total}행, 유효 {count}행, "
                            f"무효 {result['invalid_rows']}행\n")
            if count:
                self.file.write(
                    f"# 평균 오차={result['mean_error_m']*100:.3f}cm, "
                    f"평균 절대오차={result['mae_m']*100:.3f}cm, "
                    f"RMSE={result['rmse_m']*100:.3f}cm, "
                    f"범위={result['min_error_m']*100:.3f}~{result['max_error_m']*100:.3f}cm, "
                    f"±5cm 이내={result['within_5cm_samples']/count*100:.1f}%\n")
            paired = result["huber_same_frame_comparison"]
            if paired["representative"]["valid_samples"]:
                self.file.write(
                    f"# 동일 프레임 Huber 비교 {paired['representative']['valid_samples']}행: "
                    f"대표거리 MAE={paired['representative']['mae_m']*100:.3f}cm, "
                    f"원래 점 최소 MAE={paired['raw_min']['mae_m']*100:.3f}cm, "
                    f"기존 복셀 평균점 MAE={paired['legacy_centroid']['mae_m']*100:.3f}cm\n")
        self.file.write("# SUMMARY_JSON_BEGIN\n")
        json.dump(summary, self.file, ensure_ascii=False, indent=2, allow_nan=False)
        self.file.write("\n# SUMMARY_END\n")
        self.file.flush()
        self.file.close()
        self.closed = True
