"""Resample accepted vision measurements on a delayed link-distance timeline."""

from bisect import bisect_left
from dataclasses import dataclass
import math

from rmp_camera.proximity_time_sync_core import StampedRangeBuffer


@dataclass(frozen=True)
class VisionObservation:
    source: str
    distance: float
    bearing_deg: float
    endpoint: tuple

    @classmethod
    def from_hit(cls, source, hit, pose):
        ray = hit.endpoint - pose["position"]
        distance = float(hit.distance_m)
        if not math.isfinite(distance) or distance <= 0:
            return None
        cosine = float(ray @ pose["forward"]) / distance
        angle = math.degrees(math.acos(max(-1., min(1., cosine))))
        return cls(source, distance, angle, tuple(hit.endpoint))


@dataclass(frozen=True)
class AlignedVision:
    method: str = "unavailable"
    source: str = ""
    distance: float = math.nan
    bearing_deg: float = math.nan
    before_ns: int = 0
    after_ns: int = 0


class VisionHistory(StampedRangeBuffer):
    def sample(self, frame_ns, tolerance_ns, max_span_ns, max_step_m):
        row = bisect_left(self.stamps, frame_ns)
        adjacent = [i for i in (row - 1, row) if 0 <= i < len(self.stamps)]
        if not adjacent:
            return AlignedVision()
        nearest = min(adjacent, key=lambda i: abs(self.stamps[i] - frame_ns))
        if abs(self.stamps[nearest] - frame_ns) <= tolerance_ns:
            point = self.entries[nearest]
            stamp = self.stamps[nearest]
            return AlignedVision("observed", point.source, point.distance, point.bearing_deg,
                                 stamp, stamp)
        if len(adjacent) == 2:
            left, right = self.entries[row-1:row+1]
            start, end = self.stamps[row-1:row+1]
            if (end - start <= max_span_ns and left.source == right.source
                    and math.dist(left.endpoint, right.endpoint) <= max_step_m
                    and abs(left.distance - right.distance) <= max_step_m):
                f = (frame_ns - start) / (end - start)
                return AlignedVision("interpolated", left.source,
                                     left.distance + f * (right.distance - left.distance),
                                     left.bearing_deg + f * (right.bearing_deg - left.bearing_deg),
                                     start, end)
        return AlignedVision()


def vision_fraction(bearing_deg, angle_scale_deg):
    # w_proximity = 1, w_vision = 0.25 * 2**((bearing / scale)**2).
    # Inverse odds avoid overflow at large angles.
    ratio = min(40., abs(bearing_deg / angle_scale_deg))
    return 1. / (1. + 4. * 2. ** (-(ratio * ratio)))


@dataclass(frozen=True)
class CausalFusionConfig:
    """Configuration for zero-delay multi-rate causal vision/proximity fusion."""

    angle_scale_deg: float = 15.0
    proximity_half_fov_deg: float = 90.0
    proximity_saturation_m: float = 0.95
    max_vision_age_s: float = 0.45
    max_proximity_age_s: float = 0.25
    mismatch_gate_m: float = 0.15
    static_vision_weight_scale: float = 0.5
    process_noise_var_per_s: float = 0.25
    sigma_proximity_m: float = 0.015
    sigma_vision_m: float = 0.035
    max_coast_s: float = 0.25
    use_kalman_smoothing: bool = True

    def __post_init__(self):
        positives = (
            self.angle_scale_deg,
            self.proximity_saturation_m,
            self.max_vision_age_s,
            self.max_proximity_age_s,
            self.mismatch_gate_m,
            self.sigma_proximity_m,
            self.sigma_vision_m,
            self.max_coast_s,
        )
        if any(not math.isfinite(v) or v <= 0.0 for v in positives):
            raise ValueError("CausalFusionConfig positive bounds must be finite and > 0")
        if not (math.isfinite(self.proximity_half_fov_deg) and 0.0 < self.proximity_half_fov_deg <= 90.0):
            raise ValueError("proximity_half_fov_deg must be in (0, 90]")
        if not (math.isfinite(self.static_vision_weight_scale) and self.static_vision_weight_scale >= 0.0):
            raise ValueError("static_vision_weight_scale must be finite and non-negative")
        if not (math.isfinite(self.process_noise_var_per_s) and self.process_noise_var_per_s >= 0.0):
            raise ValueError("process_noise_var_per_s must be finite and non-negative")


@dataclass(frozen=True)
class CausalFusionResult:
    """Output of one causal fusion update at the current link tick."""

    status: str
    vision_method: str
    vision_source: str
    fused_distance_m: float
    raw_fused_distance_m: float
    vision_distance_m: float
    proximity_distance_m: float
    bearing_deg: float
    vision_fraction: float
    vision_stamp_ns: int
    prox_stamp_ns: int


class CausalLinkFusion:
    """Zero-delay asynchronous multi-rate fusion for one robot-link ToF/capacitive sensor."""

    _FUTURE_TOLERANCE_S = 0.05

    def __init__(self, config: CausalFusionConfig | None = None):
        self.config = config if config is not None else CausalFusionConfig()
        self.x: float | None = None
        self.p: float | None = None
        self.last_tick_ns: int | None = None
        self.last_update_ns: int | None = None

    def reset(self):
        self.x = None
        self.p = None
        self.last_tick_ns = None
        self.last_update_ns = None

    def update(
        self,
        tick_ns: int,
        vision_obs: VisionObservation | None,
        vision_stamp_ns: int,
        prox_distance_m: float,
        prox_stamp_ns: int,
        prox_valid: bool,
    ) -> CausalFusionResult:
        cfg = self.config
        if self.last_tick_ns is not None and tick_ns < self.last_tick_ns:
            self.reset()
        self.last_tick_ns = int(tick_ns)

        if self.x is not None and self.last_update_ns is not None:
            coast_s = (tick_ns - self.last_update_ns) * 1e-9
            if coast_s > cfg.max_coast_s:
                self.x = None
                self.p = None
                self.last_update_ns = None

        vis_age_s = (tick_ns - vision_stamp_ns) * 1e-9 if vision_stamp_ns > 0 else math.inf
        vis_ok = (
            vision_obs is not None
            and math.isfinite(vision_obs.distance)
            and vision_obs.distance > 0.0
            and math.isfinite(vision_obs.bearing_deg)
            and -self._FUTURE_TOLERANCE_S <= vis_age_s <= cfg.max_vision_age_s
        )

        prox_age_s = (tick_ns - prox_stamp_ns) * 1e-9 if prox_stamp_ns > 0 else math.inf
        prox_fresh = (
            prox_valid
            and math.isfinite(prox_distance_m)
            and prox_distance_m > 0.0
            and -self._FUTURE_TOLERANCE_S <= prox_age_s <= cfg.max_proximity_age_s
        )
        prox_saturated = prox_fresh and prox_distance_m >= cfg.proximity_saturation_m
        prox_ok = prox_fresh and not prox_saturated

        vis_method = "observed" if vis_ok else "unavailable"
        vis_source = vision_obs.source if vis_ok else ""
        vis_dist = float(vision_obs.distance) if vis_ok else math.nan
        bearing = float(vision_obs.bearing_deg) if vis_ok else math.nan
        out_vis_stamp = int(vision_stamp_ns) if vis_ok else 0
        out_prox_dist = float(prox_distance_m) if (prox_fresh and math.isfinite(prox_distance_m)) else math.nan
        out_prox_stamp = int(prox_stamp_ns) if prox_stamp_ns > 0 else 0

        z = math.nan
        frac = math.nan
        r_meas = math.nan
        status = "unavailable"

        if vis_ok and (bearing > cfg.proximity_half_fov_deg or not prox_ok):
            z = vis_dist
            frac = 1.0
            r_meas = cfg.sigma_vision_m * cfg.sigma_vision_m
            status = (
                "vision_only_outside_fov"
                if bearing > cfg.proximity_half_fov_deg
                else "vision_only"
            )
        elif prox_ok and not vis_ok:
            z = float(prox_distance_m)
            frac = 0.0
            r_meas = cfg.sigma_proximity_m * cfg.sigma_proximity_m
            status = "proximity_only"
        elif vis_ok and prox_ok:
            if vis_dist - float(prox_distance_m) > cfg.mismatch_gate_m:
                # Vision likely jumped onto a distant torso/background while the
                # proximity sensor detects a close obstacle; prefer safety.
                z = float(prox_distance_m)
                frac = 0.0
                r_meas = cfg.sigma_proximity_m * cfg.sigma_proximity_m
                status = "proximity_safety_override"
            else:
                frac = vision_fraction(bearing, cfg.angle_scale_deg)
                if vis_source == "static" and cfg.static_vision_weight_scale != 1.0:
                    if 0.0 < frac < 1.0:
                        odds = (frac / (1.0 - frac)) * cfg.static_vision_weight_scale
                        frac = odds / (1.0 + odds)
                    elif cfg.static_vision_weight_scale == 0.0:
                        frac = 0.0
                z = frac * vis_dist + (1.0 - frac) * float(prox_distance_m)
                r_meas = (
                    (frac * cfg.sigma_vision_m) ** 2
                    + ((1.0 - frac) * cfg.sigma_proximity_m) ** 2
                )
                status = "fused"
        elif prox_saturated:
            status = "no_obstacle_in_range"

        fused = math.nan
        if math.isfinite(z):
            if cfg.use_kalman_smoothing:
                if self.x is None or self.p is None or self.last_update_ns is None:
                    self.x = z
                    self.p = r_meas
                elif z < self.x - cfg.mismatch_gate_m:
                    # Never lag behind a sudden close obstacle.
                    self.x = z
                    self.p = r_meas
                else:
                    dt = max(0.0, (tick_ns - self.last_update_ns) * 1e-9)
                    p_pred = self.p + cfg.process_noise_var_per_s * dt
                    denom = p_pred + r_meas
                    k = p_pred / denom if denom > 0.0 else 1.0
                    self.x = self.x + k * (z - self.x)
                    self.p = (1.0 - k) * p_pred
                self.last_update_ns = int(tick_ns)
                fused = float(self.x)
            else:
                self.x = z
                self.p = r_meas
                self.last_update_ns = int(tick_ns)
                fused = z

        return CausalFusionResult(
            status=status,
            vision_method=vis_method,
            vision_source=vis_source,
            fused_distance_m=fused,
            raw_fused_distance_m=z,
            vision_distance_m=vis_dist,
            proximity_distance_m=out_prox_dist,
            bearing_deg=bearing,
            vision_fraction=frac,
            vision_stamp_ns=out_vis_stamp,
            prox_stamp_ns=out_prox_stamp,
        )
