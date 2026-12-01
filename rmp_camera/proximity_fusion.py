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
