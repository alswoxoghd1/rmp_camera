"""Bounded, distance-only rejection of brief outward jumps. No map edits."""
from dataclasses import dataclass
import math


@dataclass
class TargetCandidate:
    source: str
    hit: object
    stamp: float  # Cloud observation stamp, or static query generation stamp.


class DistanceJumpGuard:
    """Delay outward jumps; never publish a held value as a new measurement.

    Static query generations are distinct results, NOT proof of surface freshness.
    Upstream validity checks remain responsible for source/TF freshness.
    """
    def __init__(self, jump_m=.10, wait_s=.8, forget_s=1., tf_gap_s=.2,
                 motion_enabled=True, motion_max_gap_s=.4, motion_max_speed_mps=1.5,
                 motion_tolerance_m=.05):
        if (not all(math.isfinite(x) and x > 0 for x in (jump_m, wait_s, forget_s))
                or not math.isfinite(tf_gap_s) or tf_gap_s < 0
                or not all(math.isfinite(x) and x > 0 for x in
                           (motion_max_gap_s, motion_max_speed_mps, motion_tolerance_m))):
            raise ValueError('Invalid distance jump guard settings')
        self.jump_m, self.wait_s, self.forget_s = jump_m, wait_s, forget_s
        self.tf_gap_s = tf_gap_s
        self.motion_enabled = motion_enabled
        self.motion_max_gap_s = motion_max_gap_s
        self.motion_max_speed_mps = motion_max_speed_mps
        self.motion_tolerance_m = motion_tolerance_m
        self.clear()

    def clear(self):
        self.reference = None
        self.last_new_at = None
        self.last_clock = None
        self.seen = {}
        self.motion_points = []
        self.motion_received_at = None
        self.motion_blocked = False
        self._clear_pending()

    def _motion_anchor(self, candidate, now):
        # A static query is not a fresh surface observation. Do not use it to
        # establish motion, and never extrapolate a published distance.
        self.motion_points = ([candidate] if self.motion_enabled and
            candidate.source in ('dynamic', 'human') and
            -.05 <= now-candidate.stamp <= .25 else [])
        self.motion_received_at = now
        self.motion_blocked = False

    def _motion_evidence(self, candidate, new, now, tf_unavailable):
        report = dict(status='collecting', samples=len(self.motion_points),
                      speed_mps=None, residual_m=None)
        def stop(status, block=False):
            self.motion_blocked |= block
            report.update(status=status, samples=len(self.motion_points))
            return report
        if not self.motion_enabled:
            return stop('disabled')
        if candidate is None:
            if (tf_unavailable and self.tf_gap_since is not None and
                    now-self.tf_gap_since <= self.tf_gap_s+1e-9):
                return stop('tf_pause')
            return stop('missing_observation', True)
        if self.motion_blocked:
            return stop('discontinuous')
        if not new:
            return stop('reused_observation')
        if not self.motion_points or candidate.source != self.motion_points[-1].source:
            return stop('no_same_source_anchor', True)
        if not -.05 <= now-candidate.stamp <= .25:
            return stop('stale_observation', True)
        previous = self.motion_points[-1]
        dt = candidate.stamp-previous.stamp
        if not 0 < dt <= self.motion_max_gap_s+1e-9 or now-self.motion_received_at > self.motion_max_gap_s+1e-9:
            return stop('observation_gap', True)
        delta = candidate.hit.distance_m-previous.hit.distance_m
        if delta < .01-1e-9:
            return stop('not_moving_outward', True)
        report['speed_mps'] = delta/dt
        if delta/dt > self.motion_max_speed_mps+1e-9:
            return stop('speed_limit', True)
        self.motion_points.append(candidate)
        self.motion_received_at = now
        report['samples'] = len(self.motion_points)
        if len(self.motion_points) < 3:
            return report
        first, middle, last = self.motion_points
        speed = (middle.hit.distance_m-first.hit.distance_m)/(middle.stamp-first.stamp)
        residual = abs(last.hit.distance_m-(middle.hit.distance_m+speed*(last.stamp-middle.stamp)))
        report['residual_m'] = residual
        if residual > self.motion_tolerance_m+1e-9:
            return stop('inconsistent_motion', True)
        if last.stamp-first.stamp < .1-1e-9:
            return stop('short_observation_span', True)
        return stop('ready')

    def _clear_pending(self):
        self.pending_since = None
        self.pending_distance = None
        self._reset_confirmations()

    def _reset_confirmations(self):
        self.confirmations = 0
        self.confirm_stamp = None
        self.confirm_source = None
        self.pending_last_new_at = None
        self.tf_gap_since = None

    def select(self, candidate, now, *, tf_unavailable=False):
        if self.last_clock is not None and now < self.last_clock:
            self.clear()
        self.last_clock = now
        if candidate is not None and not (math.isfinite(candidate.hit.distance_m)
                and candidate.hit.distance_m >= 0 and math.isfinite(candidate.stamp)):
            candidate = None
        new = candidate is not None and candidate.stamp > self.seen.get(candidate.source, -math.inf)
        if new:
            self.seen[candidate.source] = candidate.stamp
        reference = self.reference
        gap_status, gap_elapsed = 'none', 0.
        motion = dict(status='not_pending', samples=0, speed_mps=None, residual_m=None)

        def result(chosen, status):
            return chosen, dict(status=status, reference_distance_m=reference,
                pending_distance_m=self.pending_distance,
                pending_elapsed_s=0. if self.pending_since is None else max(0., now-self.pending_since),
                confirmations=self.confirmations, observation_is_new=bool(new),
                tf_gap_status=gap_status, tf_gap_elapsed_s=gap_elapsed,
                motion_status=motion['status'], motion_samples=motion['samples'],
                motion_speed_mps=motion['speed_mps'], motion_residual_m=motion['residual_m'])

        def accept(status):
            self.reference = candidate.hit.distance_m
            if new:
                self.last_new_at = now
            if new or status == 'target_far_confirmed':
                self._motion_anchor(candidate, now)
            self._clear_pending()
            return result(candidate, status)

        # Missing observations do not leave an indefinite position/distance lock.
        if (self.pending_since is None and self.last_new_at is not None
                and now-self.last_new_at >= self.forget_s-1e-9):
            self.reference = reference = None
            self.last_new_at = None
            self.motion_points = []
        if self.reference is None:
            return accept('target_acquired') if new else result(None, 'target_unavailable')

        if candidate is not None and candidate.hit.distance_m-self.reference < self.jump_m-1e-9:
            return accept('target_distance_accepted')

        if self.pending_since is None:
            if candidate is None:
                return result(None, 'target_unavailable')
            self.pending_since = now
            self.pending_distance = candidate.hit.distance_m

        # Only an explicitly identified TF outage can pause confirmation. Its
        # duration includes cached results after TF returns, until a new matching
        # observation arrives. Neither the outage nor recovery extends the deadline.
        if candidate is None:
            if tf_unavailable and self.tf_gap_s > 0 and self.confirmations:
                if self.tf_gap_since is None:
                    self.tf_gap_since = now
                gap_elapsed = max(0., now-self.tf_gap_since)
                gap_status = 'preserved'
                if gap_elapsed > self.tf_gap_s+1e-9:
                    self._reset_confirmations()
                    gap_status = 'expired'
            else:
                gap_status = 'reset_non_tf' if self.tf_gap_since is not None else 'none'
                self._reset_confirmations()
        else:
            if self.tf_gap_since is not None:
                gap_elapsed = max(0., now-self.tf_gap_since)
                if gap_elapsed > self.tf_gap_s+1e-9:
                    self._reset_confirmations()
                    gap_status = 'expired'
                elif abs(candidate.hit.distance_m-self.pending_distance) >= self.jump_m:
                    self._reset_confirmations()
                    gap_status = 'candidate_changed'
                elif new and candidate.stamp > self.confirm_stamp:
                    self.tf_gap_since = None
                    gap_status = 'recovered'
                else:
                    gap_status = 'waiting_new_observation'
            if abs(candidate.hit.distance_m-self.pending_distance) >= self.jump_m:
                self.pending_distance = candidate.hit.distance_m
                self._reset_confirmations()
        if new and (self.confirm_stamp is None or candidate.stamp > self.confirm_stamp):
            self.confirmations += 1
            self.confirm_stamp = candidate.stamp
            self.confirm_source = candidate.source
            self.pending_last_new_at = now

        if gap_status == 'expired':
            self.motion_blocked = True
        motion = self._motion_evidence(candidate, new, now, tf_unavailable)
        if motion['status'] == 'ready' and self.tf_gap_since is None:
            return accept('target_motion_confirmed')

        if now-self.pending_since >= self.wait_s-1e-9:
            if candidate is not None and self.confirmations >= 2 and self.tf_gap_since is None:
                # This may be a cached final candidate, but confirmation required
                # distinct results. The old reference is released at this deadline.
                self.reference = candidate.hit.distance_m
                self.last_new_at = self.pending_last_new_at
                return accept('target_far_confirmed')
            report = result(None, 'target_confirmation_insufficient')
            self.reference = None
            self.last_new_at = None
            self.motion_points = []
            self._clear_pending()
            return report
        return result(None, 'target_jump_pending')
