"""Bounded timestamp matching and per-sensor/source cloud comparison gating."""

from bisect import bisect_left


class StampedRangeBuffer:
    def __init__(self, duration_s, max_samples):
        self.duration_ns = int(duration_s * 1_000_000_000)
        self.max_samples = int(max_samples)
        if self.duration_ns <= 0 or self.max_samples < 1:
            raise ValueError("Range history bounds must be positive")
        self.stamps = []
        self.entries = []

    def clear(self):
        self.stamps.clear()
        self.entries.clear()

    def add(self, stamp_ns, entry):
        if stamp_ns <= 0:
            return
        row = bisect_left(self.stamps, stamp_ns)
        if row < len(self.stamps) and self.stamps[row] == stamp_ns:
            self.entries[row] = entry
        else:
            self.stamps.insert(row, stamp_ns)
            self.entries.insert(row, entry)
        cutoff = self.stamps[-1] - self.duration_ns
        remove = max(bisect_left(self.stamps, cutoff), len(self.stamps) - self.max_samples)
        if remove > 0:
            del self.stamps[:remove]
            del self.entries[:remove]

    def nearest(self, target_ns):
        if not self.stamps:
            return None
        row = bisect_left(self.stamps, target_ns)
        choices = [i for i in (row - 1, row) if 0 <= i < len(self.stamps)]
        # An equally close earlier sample wins; never rank by measured distance.
        selected = min(choices, key=lambda i: (abs(self.stamps[i] - target_ns), self.stamps[i]))
        return self.entries[selected]


class CloudComparisonGate:
    """One successful comparison per timestamp, with retries after missing input."""

    def __init__(self):
        self.completed = {}
        self.attempts = {}

    def is_new(self, sensor_index, source, stamp_ns, status):
        key = (sensor_index, source)
        if stamp_ns <= self.completed.get(key, 0):
            return False
        if status == "valid":
            self.completed[key] = stamp_ns
            self.attempts.pop(key, None)
            return True
        attempt = (stamp_ns, status)
        if self.attempts.get(key) == attempt:
            return False
        self.attempts[key] = attempt
        return True
