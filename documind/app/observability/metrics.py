"""In-process metrics registry (counters + latency histograms).

Exposed at GET /metrics. In production you would swap this for
Prometheus client / OpenTelemetry — the interface stays the same.
"""
import threading
import time
from collections import defaultdict
from contextlib import contextmanager


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, list[float]] = defaultdict(list)

    def incr(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] += value

    def observe(self, name: str, seconds: float) -> None:
        with self._lock:
            self._latencies[name].append(seconds)

    @contextmanager
    def timer(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe(name, time.perf_counter() - start)

    def snapshot(self) -> dict:
        with self._lock:
            latency_summary = {}
            for name, values in self._latencies.items():
                ordered = sorted(values)
                n = len(ordered)
                latency_summary[name] = {
                    "count": n,
                    "avg_ms": round(sum(ordered) / n * 1000, 2),
                    "p50_ms": round(ordered[n // 2] * 1000, 2),
                    "p95_ms": round(ordered[min(n - 1, int(n * 0.95))] * 1000, 2),
                }
            return {"counters": dict(self._counters), "latency": latency_summary}


metrics = MetricsRegistry()
