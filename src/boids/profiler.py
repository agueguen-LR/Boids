import time
from functools import wraps
from collections import defaultdict


_profiles = defaultdict(
    lambda: {
        "calls": 0,
        "total": 0.0,
        "min": float("inf"),
        "max": 0.0,
    }
)


def profile(func):
    """Measure and record function execution time."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()

        try:
            return func(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start

            stats = _profiles[func.__qualname__]
            stats["calls"] += 1
            stats["total"] += elapsed
            stats["min"] = min(stats["min"], elapsed)
            stats["max"] = max(stats["max"], elapsed)

    return wrapper


def print_profiles(reset=False):
    """Print accumulated profiling statistics."""

    print(
        f"\n{'Function':<35}"
        f"{'Calls':>10}"
        f"{'Avg (ms)':>12}"
        f"{'Min (ms)':>12}"
        f"{'Max (ms)':>12}"
        f"{'Total (ms)':>14}"
    )

    print("-" * 95)

    for name, stats in sorted(
        _profiles.items(),
        key=lambda item: item[1]["total"],
        reverse=True,
    ):
        calls = stats["calls"]
        total = stats["total"]

        print(
            f"{name:<35}"
            f"{calls:>10}"
            f"{total / calls * 1000:>12.3f}"
            f"{stats['min'] * 1000:>12.3f}"
            f"{stats['max'] * 1000:>12.3f}"
            f"{total * 1000:>14.2f}"
        )

    if reset:
        _profiles.clear()
