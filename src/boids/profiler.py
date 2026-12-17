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
    """Decorator that measures and records function execution times.

    Wraps a function to measure its execution duration using
    ``time.perf_counter()``. Execution statistics are accumulated
    in the global ``_profiles`` dictionary, indexed by the function's
    qualified name.

    Statistics are recorded even if the decorated function raises
    an exception. The original return value and exceptions are
    preserved.

    Recorded metrics include:
        - ``calls``: Total number of function invocations.
        - ``total``: Cumulative execution time in seconds.
        - ``min``: Shortest recorded execution time in seconds.
        - ``max``: Longest recorded execution time in seconds.

    Args:
        func (Callable): Function to profile.

    Returns:
        Callable: Wrapped function with execution profiling.
    """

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
    """Print accumulated function profiling statistics.

    Displays execution statistics for all profiled functions,
    sorted by descending cumulative execution time.

    Reported metrics include:
        - Number of calls.
        - Average execution time in milliseconds.
        - Minimum execution time in milliseconds.
        - Maximum execution time in milliseconds.
        - Total execution time in milliseconds.

    Args:
        reset (bool, optional): Whether to clear all accumulated
            profiling statistics after printing. Defaults to False.

    Returns:
        None
    """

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
