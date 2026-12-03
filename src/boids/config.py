import json
import sys

boids_settings = {}

REQUIRED_SETTINGS = {
    "boid_count": int,
    "domain_size": (int, float),
    "initial_velocity": (int, float),
    "max_speed": (int, float),
    "min_speed": (int, float),
    "max_acceleration": (int, float),
    "vision_range": (int, float),
    "vision_angle": (int, float),
}


def load_settings(file_path: str) -> None:
    """
    Load boid settings from a JSON file.

    Args:
        file_path (str): The path to the JSON file containing the settings.

    Raises:
        ValueError: If the file does not exist, is not valid JSON, or does not contain the required settings.
    """

    global boids_settings

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            settings = json.load(f)
    except FileNotFoundError as e:
        raise ValueError(f"Settings file not found: {file_path}") from e
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON: {e}") from e

    if not isinstance(settings, dict):
        raise ValueError("JSON must contain an object.")

    # Check missing keys
    missing = set(REQUIRED_SETTINGS) - settings.keys()
    if missing:
        raise ValueError(f"Missing settings: {', '.join(sorted(missing))}")

    # Check types
    invalid = []
    for key, expected in REQUIRED_SETTINGS.items():
        value = settings[key]

        if isinstance(value, bool) or not isinstance(value, expected):
            expected_names = (
                expected.__name__
                if isinstance(expected, type)
                else " or ".join(t.__name__ for t in expected)
            )
            invalid.append(
                f"{key}: expected {expected_names}, got {type(value).__name__}"
            )

    if invalid:
        raise ValueError("Invalid settings:\n  - " + "\n  - ".join(invalid))

    boids_settings = settings
