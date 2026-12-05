import numpy as np
import math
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
    "avoidance_weight": (int, float),
    "alignment_weight": (int, float),
    "cohesion_weight": (int, float),
    "obstacle_avoidance_weight": (int, float),
    "obstacle_avoidance_distance": (int, float),
    "obstacles": list,
}


ACCEPTABLE_RANGES = {
    "boid_count": (1, 10000),
    "domain_size": (0.1, 10000.0),
    "initial_velocity": (0.01, 100.0),
    "min_speed": (0.01, 100.0),
    "max_speed": (0.01, 100.0),
    "max_acceleration": (0.01, 100.0),
    "vision_range": (0.1, 10000.0),
    "vision_angle": (0.0, 360.0),
    "avoidance_weight": (0.0, 10.0),
    "alignment_weight": (0.0, 10.0),
    "cohesion_weight": (0.0, 10.0),
    "obstacle_avoidance_weight": (0.0, 10.0),
    "obstacle_avoidance_distance": (0.01, 1000.0),
}


def __validate_settings(settings: dict) -> None:
    """
    Validate boids simulation settings.

    Args:
        settings (dict): A dictionary containing the simulation settings.

    Raises:
        ValueError: If one or more settings are outside
                    acceptable values.
    """

    errors = []

    # Validate numerical ranges
    for key, (minimum, maximum) in ACCEPTABLE_RANGES.items():
        if key not in settings:
            continue

        value = settings[key]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue

        if not math.isfinite(value):
            errors.append(f"{key} must be a finite number.")
            continue

        if not minimum <= value <= maximum:
            errors.append(
                f"{key} must be between {minimum} and {maximum}, got {value}."
            )

    # Validate speed relationships
    if all(k in settings for k in ("min_speed", "max_speed", "initial_velocity")):
        min_speed = settings["min_speed"]
        max_speed = settings["max_speed"]
        initial_velocity = settings["initial_velocity"]

        if min_speed > max_speed:
            errors.append("min_speed cannot be greater than max_speed.")

        else:
            if not min_speed <= initial_velocity <= max_speed:
                errors.append(
                    "initial_velocity must be between min_speed and max_speed."
                )

    # Validate obstacles
    obstacles = settings.get("obstacles", [])

    for i, obstacle in enumerate(obstacles):
        if not isinstance(obstacle, dict):
            errors.append(f"Obstacle {i}: must be a JSON object.")
            continue

        obstacle_type = obstacle.get("type")

        if obstacle_type not in ("sphere", "cylinder"):
            errors.append(f"Obstacle {i}: unsupported type '{obstacle_type}'.")
            continue

        position = obstacle.get("position")
        size = obstacle.get("size")

        if not isinstance(position, list) or len(position) != 3:
            errors.append(f"Obstacle {i}: position must contain 3 coordinates.")
        elif any(not isinstance(v, (int, float)) for v in position):
            errors.append(f"Obstacle {i}: position must contain numbers.")
        elif any(v < 0 or v > settings["domain_size"] for v in position):
            errors.append(f"Obstacle {i}: position must be within the domain.")

        radius = obstacle.get("radius")

        if not isinstance(radius, (int, float)) or radius <= 0:
            errors.append(f"Obstacle {i}: radius must be a positive number.")

        if obstacle_type == "cylinder":
            height = obstacle.get("height")

            if not isinstance(height, (int, float)) or height <= 0:
                errors.append(f"Obstacle {i}: height must be a positive number.")

    if errors:
        raise ValueError("Invalid simulation settings:\n  - " + "\n  - ".join(errors))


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

    # Validate settings
    __validate_settings(settings)

    # Convert json obstacles to arrays for easier handling
    obstacles = settings["obstacles"]
    obstacle_type_mapping = {
        "sphere": 0,
        "cylinder": 1,
    }
    obstacle_types = np.array(
        [obstacle_type_mapping[obstacle["type"]] for obstacle in obstacles],
        dtype=np.int64,
    )
    obstacle_positions = np.array(
        [obstacle["position"] for obstacle in obstacles], dtype=np.float64
    ).reshape(-1, 3)
    obstacle_radii = np.array(
        [obstacle["radius"] for obstacle in obstacles], dtype=np.float64
    )
    obstacle_heights = np.array(
        [obstacle.get("height", 0.0) for obstacle in obstacles], dtype=np.float64
    )
    settings["obstacles"] = {
        "types": obstacle_types,
        "positions": obstacle_positions,
        "radii": obstacle_radii,
        "heights": obstacle_heights,
    }

    boids_settings = settings
