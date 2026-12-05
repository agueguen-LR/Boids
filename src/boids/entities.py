from typing import Callable
from scipy.spatial import KDTree
import numpy as np
import numba
import inspect

from boids import config


def boids_initialize() -> tuple[np.ndarray, np.ndarray]:
    """
    Initialize the positions of the boids in a 3D space.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing two numpy arrays:
            - positions: A numpy array of shape (num_boids, 3) representing the
              starting positions of the boids in 3D space.
            - velocities: A numpy array of shape (num_boids, 3) representing the
              initial velocities of the boids in 3D space.
    """
    boid_count = config.boids_settings.get("boid_count", 100)
    domain_size = config.boids_settings.get("domain_size", 10.0)

    # random positions within the domain size
    positions = np.random.rand(boid_count, 3) * domain_size
    # random velocities within a unit sphere
    velocities = np.random.randn(boid_count, 3)
    velocities /= np.linalg.norm(velocities, axis=1)[:, np.newaxis]

    return positions, velocities


def boids_update(
    behaviours: list[Callable], positions: np.ndarray, velocities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Update the positions and velocities of the boids based on their behaviors.

    Args:
        behaviors (list[Callable]): A list of behavior functions that define how the boids interact with each other.
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing two numpy arrays:
            - new_positions: A numpy array of shape (num_boids, 3) representing the updated positions of the boids.
            - new_velocities: A numpy array of shape (num_boids, 3) representing the updated velocities of the boids.
    """
    domain_size = config.boids_settings.get("domain_size", 10.0)
    min_speed = config.boids_settings.get("min_speed", 0.1)
    max_speed = config.boids_settings.get("max_speed", 1.0)
    max_acceleration = config.boids_settings.get("max_acceleration", 0.1)
    vision_range = config.boids_settings.get("vision_range", 1.0)
    vision_angle = config.boids_settings.get("vision_angle", 180.0)

    # nearby is calculated outside of the compute_vision_masks function
    # because kdtree is incompatible with numba's nopython compilation
    nearby = KDTree(positions, boxsize=domain_size).query_ball_point(
        positions, vision_range, workers=-1
    )  # periodic boundary from boxsize parameter
    # nearby[i] contains the indices of boids within vision_range of boid i.

    # Convert neighbour lists to flattened representation for numba compatibility
    offsets = np.zeros(len(nearby) + 1, dtype=np.int64)
    indices = np.concatenate(nearby).astype(np.int64)
    offsets[1:] = np.cumsum([len(n) for n in nearby])

    vision_mask = __compute_vision_masks(
        positions, velocities, indices, offsets, vision_angle, domain_size
    )

    accelerations = np.zeros_like(velocities)
    available_args = {
        "positions": positions,
        "velocities": velocities,
        "vision_mask": vision_mask,
        "domain_size": domain_size,
        "avoidance_weight": config.boids_settings["avoidance_weight"],
        "alignment_weight": config.boids_settings["alignment_weight"],
        "cohesion_weight": config.boids_settings["cohesion_weight"],
        "obstacle_avoidance_weight": config.boids_settings["obstacle_avoidance_weight"],
        "obstacle_avoidance_distance": config.boids_settings[
            "obstacle_avoidance_distance"
        ],
        "obstacle_types": config.boids_settings["obstacles"]["types"],
        "obstacle_positions": config.boids_settings["obstacles"]["positions"],
        "obstacle_radii": config.boids_settings["obstacles"]["radii"],
        "obstacle_heights": config.boids_settings["obstacles"]["heights"],
    }
    for behaviour in behaviours:
        signature = inspect.signature(behaviour)

        kwargs = {
            name: available_args[name]
            for name in signature.parameters
            if name in available_args
        }

        accelerations += behaviour(**kwargs)

    # Limit acceleration per boid
    acc_magnitudes = np.linalg.norm(accelerations, axis=1)
    over_accelerators = acc_magnitudes > max_acceleration
    accelerations[over_accelerators] *= (
        max_acceleration / acc_magnitudes[over_accelerators, np.newaxis]
    )

    new_velocities = velocities + accelerations

    # Limit maximum speed per boid
    speeds = np.linalg.norm(new_velocities, axis=1)
    over_speeders = speeds > max_speed
    new_velocities[over_speeders] *= max_speed / speeds[over_speeders, np.newaxis]

    # Enforce minimum speed per boid
    speeds = np.linalg.norm(new_velocities, axis=1)
    under_speeders = speeds < min_speed
    new_velocities[under_speeders] *= min_speed / speeds[under_speeders, np.newaxis]

    # Update positions with periodic boundary conditions
    new_positions = (positions + new_velocities) % domain_size

    return new_positions, new_velocities


@numba.njit(parallel=True, cache=True)
def __compute_vision_masks(
    positions: np.ndarray,
    velocities: np.ndarray,
    indices: np.ndarray,
    offsets: np.ndarray,
    vision_angle: float,
    domain_size: float,
) -> np.ndarray:
    """
    Compute the vision masks for each boid based on their positions and velocities.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        indices (np.ndarray): A flattened numpy array containing the indices of nearby boids for each boid.
        offsets (np.ndarray): A numpy array containing the starting index of each boid's neighbors in the `indices` array.
        vision_angle (float): The vision angle in degrees that defines the field of view for each boid.
        domain_size (float): The size of the 3D domain in which the boids are moving.

    Returns:
        np.ndarray: A boolean numpy array of shape (num_boids, num_boids) where each element indicates whether a boid is within the vision range and angle of another boid.
    """
    num_boids = positions.shape[0]

    vision_mask = np.zeros((num_boids, num_boids), dtype=np.bool_)
    angle_threshold = np.cos(np.radians(vision_angle / 2))

    for i in numba.prange(num_boids):
        # Get this boid's neighbours
        neighbors = indices[offsets[i] : offsets[i + 1]]
        neighbors = neighbors[neighbors != i]

        if len(neighbors) == 0:
            continue

        relative_positions = positions[neighbors] - positions[i]
        # Apply minimum-image convention to get the shortest displacement
        # across periodic boundaries.
        relative_positions -= domain_size * np.round(relative_positions / domain_size)
        direction = velocities[i] / np.linalg.norm(velocities[i])

        distances = np.sqrt(np.sum(relative_positions**2, axis=1))
        cos_angles = (relative_positions @ direction) / distances

        vision_mask[i, neighbors] = cos_angles >= angle_threshold

    return vision_mask
