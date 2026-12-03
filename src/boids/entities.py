from typing import Callable

from scipy.spatial import KDTree
import numpy as np

from boids import config


def initialize_boids() -> tuple[np.ndarray, np.ndarray]:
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


def update_boids(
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
    min_speed = config.boids_settings.get("min_speed", 0.1)
    max_speed = config.boids_settings.get("max_speed", 1.0)
    max_acceleration = config.boids_settings.get("max_acceleration", 0.1)

    accelerations = np.zeros_like(velocities)
    for behaviour in behaviours:
        accelerations += behaviour(positions, velocities)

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

    new_positions = positions + new_velocities
    print(new_velocities)

    return new_positions, new_velocities
