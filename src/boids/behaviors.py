import numpy as np
import numba

from boids import config


domain_size = config.boids_settings.get("domain_size", 10.0)


@numba.njit(cache=True)
def boids_behavior_avoid(
    positions: np.ndarray,
    velocities: np.ndarray,
    vision_mask: np.ndarray,
    params: tuple[float, float, float, float],
) -> np.ndarray:
    """
    Calculate the acceleration due to avoidance behavior for each boid based on nearby boids.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        vision_mask (np.ndarray): A boolean numpy array of shape (num_boids, num_boids) indicating which boids are within the vision range and angle of each boid.
        params (tuple): A tuple containing parameters for behaviors depend on, including domain size as index 0 and avoidance coefficient as index 1.

    Returns:
        np.ndarray: A numpy array of shape (num_boids, 3) representing the avoidance acceleration for each boid.
    """
    domain_size = params[0]
    coefficient = params[1]
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        neighbors = positions[vision_mask[i]]
        if len(neighbors) == 0:
            continue

        relative = neighbors - positions[i]
        # Apply minimum-image convention for periodic boundaries
        relative -= domain_size * np.round(relative / domain_size)
        distances_sq = np.sum(relative**2, axis=1)

        acceleration[i] = -np.sum(relative / distances_sq[:, np.newaxis], axis=0)
        magnitude = np.linalg.norm(acceleration[i])
        acceleration[i] *= coefficient / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_align(
    positions: np.ndarray,
    velocities: np.ndarray,
    vision_mask: np.ndarray,
    params: tuple[float, float, float, float],
) -> np.ndarray:
    """
    Calculate the acceleration due to alignment behavior for each boid based on nearby boids.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        vision_mask (np.ndarray): A boolean numpy array of shape (num_boids, num_boids) indicating which boids are within the vision range and angle of each boid.
        params (tuple): A tuple containing parameters for behaviors depend on, including alignment coefficient as index 2.

    Returns:
        np.ndarray: A numpy array of shape (num_boids, 3) representing the alignment acceleration for each boid.
    """
    coefficient = params[2]
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        neighbors = velocities[vision_mask[i]]
        if len(neighbors) == 0:
            continue

        average_velocity = np.sum(neighbors, axis=0) / len(neighbors)
        acceleration[i] = average_velocity - velocities[i]
        magnitude = np.linalg.norm(acceleration[i])
        acceleration[i] *= coefficient / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_cohere(
    positions: np.ndarray,
    velocities: np.ndarray,
    vision_mask: np.ndarray,
    params: tuple[float, float, float, float],
) -> np.ndarray:
    """
    Calculate the acceleration due to cohesion behavior for each boid based on nearby boids.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        vision_mask (np.ndarray): A boolean numpy array of shape (num_boids, num_boids) indicating which boids are within the vision range and angle of each boid.
        params (tuple): A tuple containing parameters for behaviors depend on, including cohesion coefficient as index 3.

    Returns:
        np.ndarray: A numpy array of shape (num_boids, 3) representing the cohesion acceleration for each boid.
    """
    coefficient = params[3]
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        neighbors = positions[vision_mask[i]]
        if len(neighbors) == 0:
            continue

        center_of_mass = np.sum(neighbors, axis=0) / len(neighbors)
        acceleration[i] = center_of_mass - positions[i]
        magnitude = np.linalg.norm(acceleration[i])
        acceleration[i] *= coefficient / magnitude

    return acceleration
