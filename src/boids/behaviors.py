import numpy as np
import numba

from boids import config


@numba.njit(cache=True)
def boids_behavior_avoid(
    positions: np.ndarray,
    velocities: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    domain_size: float,
    avoidance_weight: float,
) -> np.ndarray:
    """
    Calculate the acceleration due to avoidance behavior for each boid based on nearby boids.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        vision_mask (np.ndarray): A boolean numpy array of shape (num_boids, num_boids) indicating which boids are within the vision range and angle of each boid.
        domain_size (float): The size of the simulation domain.
        avoidance_weight (float): The weight for the avoidance behavior.

    Returns:
        np.ndarray: A numpy array of shape (num_boids, 3) representing the avoidance acceleration for each boid.
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        visible = neighbor_visibility[start:end]
        neighbors = positions[neighbor_indices[start:end][visible]]

        if len(neighbors) == 0:
            continue

        relative = neighbors - positions[i]
        relative -= domain_size * np.round(relative / domain_size)
        distances_sq = np.sum(relative**2, axis=1)

        acceleration[i] = -np.sum(relative / distances_sq[:, np.newaxis], axis=0)
        magnitude = np.linalg.norm(acceleration[i])
        acceleration[i] *= avoidance_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_align(
    positions: np.ndarray,
    velocities: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    alignment_weight: float,
) -> np.ndarray:
    """
    Calculate the acceleration due to alignment behavior for each boid based on nearby boids.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        vision_mask (np.ndarray): A boolean numpy array of shape (num_boids, num_boids) indicating which boids are within the vision range and angle of each boid.
        alignment_weight (float): The weight for the alignment behavior.

    Returns:
        np.ndarray: A numpy array of shape (num_boids, 3) representing the alignment acceleration for each boid.
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        visible = neighbor_visibility[start:end]
        neighbors = neighbor_indices[start:end][visible]

        if len(neighbors) == 0:
            continue

        average_velocity = np.sum(velocities[neighbors], axis=0) / len(neighbors)
        acceleration[i] = average_velocity - velocities[i]
        magnitude = np.linalg.norm(acceleration[i])
        acceleration[i] *= alignment_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_cohere(
    positions: np.ndarray,
    velocities: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    domain_size: float,
    cohesion_weight: float,
) -> np.ndarray:
    """
    Calculate the acceleration due to cohesion behavior for each boid based on nearby boids.

    Args:
        positions (np.ndarray): A numpy array of shape (num_boids, 3) representing the current positions of the boids.
        velocities (np.ndarray): A numpy array of shape (num_boids, 3) representing the current velocities of the boids.
        vision_mask (np.ndarray): A boolean numpy array of shape (num_boids, num_boids) indicating which boids are within the vision range and angle of each boid.
        domain_size (float): The size of the simulation domain.
        cohesion_weight (float): The weight for the cohesion behavior.

    Returns:
        np.ndarray: A numpy array of shape (num_boids, 3) representing the cohesion acceleration for each boid.
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        visible = neighbor_visibility[start:end]
        neighbors = neighbor_indices[start:end][visible]

        if len(neighbors) == 0:
            continue

        # take periodic boundary conditions into account when
        # calculating the center of mass
        relative = positions[neighbors] - positions[i]
        relative -= domain_size * np.round(relative / domain_size)
        center_of_mass = np.sum(relative, axis=0) / len(relative)
        acceleration[i] = center_of_mass
        magnitude = np.linalg.norm(acceleration[i])
        acceleration[i] *= cohesion_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_avoid_obstacles(
    positions: np.ndarray,
    velocities: np.ndarray,
    obstacle_positions: np.ndarray,
    obstacle_radii: np.ndarray,
    domain_size: float,
    obstacle_avoidance_weight: float,
    obstacle_avoidance_distance: float,
) -> np.ndarray:
    """
    Calculate obstacle avoidance acceleration for each boid.

    Args:
        positions: (num_boids, 3) boid positions.
        velocities: (num_boids, 3) boid velocities.
        obstacle_positions: (num_obstacles, 3) obstacle centers.
        obstacle_radii: (num_obstacles,) obstacle radii.
        domain_size: Periodic cubic domain size.
        obstacle_avoidance_weight: Strength of obstacle avoidance acceleration.
        obstacle_avoidance_distance: Distance at which obstacle avoidance starts.

    Returns:
        (num_boids, 3) avoidance acceleration.
    """
    num_boids = len(positions)
    num_obstacles = len(obstacle_positions)

    acceleration = np.zeros_like(velocities)

    for i in numba.prange(num_boids):
        for j in range(num_obstacles):
            # Minimum-image displacement from obstacle to boid.
            relative = positions[i] - obstacle_positions[j]
            relative -= domain_size * np.round(relative / domain_size)

            radius = obstacle_radii[j]

            distance = np.linalg.norm(relative)
            surface_distance = distance - radius
            if surface_distance < obstacle_avoidance_distance:
                direction = relative / distance

                strength = (
                    obstacle_avoidance_weight
                    * (obstacle_avoidance_distance - surface_distance)
                    / obstacle_avoidance_distance
                )
                acceleration[i] += strength * direction

    return acceleration
