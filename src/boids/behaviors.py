import numpy as np
import numba

from boids import config


@numba.njit(cache=True)
def boids_behavior_avoid(
    positions: np.ndarray,
    velocities: np.ndarray,
    boid_types: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    domain_size: float,
    avoidance_weight: float,
) -> np.ndarray:
    """
    Calculate avoidance acceleration from visible boids of the same type.

    Args:
        positions: Boid positions, shape (num_boids, 3).
        velocities: Boid velocities, shape (num_boids, 3).
        boid_types: Boid type identifiers, shape (num_boids,).
        neighbor_indices: Flattened neighbour indices.
        neighbor_offsets: Neighbour offsets for each boid.
        neighbor_visibility: Visibility flags corresponding to neighbour_indices.
        domain_size: Length of the cubic simulation domain.
        avoidance_weight: Avoidance acceleration weight.

    Returns:
        Avoidance accelerations, shape (num_boids, 3).
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        for j in range(start, end):
            neighbor = neighbor_indices[j]

            # Only avoid visible members of same type
            if not neighbor_visibility[j] or boid_types[neighbor] != boid_types[i]:
                continue

            relative = positions[neighbor] - positions[i]
            relative -= domain_size * np.round(relative / domain_size)

            distance_sq = np.dot(relative, relative)

            if distance_sq == 0:
                continue

            acceleration[i] -= relative / distance_sq

        magnitude = np.linalg.norm(acceleration[i])
        if magnitude != 0:
            acceleration[i] *= avoidance_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_align(
    positions: np.ndarray,
    velocities: np.ndarray,
    boid_types: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    alignment_weight: float,
) -> np.ndarray:
    """
    Calculate alignment acceleration using visible boids of the same type.

    Args:
        positions: Boid positions, shape (num_boids, 3).
        velocities: Boid velocities, shape (num_boids, 3).
        boid_types: Boid type identifiers, shape (num_boids,).
        neighbor_indices: Flattened neighbour indices.
        neighbor_offsets: Neighbour offsets for each boid.
        neighbor_visibility: Visibility flags corresponding to neighbour_indices.
        alignment_weight: Alignment acceleration weight.

    Returns:
        Alignment accelerations, shape (num_boids, 3).
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        # only prey align
        if boid_types[i] != 0:
            continue

        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        total_velocity = np.zeros(3)
        count = 0

        for j in range(start, end):
            neighbor = neighbor_indices[j]

            # only align with other visible prey
            if not neighbor_visibility[j] or boid_types[neighbor] != 0:
                continue

            total_velocity += velocities[neighbor]
            count += 1

        if count == 0:
            continue

        acceleration[i] = total_velocity / count - velocities[i]

        magnitude = np.linalg.norm(acceleration[i])
        if magnitude != 0:
            acceleration[i] *= alignment_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_cohere(
    positions: np.ndarray,
    velocities: np.ndarray,
    boid_types: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    domain_size: float,
    cohesion_weight: float,
) -> np.ndarray:
    """
    Calculate cohesion acceleration using visible boids of the same type.

    Args:
        positions: Boid positions, shape (num_boids, 3).
        velocities: Boid velocities, shape (num_boids, 3).
        boid_types: Boid type identifiers, shape (num_boids,).
        neighbor_indices: Flattened neighbour indices.
        neighbor_offsets: Neighbour offsets for each boid.
        neighbor_visibility: Visibility flags corresponding to neighbour_indices.
        domain_size: Length of the cubic simulation domain.
        cohesion_weight: Cohesion acceleration weight.

    Returns:
        Cohesion accelerations, shape (num_boids, 3).
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        # only prey cohede
        if boid_types[i] != 0:
            continue

        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        center_of_mass = np.zeros(3)
        count = 0

        for j in range(start, end):
            neighbor = neighbor_indices[j]

            # only cohede with other visible prey
            if not neighbor_visibility[j] or boid_types[neighbor] != 0:
                continue

            relative = positions[neighbor] - positions[i]
            relative -= domain_size * np.round(relative / domain_size)

            center_of_mass += relative
            count += 1

        if count == 0:
            continue

        center_of_mass /= count
        magnitude = np.linalg.norm(center_of_mass)

        if magnitude != 0:
            acceleration[i] = center_of_mass * cohesion_weight / magnitude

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


@numba.njit(cache=True)
def boids_behavior_flee(
    positions: np.ndarray,
    velocities: np.ndarray,
    boid_types: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    domain_size: float,
    danger_radius: float,
    flee_weight: float,
) -> np.ndarray:
    """
    Calculate prey fleeing acceleration from nearby predators.

    Args:
        positions: Boid positions, shape (num_boids, 3).
        velocities: Boid velocities, shape (num_boids, 3).
        boid_types: Boid type identifiers, shape (num_boids,).
        neighbor_indices: Flattened neighbour indices.
        neighbor_offsets: Neighbour offsets for each boid.
        domain_size: Length of the cubic simulation domain.
        danger_radius: Predator detection radius.
        flee_weight: Fleeing acceleration weight.

    Returns:
        Fleeing accelerations, shape (num_boids, 3).
    """
    acceleration = np.zeros_like(velocities)
    danger_radius_sq = danger_radius**2

    for i in numba.prange(len(positions)):
        # Only prey flee.
        if boid_types[i] != 0:
            continue

        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        for j in range(start, end):
            neighbor = neighbor_indices[j]

            # Only consider predators.
            if boid_types[neighbor] != 1:
                continue

            relative = positions[neighbor] - positions[i]
            relative -= domain_size * np.round(relative / domain_size)

            distance_sq = np.dot(relative, relative)

            if distance_sq == 0 or distance_sq > danger_radius_sq:
                continue

            acceleration[i] -= relative / distance_sq

        magnitude = np.linalg.norm(acceleration[i])
        if magnitude != 0:
            acceleration[i] *= flee_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_chase(
    positions: np.ndarray,
    velocities: np.ndarray,
    boid_types: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    domain_size: float,
    chase_weight: float,
) -> np.ndarray:
    """
    Calculate predator acceleration towards the nearest visible prey.

    Args:
        positions: Boid positions, shape (num_boids, 3).
        velocities: Boid velocities, shape (num_boids, 3).
        boid_types: Boid type identifiers (0: prey, 1: predator).
        neighbor_indices: Flattened neighbour indices.
        neighbor_offsets: Neighbour offsets for each boid.
        neighbor_visibility: Visibility flags corresponding to neighbour_indices.
        domain_size: Length of the cubic simulation domain.
        chase_weight: Chase acceleration weight.

    Returns:
        Chase accelerations, shape (num_boids, 3).
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        # Only predators chase.
        if boid_types[i] != 1:
            continue

        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        closest_distance_sq = np.inf
        target_direction = np.zeros(3)

        for j in range(start, end):
            neighbor = neighbor_indices[j]

            # Only consider visible prey.
            if not neighbor_visibility[j] or boid_types[neighbor] != 0:
                continue

            relative = positions[neighbor] - positions[i]
            relative -= domain_size * np.round(relative / domain_size)

            distance_sq = np.dot(relative, relative)

            if distance_sq < closest_distance_sq:
                closest_distance_sq = distance_sq
                target_direction = relative

        magnitude = np.linalg.norm(target_direction)
        if magnitude != 0:
            acceleration[i] = target_direction * chase_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_intercept(
    positions: np.ndarray,
    velocities: np.ndarray,
    boid_types: np.ndarray,
    neighbor_indices: np.ndarray,
    neighbor_offsets: np.ndarray,
    neighbor_visibility: np.ndarray,
    domain_size: float,
    max_speed: float,
    chase_weight: float,
) -> np.ndarray:
    """
    Calculate predator acceleration towards the predicted position
    of the nearest visible prey.

    Args:
        positions: Boid positions, shape (num_boids, 3).
        velocities: Boid velocities, shape (num_boids, 3).
        boid_types: Boid type identifiers (0: prey, 1: predator).
        neighbor_indices: Flattened neighbour indices.
        neighbor_offsets: Neighbour offsets for each boid.
        neighbor_visibility: Visibility flags corresponding to neighbour_indices.
        domain_size: Length of the cubic simulation domain.
        max_speed: Maximum predator speed.
        chase_weight: Chase acceleration weight.

    Returns:
        Interception accelerations, shape (num_boids, 3).
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(positions)):
        # Only predators intercept.
        if boid_types[i] != 1:
            continue

        start = neighbor_offsets[i]
        end = neighbor_offsets[i + 1]

        closest_distance_sq = np.inf
        target = -1
        target_relative = np.zeros(3)

        for j in range(start, end):
            neighbor = neighbor_indices[j]

            # Only consider visible prey.
            if not neighbor_visibility[j] or boid_types[neighbor] != 0:
                continue

            relative = positions[neighbor] - positions[i]
            relative -= domain_size * np.round(relative / domain_size)

            distance_sq = np.dot(relative, relative)

            if distance_sq < closest_distance_sq:
                closest_distance_sq = distance_sq
                target = neighbor
                target_relative = relative

        if target == -1:
            continue

        distance = np.sqrt(closest_distance_sq)
        tau = distance / max_speed

        predicted_position = target_relative + velocities[target] * tau
        predicted_position -= domain_size * np.round(predicted_position / domain_size)

        magnitude = np.linalg.norm(predicted_position)
        if magnitude != 0:
            acceleration[i] = predicted_position * chase_weight / magnitude

    return acceleration


@numba.njit(cache=True)
def boids_behavior_drag(
    velocities: np.ndarray,
    drag_coefficient: float,
) -> np.ndarray:
    """
    Calculate quadratic aerodynamic drag opposing boid velocities.

    Args:
        velocities: Boid velocities, shape (num_boids, 3).
        drag_coefficient: Positive quadratic drag coefficient (γ).

    Returns:
        (num_boids, 3) drag accelerations.
    """
    acceleration = np.zeros_like(velocities)

    for i in numba.prange(len(velocities)):
        speed = np.sqrt(np.sum(velocities[i] ** 2))
        acceleration[i] = -drag_coefficient * speed * velocities[i]

    return acceleration
