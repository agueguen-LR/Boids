from typing import Callable
from scipy.spatial import KDTree
import numpy as np
import numba
import inspect

from boids import config

from boids.profiler import profile


def boids_initialize(count: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Initialize the positions of the boids in a 3D space.

    Args:
      count (int): Amount of Boids to initialize.

    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple containing two numpy arrays:
            - positions: A numpy array of shape (num_boids, 3) representing the
              starting positions of the boids in 3D space.
            - velocities: A numpy array of shape (num_boids, 3) representing the
              initial velocities of the boids in 3D space.
    """
    domain_size = config.boids_state["domain_size"]

    # random positions within the domain size
    positions = np.random.rand(count, 3) * domain_size
    # random velocities within a unit sphere
    velocities = np.random.randn(count, 3)
    velocities /= np.linalg.norm(velocities, axis=1)[:, np.newaxis]

    return positions, velocities


@profile
def boids_update(
    behaviours: list[Callable], positions: np.ndarray, velocities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Update boid positions and velocities according to their behaviours.

    Computes neighbouring boids using a KDTree, determines their visibility
    based on each boid's field of view, and accumulates accelerations from
    the provided behaviour functions.

    Applies acceleration and speed limits before updating positions with
    periodic boundary conditions.

    Args:
        behaviours (list[Callable]): Behaviour functions used to calculate
            boid accelerations.
        positions (np.ndarray): Current boid positions, shape (num_boids, 3).
        velocities (np.ndarray): Current boid velocities, shape (num_boids, 3).

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - Updated positions, shape (num_boids, 3).
            - Updated velocities, shape (num_boids, 3).
    """
    state = config.boids_state
    domain_size = state["domain_size"]
    min_speed = state["min_speed"]
    max_speed = state["max_speed"]
    max_acceleration = state["max_acceleration"]
    vision_range = state["vision_range"]
    vision_angle = state["vision_angle"]

    # nearby is calculated outside of the compute_vision_masks function
    # because kdtree is incompatible with numba's nopython compilation
    nearby = KDTree(positions, boxsize=domain_size).query_ball_point(
        positions, vision_range, workers=1
    )  # periodic boundary from boxsize parameter
    # nearby[i] contains the indices of boids within vision_range of boid i.

    # Convert neighbour lists to flattened representation for numba compatibility
    neighbor_offsets = np.zeros(len(nearby) + 1, dtype=np.int64)
    neighbor_indices = np.concatenate(nearby).astype(np.int64)
    neighbor_offsets[1:] = np.cumsum([len(n) for n in nearby])
    neighbor_visibility = np.zeros_like(neighbor_indices, dtype=bool)
    __compute_vision_mask(
        neighbor_visibility,
        positions,
        velocities,
        neighbor_indices,
        neighbor_offsets,
        vision_angle,
        domain_size,
    )

    accelerations = np.zeros_like(velocities)
    available_args = {
        "positions": positions,
        "velocities": velocities,
        "neighbor_indices": neighbor_indices,
        "neighbor_offsets": neighbor_offsets,
        "neighbor_visibility": neighbor_visibility,
        "domain_size": domain_size,
        "avoidance_weight": state["avoidance_weight"],
        "alignment_weight": state["alignment_weight"],
        "cohesion_weight": state["cohesion_weight"],
        "chase_weight": state["chase_weight"],
        "obstacle_avoidance_weight": state["obstacle_avoidance_weight"],
        "obstacle_avoidance_distance": state["obstacle_avoidance_distance"],
        "obstacle_positions": state["obstacles"]["positions"],
        "obstacle_radii": state["obstacles"]["radii"],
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
def __compute_vision_mask(
    visibility: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
    indices: np.ndarray,
    offsets: np.ndarray,
    vision_angle: float,
    domain_size: float,
):
    """
    Compute the visibility of neighbouring boids based on their field of view.

    Uses relative positions and velocity directions to determine whether
    each neighbour is within the observing boid's vision angle. Accounts
    for periodic boundary conditions and stores results in the provided
    flattened visibility array.

    Computation is parallelized across boids using Numba.

    Args:
        visibility (np.ndarray): Boolean array storing neighbour visibility.
        positions (np.ndarray): Boid positions, shape (num_boids, 3).
        velocities (np.ndarray): Boid velocities, shape (num_boids, 3).
        indices (np.ndarray): Flattened array of neighbour indices.
        offsets (np.ndarray): Neighbour array offsets for each boid.
        vision_angle (float): Field-of-view angle in degrees.
        domain_size (float): Length of the cubic simulation domain.

    Returns:
        None: Results are written directly into visibility.
    """

    num_boids = positions.shape[0]
    angle_threshold = np.cos(np.radians(vision_angle / 2))

    for i in numba.prange(num_boids):
        start = offsets[i]
        end = offsets[i + 1]

        if start == end:
            continue

        direction = velocities[i] / np.linalg.norm(velocities[i])

        for j in range(start, end):
            neighbor = indices[j]

            # Ignore self.
            if neighbor == i:
                continue

            relative = positions[neighbor] - positions[i]
            # Periodic boundaries.
            relative -= domain_size * np.round(relative / domain_size)

            distance = np.linalg.norm(relative)

            if distance == 0:
                continue

            cos_angle = np.dot(relative, direction) / distance
            visibility[j] = cos_angle >= angle_threshold
