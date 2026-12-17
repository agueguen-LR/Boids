from typing import Callable
from scipy.spatial import KDTree
import numpy as np
import numba
import inspect

from boids import config
from boids.profiler import profile

boids_state = {}


def boids_initialize():
    """Initialize boid positions, velocities, accelerations, and types.

    Randomly distributes prey and predators within the 3D simulation
    domain and assigns each boid a random unit velocity vector.

    Updates the global ``boids_state`` dictionary with:
        - ``positions``: Boid positions, shape (num_boids, 3).
        - ``velocities``: Unit velocity vectors, shape (num_boids, 3).
        - ``accelerations``: Zero-initialized accelerations,
          shape (num_boids, 3).
        - ``types``: Boid type identifiers (0 for prey, 1 for
          predators), shape (num_boids,).

    Returns:
        None
    """
    global boids_state
    settings = config.boids_settings
    domain_size = settings["domain_size"]
    count = settings["prey_count"] + settings["predator_count"]

    # random positions within the domain size
    boids_state["positions"] = np.random.rand(count, 3) * domain_size
    # random velocities within a unit sphere
    velocities = np.random.randn(count, 3)
    velocities /= np.linalg.norm(velocities, axis=1)[:, np.newaxis]
    boids_state["velocities"] = velocities

    boids_state["accelerations"] = np.zeros_like(velocities)

    boids_state["types"] = np.concatenate(
        (
            np.zeros(settings["prey_count"], dtype=np.int8),
            np.ones(settings["predator_count"], dtype=np.int8),
        )
    )


def boids_register_behaviors(behaviors: list[Callable]):
    """Register the behavior functions used by the boids simulation.

    Args:
        behaviors (list[Callable]): Behavior functions applied
            during each simulation update.

    Returns:
        None
    """
    global boids_state
    boids_state["behaviors"] = behaviors


@profile
def boids_update():
    """
    Update boid positions and velocities according to their behaviours.

    Computes neighbouring boids using a KDTree, determines their visibility
    based on each boid's field of view, and accumulates accelerations from
    the provided behaviour functions.

    Applies acceleration and speed limits before updating positions with
    periodic boundary conditions.
    """
    global boids_state
    positions = boids_state["positions"]
    velocities = boids_state["velocities"]
    accelerations = boids_state["accelerations"]

    settings = config.boids_settings
    domain_size = settings["domain_size"]
    time_step = settings["time_step"]
    min_speed = settings["min_speed"]
    max_speed = settings["max_speed"]
    max_acceleration = settings["max_acceleration"]
    vision_range = settings["vision_range"]
    vision_angle = settings["vision_angle"]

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

    accelerations[:, :] = 0.0
    available_args = {
        "positions": positions,
        "velocities": velocities,
        "boid_types": boids_state["types"],
        "neighbor_indices": neighbor_indices,
        "neighbor_offsets": neighbor_offsets,
        "neighbor_visibility": neighbor_visibility,
        "domain_size": domain_size,
        "max_speed": max_speed,
        "drag_coefficient": settings["drag_coefficient"],
        "avoidance_weight": settings["avoidance_weight"],
        "alignment_weight": settings["alignment_weight"],
        "cohesion_weight": settings["cohesion_weight"],
        "chase_weight": settings["chase_weight"],
        "flee_weight": settings["chase_weight"],
        "danger_radius": settings["danger_radius"],
        "obstacle_avoidance_weight": settings["obstacle_avoidance_weight"],
        "obstacle_avoidance_distance": settings["obstacle_avoidance_distance"],
        "obstacle_positions": settings["obstacles"]["positions"],
        "obstacle_radii": settings["obstacles"]["radii"],
    }
    for behavior in boids_state["behaviors"]:
        signature = inspect.signature(behavior)

        kwargs = {
            name: available_args[name]
            for name in signature.parameters
            if name in available_args
        }

        accelerations += behavior(**kwargs)

    # Limit acceleration per boid
    acc_magnitudes = np.linalg.norm(accelerations, axis=1)
    over_accelerators = acc_magnitudes > max_acceleration
    accelerations[over_accelerators] *= (
        max_acceleration / acc_magnitudes[over_accelerators, np.newaxis]
    )

    velocities = velocities + time_step * (1 / settings["mass"]) * accelerations

    # Limit maximum speed per boid
    speeds = np.linalg.norm(velocities, axis=1)
    over_speeders = speeds > max_speed
    velocities[over_speeders] *= max_speed / speeds[over_speeders, np.newaxis]
    # Enforce minimum speed per boid
    under_speeders = speeds < min_speed
    velocities[under_speeders] *= min_speed / speeds[under_speeders, np.newaxis]

    # Update positions with periodic boundary conditions
    positions = (positions + time_step * velocities) % domain_size

    boids_state["accelerations"] = accelerations
    boids_state["velocities"] = velocities
    boids_state["positions"] = positions


@numba.njit(cache=True)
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
