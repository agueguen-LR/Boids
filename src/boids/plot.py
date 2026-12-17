import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from typing import Callable
import time

from boids import config
from boids.profiler import print_profiles, profile
from boids import entities

__plot_parameters: dict = {}


def __draw_obstacles(ax, obstacles, avoidance_distance=0.0):
    """Draw spherical obstacles and their avoidance regions.

    Each obstacle is represented by a solid sphere. Its avoidance
    region is represented by a surrounding wireframe sphere.

    Args:
        ax (Axes3D): Matplotlib 3D axes used to draw the obstacles.
        obstacles (dict): Dictionary containing obstacle positions
            and radii. Expected keys are:
            - "positions": Array of obstacle center coordinates.
            - "radii": Array of obstacle radii.
        avoidance_distance (float, optional): Additional distance
            around each obstacle defining its avoidance region.
            Defaults to 0.0.

    Returns:
        None
    """
    for i in range(len(obstacles["radii"])):
        x, y, z = obstacles["positions"][i]
        radius = obstacles["radii"][i]

        avoidance_radius = radius + avoidance_distance

        u, v = np.mgrid[
            0 : 2 * np.pi : 30j,
            0 : np.pi : 20j,
        ]

        xs = x + radius * np.cos(u) * np.sin(v)
        ys = y + radius * np.sin(u) * np.sin(v)
        zs = z + radius * np.cos(v)

        ax.plot_surface(
            xs,
            ys,
            zs,
            color="#ef4444",
            alpha=0.65,
            edgecolor="#fecaca",
            linewidth=0.3,
            shade=True,
        )

        # Avoidance zone.
        xs = x + avoidance_radius * np.cos(u) * np.sin(v)
        ys = y + avoidance_radius * np.sin(u) * np.sin(v)
        zs = z + avoidance_radius * np.cos(v)

        ax.plot_wireframe(
            xs,
            ys,
            zs,
            color="#f59e0b",
            alpha=0.45,
            linewidth=0.7,
            rstride=2,
            cstride=2,
        )


def __get_boid_proximity_colors(positions, obstacles, avoidance_distance, domain_size):
    """Calculate boid colors according to their proximity to obstacles.

    Boids are assigned colors based on their minimum distance
    from the surface of the nearest obstacle.

    The color scale represents:
        - Blue: Far away from obstacles.
        - Yellow: Within the avoidance region.
        - Red: Very close to or inside an obstacle.

    Periodic boundary conditions are taken into account when
    calculating distances.

    Args:
        positions (np.ndarray): Array of boid positions with shape
            (num_boids, 3).
        obstacles (dict): Dictionary containing obstacle positions
            and radii.
        avoidance_distance (float): Distance around obstacles
            defining the avoidance region.
        domain_size (float): Length of one side of the cubic
            simulation domain.

    Returns:
        np.ndarray: RGBA color array with shape (num_boids, 4).
    """
    num_boids = len(positions)
    num_obstacles = len(obstacles["radii"])

    if num_obstacles == 0 or avoidance_distance <= 0:
        return np.tile(
            np.array([0.1, 0.65, 1.0, 1.0]),
            (num_boids, 1),
        )

    min_distances = np.full(num_boids, np.inf)

    for i in range(num_boids):
        for j in range(num_obstacles):
            relative = positions[i] - obstacles["positions"][j]

            # Periodic boundaries.
            relative -= domain_size * np.round(relative / domain_size)

            radius = obstacles["radii"][j]

            distance = np.linalg.norm(relative) - radius

            min_distances[i] = min(
                min_distances[i],
                distance,
            )

    # Convert distance into a proximity value:
    # 0 = outside avoidance zone
    # 1 = at or inside obstacle surface
    proximity = 1.0 - np.clip(
        min_distances / avoidance_distance,
        0.0,
        1.0,
    )

    cmap = plt.get_cmap("coolwarm")

    return cmap(proximity)


def __draw_domain(ax, domain_size):
    """Draw the periodic simulation domain as a wireframe cube.

    The simulation domain is represented by a cube whose edges
    correspond to the periodic boundaries of the environment.

    Args:
        ax (Axes3D): Matplotlib 3D axes used to draw the domain.
        domain_size (float): Length of each side of the cubic
            simulation domain.

    Returns:
        None
    """

    corners = np.array(
        [
            [0, 0, 0],
            [domain_size, 0, 0],
            [domain_size, domain_size, 0],
            [0, domain_size, 0],
            [0, 0, domain_size],
            [domain_size, 0, domain_size],
            [domain_size, domain_size, domain_size],
            [0, domain_size, domain_size],
        ]
    )

    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]

    for start, end in edges:
        ax.plot(
            *zip(corners[start], corners[end]),
            color="#64748b",
            alpha=0.5,
            linewidth=0.8,
        )


@profile
def boids_plot_animate(frame):
    """Update the boids simulation visualization for one animation frame.

    This function advances the simulation by calling the registered
    update function and refreshes the positions, colors, velocity
    arrows, and frame counter of the visualization.

    Args:
        frame (int): Current animation frame number.

    Returns:
        None
    """

    # Calculate FPS.
    current_time = time.perf_counter()
    previous_time = __plot_parameters.get("previous_time", current_time)
    delta_time = current_time - previous_time
    if delta_time > 0:
        instantaneous_fps = 1.0 / delta_time
        # Smooth FPS fluctuations using exponential moving average.
        previous_fps = __plot_parameters["fps"]
        __plot_parameters["fps"] = 0.9 * previous_fps + 0.1 * instantaneous_fps
    __plot_parameters["previous_time"] = current_time

    __plot_parameters["update_func"]()

    state = entities.boids_state
    settings = config.boids_settings
    domain_size = settings["domain_size"]
    obstacles = settings["obstacles"]
    prey_positions = state["positions"][: settings["prey_count"]]
    prey_velocities = state["velocities"][: settings["prey_count"]]
    predator_positions = state["positions"][settings["prey_count"] :]
    predator_velocities = state["velocities"][settings["prey_count"] :]
    avoidance_distance = settings["obstacle_avoidance_distance"]

    # Update prey positions.
    __plot_parameters["prey_scatter"]._offsets3d = (
        prey_positions[:, 0],
        prey_positions[:, 1],
        prey_positions[:, 2],
    )

    # Update predator positions.
    __plot_parameters["predator_scatter"]._offsets3d = (
        predator_positions[:, 0],
        predator_positions[:, 1],
        predator_positions[:, 2],
    )

    # Update colors based on obstacle proximity.
    __plot_parameters["colors"] = __get_boid_proximity_colors(
        prey_positions,
        obstacles,
        avoidance_distance,
        domain_size,
    )
    __plot_parameters["prey_scatter"].set_facecolors(__plot_parameters["colors"])

    # Update velocity arrows.
    __plot_parameters["prey_arrows"].remove()

    __plot_parameters["prey_arrows"] = __plot_parameters["ax"].quiver(
        prey_positions[:, 0],
        prey_positions[:, 1],
        prey_positions[:, 2],
        prey_velocities[:, 0],
        prey_velocities[:, 1],
        prey_velocities[:, 2],
        color="#fbbf24",
        length=4,
        normalize=True,
        linewidth=1.2,
        arrow_length_ratio=0.35,
    )

    __plot_parameters["frame_text"].set_text(
        f"Frame: {frame} | FPS: {__plot_parameters['fps']:.1f}"
    )

    if frame % 100 == 0:
        print_profiles()


def boids_plot_initialize(fig=None, ax=None):
    """Initialize the 3D visualization of the boids simulation.

    Creates the Matplotlib figure and configures the 3D axes.
    Draws the simulation domain, obstacles, avoidance regions,
    prey, predators, and initial prey velocity vectors.

    The created figure elements are stored in the global
    __plot_parameters dictionary for subsequent animation updates.

    Args:
        fig: pre-exisiting matplotlib fig, potentially created by app.py
        ax: pre-exisiting matplotlib ax, potentially created by app.py

    Returns:
        None
    """

    state = entities.boids_state
    settings = config.boids_settings
    domain_size = settings["domain_size"]
    obstacles = settings["obstacles"]
    prey_positions = state["positions"][: settings["prey_count"]]
    prey_velocities = state["velocities"][: settings["prey_count"]]
    predator_positions = state["positions"][settings["prey_count"] :]
    predator_velocities = state["velocities"][settings["prey_count"] :]
    avoidance_distance = settings["obstacle_avoidance_distance"]

    # Create figure.
    if fig is None:
        fig = plt.figure(figsize=(13, 10), facecolor="#171923")
    if ax is None:
        ax = fig.add_subplot(111, projection="3d")

    ax.set_facecolor("#171923")

    # Configure the 3D scene.
    ax.set_xlim(0, domain_size)
    ax.set_ylim(0, domain_size)
    ax.set_zlim(0, domain_size)

    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=25, azim=40)

    # Improve axis appearance.
    ax.set_xlabel("X", color="white", labelpad=10)
    ax.set_ylabel("Y", color="white", labelpad=10)
    ax.set_zlabel("Z", color="white", labelpad=10)

    ax.tick_params(colors="white")

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.12, 0.14, 0.20, 1.0))
        axis.pane.set_edgecolor("#64748b")
        axis._axinfo["grid"]["color"] = "#394150"
        axis._axinfo["grid"]["alpha"] = 0.4

    # Draw periodic domain boundaries.
    __draw_domain(ax, domain_size)

    # Draw obstacles and their avoidance zones.
    __draw_obstacles(
        ax,
        obstacles,
        avoidance_distance=avoidance_distance,
    )

    # Initial boid colors based on obstacle proximity.
    __plot_parameters["prey_colors"] = __get_boid_proximity_colors(
        prey_positions,
        obstacles,
        avoidance_distance,
        domain_size,
    )

    # Initial scatter plot.
    __plot_parameters["prey_scatter"] = ax.scatter(
        prey_positions[:, 0],
        prey_positions[:, 1],
        prey_positions[:, 2],
        c=__plot_parameters["prey_colors"],
        s=55,
        edgecolors="white",
        linewidths=0.5,
        alpha=0.95,
        depthshade=False,
    )

    # Initial predator scatter plot.
    __plot_parameters["predator_scatter"] = ax.scatter(
        predator_positions[:, 0],
        predator_positions[:, 1],
        predator_positions[:, 2],
        c="#ef4444",
        s=100,
        marker="^",
        edgecolors="white",
        linewidths=0.8,
        alpha=0.95,
        depthshade=False,
    )

    # Initial velocity arrows.
    __plot_parameters["prey_arrows"] = ax.quiver(
        prey_positions[:, 0],
        prey_positions[:, 1],
        prey_positions[:, 2],
        prey_velocities[:, 0],
        prey_velocities[:, 1],
        prey_velocities[:, 2],
        color="#fbbf24",
        length=4,
        normalize=True,
        linewidth=1.2,
        arrow_length_ratio=0.35,
    )

    # Frame and FPS counter.
    __plot_parameters["fps"] = 0.0
    __plot_parameters["frame_text"] = fig.text(
        0.02,
        0.95,
        "Frame: 0 | FPS: 0.0",
        color="white",
        fontsize=12,
        fontweight="bold",
    )

    ax.set_title(
        "Boids Simulation",
        color="white",
        fontsize=16,
        pad=20,
        fontweight="bold",
    )

    __plot_parameters["fig"] = fig
    __plot_parameters["ax"] = ax


def boids_plot_update(update: Callable):
    """Register the simulation update function.

    The provided function is called at each animation frame to
    advance the boids simulation before updating the visualization.

    Args:
        update (Callable): Function responsible for updating the
            simulation state.

    Returns:
        None
    """
    __plot_parameters["update_func"] = update


def boids_plot_show(export: str | None = None):
    """Create and display the animated boids simulation.

    Creates a Matplotlib FuncAnimation instance using the
    previously initialized figure and registered update function.
    The animation runs for up to 1000 frames with a 30 ms interval
    between frames.

    Args:
        export (str | None): Optional MP4 output filename.

    Returns:
        None
    """
    ani = FuncAnimation(
        __plot_parameters["fig"],
        __animate,
        frames=100,
        interval=10,
        blit=False,
        repeat=False,
    )

    if export:
        ani.save(
            export,
            writer="ffmpeg",
            fps=30,
            dpi=150,
        )

    plt.tight_layout()
    plt.show()
