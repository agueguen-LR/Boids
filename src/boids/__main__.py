import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import argparse
import sys

from boids import (
    config,
    boids_initialize,
    boids_update,
    boids_behavior_avoid,
    boids_behavior_align,
    boids_behavior_cohere,
    boids_behavior_avoid_obstacles,
)


def main():
    parser = argparse.ArgumentParser(
        prog="boids", description="Launch a boids simulation."
    )
    parser.add_argument("file", nargs="?", help="Path to the settings.json file.")

    args = parser.parse_args()

    if not args.file:
        parser.print_help()
        return

    if not args.file.lower().endswith(".json"):
        print("Error: File must have a .json extension.")
        sys.exit(1)

    try:
        config.load_settings(args.file)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    positions, velocities = boids_initialize()

    settings = config.boids_settings
    domain_size = settings["domain_size"]
    obstacles = settings["obstacles"]
    avoidance_distance = settings["obstacle_avoidance_distance"]

    # Create figure.
    fig = plt.figure(figsize=(13, 10), facecolor="#171923")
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
    draw_domain(ax, domain_size)

    # Draw obstacles and their avoidance zones.
    draw_obstacles(
        ax,
        obstacles,
        avoidance_distance=avoidance_distance,
    )

    # Initial boid colors based on obstacle proximity.
    colors = get_boid_colors(
        positions,
        obstacles,
        avoidance_distance,
        domain_size,
    )

    # Initial scatter plot.
    scatter = ax.scatter(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        c=colors,
        s=55,
        edgecolors="white",
        linewidths=0.5,
        alpha=0.95,
        depthshade=False,
    )

    # Initial velocity arrows.
    arrows = ax.quiver(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        velocities[:, 0],
        velocities[:, 1],
        velocities[:, 2],
        color="#fbbf24",
        length=4,
        normalize=True,
        linewidth=1.2,
        arrow_length_ratio=0.35,
    )

    # Frame counter.
    frame_text = fig.text(
        0.02,
        0.95,
        "Frame: 0",
        color="white",
        fontsize=12,
    )

    ax.set_title(
        "Boids Simulation",
        color="white",
        fontsize=16,
        pad=20,
        fontweight="bold",
    )

    # Animation.
    def animate(frame):
        nonlocal positions, velocities, arrows

        positions, velocities = boids_update(
            [
                boids_behavior_avoid,
                boids_behavior_align,
                boids_behavior_cohere,
                boids_behavior_avoid_obstacles,
            ],
            positions,
            velocities,
        )

        # Update boid positions.
        scatter._offsets3d = (
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
        )

        # Update colors based on obstacle proximity.
        colors = get_boid_colors(
            positions,
            obstacles,
            avoidance_distance,
            domain_size,
        )
        scatter.set_facecolors(colors)

        # Update velocity arrows.
        arrows.remove()

        arrows = ax.quiver(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            velocities[:, 0],
            velocities[:, 1],
            velocities[:, 2],
            color="#fbbf24",
            length=4,
            normalize=True,
            linewidth=1.2,
            arrow_length_ratio=0.35,
        )

        frame_text.set_text(f"Frame: {frame}")

        return scatter, arrows, frame_text

    ani = FuncAnimation(
        fig,
        animate,
        frames=1000,
        interval=30,
        blit=False,
        repeat=False,
    )

    plt.tight_layout()
    plt.show()


def draw_obstacles(ax, obstacles, avoidance_distance=0.0):
    """
    Draw spherical and cylindrical obstacles together with
    their avoidance regions.
    """

    for i in range(len(obstacles["types"])):
        x, y, z = obstacles["positions"][i]
        radius = obstacles["radii"][i]
        obstacle_type = obstacles["types"][i]

        avoidance_radius = radius + avoidance_distance

        if obstacle_type == 0:
            # Sphere.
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

        elif obstacle_type == 1:
            # Vertical cylinder.
            height = obstacles["heights"][i]

            theta = np.linspace(0, 2 * np.pi, 40)
            z_values = np.linspace(
                z - height / 2,
                z + height / 2,
                15,
            )

            theta, z_values = np.meshgrid(theta, z_values)

            xs = x + radius * np.cos(theta)
            ys = y + radius * np.sin(theta)

            ax.plot_surface(
                xs,
                ys,
                z_values,
                color="#ef4444",
                alpha=0.65,
                edgecolor="#fecaca",
                linewidth=0.3,
            )

            # Cylinder caps.
            theta = np.linspace(0, 2 * np.pi, 40)

            circle_x = x + radius * np.cos(theta)
            circle_y = y + radius * np.sin(theta)

            for cap_z in (
                z - height / 2,
                z + height / 2,
            ):
                ax.plot(
                    circle_x,
                    circle_y,
                    np.full_like(theta, cap_z),
                    color="#fecaca",
                    linewidth=1.2,
                )

            # Avoidance region.
            expanded_radius = avoidance_radius
            expanded_height = height + 2 * avoidance_distance

            theta, expanded_z = np.meshgrid(
                np.linspace(0, 2 * np.pi, 40),
                np.linspace(
                    z - expanded_height / 2,
                    z + expanded_height / 2,
                    12,
                ),
            )

            expanded_x = x + expanded_radius * np.cos(theta)
            expanded_y = y + expanded_radius * np.sin(theta)

            ax.plot_wireframe(
                expanded_x,
                expanded_y,
                expanded_z,
                color="#f59e0b",
                alpha=0.45,
                linewidth=0.7,
                rstride=2,
                cstride=2,
            )


def get_boid_colors(positions, obstacles, avoidance_distance, domain_size):
    """
    Color boids according to their distance from the nearest obstacle.

    Blue: Far away.
    Yellow: Within avoidance range.
    Red: Very close to an obstacle.
    """

    import matplotlib.pyplot as plt

    num_boids = len(positions)
    num_obstacles = len(obstacles["types"])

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

            if obstacles["types"][j] == 0:
                # Sphere.
                distance = np.linalg.norm(relative) - radius

            else:
                # Finite vertical cylinder.
                height = obstacles["heights"][j]

                radial_distance = np.sqrt(relative[0] ** 2 + relative[1] ** 2)

                q_radial = radial_distance - radius
                q_vertical = abs(relative[2]) - height / 2

                distance = np.sqrt(
                    max(q_radial, 0.0) ** 2 + max(q_vertical, 0.0) ** 2
                ) + min(max(q_radial, q_vertical), 0.0)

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


def draw_domain(ax, domain_size):
    """Draw the periodic simulation domain as a wireframe cube."""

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


if __name__ == "__main__":
    main()
