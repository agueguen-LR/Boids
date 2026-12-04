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

    # Create figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    draw_obstacles(ax, config.boids_settings["obstacles"])

    ax.set_title("Boids Simulation")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    domain_size = config.boids_settings["domain_size"]
    ax.set_xlim(0, domain_size)
    ax.set_ylim(0, domain_size)
    ax.set_zlim(0, domain_size)

    # Set fixed viewing limits based on initial positions
    margin = 5

    for axis, values in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], positions.T):
        axis(values.min() - margin, values.max() + margin)

    # Initial scatter plot
    scatter = ax.scatter(
        positions[:, 0], positions[:, 1], positions[:, 2], color="dodgerblue", s=30
    )

    # Initial velocity arrows
    arrows = ax.quiver(
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
        velocities[:, 0],
        velocities[:, 1],
        velocities[:, 2],
        color="orange",
        length=10,
    )

    def animate(frame):
        nonlocal positions, velocities, arrows

        positions, velocities = boids_update(
            [boids_behavior_avoid, boids_behavior_align, boids_behavior_cohere],
            positions,
            velocities,
        )

        scatter._offsets3d = (positions[:, 0], positions[:, 1], positions[:, 2])

        arrows.remove()

        arrows = ax.quiver(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            velocities[:, 0],
            velocities[:, 1],
            velocities[:, 2],
            color="orange",
            length=10,
        )

        ax.set_title(f"Boids Simulation - Frame {frame}")

        return scatter, arrows

    # Start animation
    ani = FuncAnimation(
        fig, animate, frames=1000, interval=30, blit=False, repeat=False
    )

    plt.show()


from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


def draw_obstacles(ax, obstacles):
    for obstacle in obstacles:
        x, y, z = obstacle["position"]
        radius = obstacle["radius"]

        if obstacle["type"] == "sphere":
            u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]

            xs = x + radius * np.cos(u) * np.sin(v)
            ys = y + radius * np.sin(u) * np.sin(v)
            zs = z + radius * np.cos(v)

            ax.plot_surface(xs, ys, zs, color="red", alpha=0.4)

        elif obstacle["type"] == "cylinder":
            height = obstacle["height"]

            theta = np.linspace(0, 2 * np.pi, 30)
            z_values = np.linspace(z - height / 2, z + height / 2, 10)

            theta, z_values = np.meshgrid(theta, z_values)

            xs = x + radius * np.cos(theta)
            ys = y + radius * np.sin(theta)

            ax.plot_surface(xs, ys, z_values, color="red", alpha=0.4)

            # Top and bottom caps
            theta = np.linspace(0, 2 * np.pi, 30)
            circle_x = x + radius * np.cos(theta)
            circle_y = y + radius * np.sin(theta)

            ax.plot(
                circle_x, circle_y, np.full_like(theta, z + height / 2), color="darkred"
            )

            ax.plot(
                circle_x, circle_y, np.full_like(theta, z - height / 2), color="darkred"
            )


if __name__ == "__main__":
    main()
