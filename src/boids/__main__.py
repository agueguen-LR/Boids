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

    ax.set_title("Boids Simulation")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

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


if __name__ == "__main__":
    main()
