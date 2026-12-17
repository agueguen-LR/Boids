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
    boids_plot_initialize,
    boids_plot_update,
    boids_plot_show,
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
        # initializes config.boids_state
        config.load_settings(args.file)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    state = config.boids_state
    state["prey_positions"], state["prey_velocities"] = boids_initialize(
        state["prey_count"]
    )
    state["predator_positions"], state["predator_velocities"] = boids_initialize(
        state["predator_count"]
    )

    # Per frame update function for displaying animations
    def update():
        # Update prey
        state["prey_positions"], state["prey_velocities"] = boids_update(
            [
                boids_behavior_avoid,
                boids_behavior_align,
                boids_behavior_cohere,
                boids_behavior_avoid_obstacles,
            ],
            state["prey_positions"],
            state["prey_velocities"],
        )

        # Update predators
        state["predator_positions"], state["predator_velocities"] = boids_update(
            [],
            state["predator_positions"],
            state["predator_velocities"],
        )

    boids_plot_initialize()
    boids_plot_update(update)
    boids_plot_show()


if __name__ == "__main__":
    main()
