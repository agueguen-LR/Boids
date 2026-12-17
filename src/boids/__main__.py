import numpy as np
import argparse
import sys

from boids import *


def main():
    parser = argparse.ArgumentParser(
        prog="boids", description="Launch a boids simulation."
    )
    parser.add_argument("file", nargs="?", help="Path to the settings.json file.")
    parser.add_argument(
        "--export",
        metavar="FILE",
        help="Export the matplotlib simulation animation as an MP4 file.",
    )
    parser.add_argument(
        "--plot",
        choices=["app", "matplotlib"],
        default="app",
        help="Visualization backend (default: app).",
    )

    args = parser.parse_args()

    if not args.file:
        parser.print_help()
        return

    if not args.file.lower().endswith(".json"):
        print("Error: File must have a .json extension.")
        sys.exit(1)

    try:
        # initializes config.boids_settings
        boids_load_settings(args.file)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    boids_initialize()

    # Per frame update function for displaying animations
    def update():
        boids_update(
            [
                boids_behavior_avoid,
                boids_behavior_align,
                boids_behavior_cohere,
                boids_behavior_flee,
                # boids_behavior_chase,
                boids_behavior_intercept,
                boids_behavior_avoid_obstacles,
            ]
        )

    if args.plot == "app":
        boids_app_show(update)
    else:
        boids_plot_initialize()
        boids_plot_update(update)
        boids_plot_show(args.export)


if __name__ == "__main__":
    main()
