from importlib.metadata import version

from .entities import boids_initialize, boids_update, boids_register_behaviors
from .behaviors import (
    boids_behavior_avoid,
    boids_behavior_align,
    boids_behavior_cohere,
    boids_behavior_avoid_obstacles,
    boids_behavior_flee,
    boids_behavior_chase,
    boids_behavior_intercept,
    boids_behavior_drag,
)
from .plot import boids_plot_initialize, boids_plot_show
from .config import boids_load_settings
from .app import boids_app_show

__all__ = [
    "boids_initialize",
    "boids_update",
    "boids_register_behaviors",
    "boids_behavior_avoid",
    "boids_behavior_align",
    "boids_behavior_cohere",
    "boids_behavior_flee",
    "boids_behavior_chase",
    "boids_behavior_intercept",
    "boids_behavior_avoid_obstacles",
    "boids_behavior_drag",
    "boids_plot_initialize",
    "boids_plot_show",
    "boids_load_settings",
    "boids_app_show",
]

__version__ = version("boids")
