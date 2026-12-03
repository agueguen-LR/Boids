from importlib.metadata import version

from .entities import boids_initialize, boids_update
from .behaviors import boids_behavior_avoid, boids_behavior_align, boids_behavior_cohere

__all__ = [
    "boids_initialize",
    "boids_update",
    "boids_behavior_avoid",
    "boids_behavior_align",
    "boids_behavior_cohere",
]

__version__ = version("boids")
