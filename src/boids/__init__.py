from importlib.metadata import version

from .config import boids_settings
from .entities import boids_initialize, boids_update
from .behaviors import boids_behavior_avoid

__all__ = [
    "boids_settings",
    "boids_initialize",
    "boids_update",
    "boids_behavior_avoid",
]

__version__ = version("boids")
