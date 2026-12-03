from importlib.metadata import version

from .config import boids_settings
from .entities import initialize_boids, update_boids

__all__ = [
    "boids_settings",
    "initialize_boids",
    "update_boids",
]

__version__ = version("boids")
