"""The children of `<visual>`."""

from .global_ import VisualGlobal
from .headlight import VisualHeadlight
from .map import VisualMap
from .quality import VisualQuality
from .rgba import VisualRGBA
from .scale import VisualScale

__all__ = [
    "VisualGlobal",
    "VisualHeadlight",
    "VisualMap",
    "VisualQuality",
    "VisualRGBA",
    "VisualScale",
]
