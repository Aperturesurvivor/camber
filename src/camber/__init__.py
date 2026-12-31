"""Camber: foil goal in, checked section file out."""

from camber.goal import PRESETS, CavitationSpec, Goal, OperatingPoint, ThicknessSpec
from camber.solve import Design, design

__version__ = "1.0.1"
__all__ = ["PRESETS", "CavitationSpec", "Design", "Goal", "OperatingPoint", "ThicknessSpec", "design"]
