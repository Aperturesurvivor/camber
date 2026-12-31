"""A small stand-in for AeroSandbox, for the browser only.

NeuralFoil's network needs a few NumPy helpers from AeroSandbox and two class names for type hints.
The full package needs CasADi, which is large. The table of published sections is already computed.
"""


class Airfoil: ...


class KulfanAirfoil: ...
