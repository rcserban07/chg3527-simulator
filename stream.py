from dataclasses import dataclass
import numpy as np
from constants import M


@dataclass
class Stream:
    F: np.ndarray  # 8 molar flows, mol/s, SPECIES order
    T: float  # K
    P: float  # Pa

    def __post_init__(self):
        self.F = np.array(self.F, dtype=float)

    @property
    def F_T(self):
        """Total molar flow, mol/s"""
        return self.F.sum()

    @property
    def y(self):
        """Mole fractions of all 8 species"""
        return self.F / self.F_T

    @property
    def mass_flow(self):
        """Total mass flow, kg/s"""
        return self.F @ M

    def copy(self):
        return Stream(self.F.copy(), self.T, self.P)
