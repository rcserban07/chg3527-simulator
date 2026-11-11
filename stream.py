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


if __name__ == "__main__":
    s = Stream([25, 0, 0, 0, 0, 0, 0, 75], 600.0, 50e5)
    assert np.isclose(s.F_T, 100.0)
    assert np.isclose(s.y[0], 0.25)
    assert np.isclose(s.mass_flow, 25 * 0.09012 + 75 * 0.02802)  # 4.3545 kg/s

    s2 = s.copy()
    s2.F[0] = 0
    assert s.F[0] == 25, "original stream is unaffected"
    print("All checks passed")
