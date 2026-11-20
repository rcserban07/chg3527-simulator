from dataclasses import dataclass
import numpy as np
from constants import M, SPECIES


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


def make_feed(F_A, E_to_A, inert_fraction, T, P, B_to_A=1.0):
    """
    Builds a reactor feed Stream from ratios instead of 8 flows.

    Arguments:
        F_A: flow of A (mol/s), > 0
        E_to_A: molar ratio E/A (-), ≥ 0
        inert_fraction: mole fraction of I in the feed (-), 0 ≤ x < 1
        T: temperature (K)
        P: pressure (Pa)
        B_to_A: molar ratio B/A (-), default 1 (stoichiometric for reaction 1)

    Returns:
        Stream with A, B, E and I only (C, D, F, G = 0)

    Raises:
        ValueError if F_A ≤ 0, E_to_A < 0, B_to_A < 0, or inert_fraction is outside [0, 1)

    Notes:
        - I = x·N / (1 − x), with N = F_A + F_B + F_E, so that y_I is exactly inert_fraction
        - the 12 % minimum inert is a constraint, checked by check_constraints, not here
    """
    if F_A <= 0:
        raise ValueError(f"F_A must be > 0. Got {F_A}")
    if E_to_A < 0:
        raise ValueError(f"E_to_A must be >= 0. Got {E_to_A}")
    if B_to_A < 0:
        raise ValueError(f"B_to_A must be >= 0. Got {B_to_A}")
    if not (0 <= inert_fraction < 1):
        raise ValueError(f"inert_fraction must be in [0, 1). Got {inert_fraction}")

    F_B = F_A * B_to_A
    F_E = F_A * E_to_A
    N = F_A + F_B + F_E  # total feed without inert
    F_I = (inert_fraction * N) / (1 - inert_fraction)

    F = np.zeros(len(SPECIES))
    F[SPECIES.index("A")] = F_A
    F[SPECIES.index("B")] = F_B
    F[SPECIES.index("E")] = F_E
    F[SPECIES.index("I")] = F_I

    return Stream(F, T, P)
