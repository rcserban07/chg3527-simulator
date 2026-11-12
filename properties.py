import numpy as np
from constants import NU, CP_A, CP_B, CP_C, CP_D
from constants import H_T_REF, T_REF
from constants import K_REF, KC_REF, E_ACT, R_J

DCP_A = NU @ CP_A
DCP_B = NU @ CP_B
DCP_C = NU @ CP_C
DCP_D = NU @ CP_D


def cp(T):
    """
    Returns an array with the heat capacity of all 8 species.
    Takes the temperature (K) as argument.
    """
    return CP_A + CP_B * T + CP_C * T**2 + CP_D * T**3  # J/(mol·K), all 8 species


def cp_integral(T1, T2):
    """Computes the integral of cp_i (J/mol) between two temperatures (T1, T2) and returns an array with 8 values (1 per species)"""
    return (
        CP_A * (T2 - T1)
        + (CP_B / 2) * (T2**2 - T1**2)
        + (CP_C / 3) * (T2**3 - T1**3)
        + (CP_D / 4) * (T2**4 - T1**4)
    )


def delta_h(T):
    """
    Returns an array with the three enthalpy variations (one for each reaction) at a given temperature.
    Takes the temperature (K) as argument.
    """
    return H_T_REF + NU @ cp_integral(T_REF, T)


def k(T):
    """
    Returns an array of rate constants at a given temperature
    Takes the temperature (K) as argument.
    """
    return K_REF * np.exp((E_ACT / R_J) * (1 / T_REF - 1 / T))


def kc(T):
    """
    Computes the equilibrium constant for the first reaction using the van't Hoff equation and returns it.
    Takes the temperature (K) as argument.
    """
    A_0 = H_T_REF[0] - (
        DCP_A[0] * T_REF
        + (DCP_B[0] / 2) * T_REF**2
        + (DCP_C[0] / 3) * T_REF**3
        + (DCP_D[0] / 4) * T_REF**4
    )
    return KC_REF * np.exp(
        (1 / R_J)
        * (
            A_0 * (1 / T_REF - 1 / T)
            + DCP_A[0] * np.log(T / T_REF)
            + (DCP_B[0] / 2) * (T - T_REF)
            + (DCP_C[0] / 6) * (T**2 - T_REF**2)
            + (DCP_D[0] / 12) * (T**3 - T_REF**3)
        )
    )


def concentrations(F, T, P):
    """
    Computes and returns the concentrations (mol/L) of all eight species.
    Arguments:
        F: the array of all 8 species flows in SPECIES order
        T: the temperature (K)
        P: the pressure (Pa)
    """
    F_T = F.sum()
    y = F / F_T
    return (y * P / (R_J * T)) / 1000


if __name__ == "__main__":
    # Performs some small tests to make sure bugs are caught in advance and avoid a silent error later on.
    T = 650.0

    assert np.allclose(k(T), [558, 109, 22.0], rtol=1e-2), "k(T) wrong"
    assert np.isclose(kc(T), 0.594, rtol=1e-2), "kc(T) wrong"
    assert np.allclose(
        delta_h(T), [26893, -74766, -39037], rtol=1e-2
    ), "delta_h(T) wrong"

    F = np.array([25, 0, 0, 0, 0, 0, 0, 75], dtype=float)
    C = concentrations(F, 600.0, 50e5)
    assert np.isclose(C[0], 0.2506, rtol=1e-3), "C_A wrong"
    assert np.isclose(C.sum(), 1.0023, rtol=1e-3), "total concentration wrong"

    print("All checks passed")
