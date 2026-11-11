import numpy as np
from scipy.integrate import solve_ivp

from properties import concentrations, k, kc, delta_h, cp
from constants import CATALYSTS, MEMBRANE_KC, M, R_J, MU
from stream import Stream

iA, iB, iC, iD, iE, iF, iG, iI = range(8)


def rhs(W, y, catalyst, D, U, Ta, membrane):
    """
    Computes and returns an array of the state vector at given conditions.

    Arguments:
        W: mass of catalyst
        y: current state vector. Its order is: [F_A, F_B, F_C, F_D, F_E, F_F, F_G, F_I, T, P]
        catalyst: which catalyst is used (a, b, or c)
        D: the tube's inner diameter (m)
        U: the heat transfer coefficient between the reactor and the jacket (W/(m²·K))
        Ta: the temperature of the cooling fluid (K)
        membrane: whether it has a membrane (membrane=True) or not (membrane=False)

    Returns:
        the derivatives dy/dW (the rate of change per kg of catalyst)
    """
    F = y[:8]
    T = y[8]
    P = y[9]

    concentration = concentrations(F, T, P)
    rate_constants = k(T)
    equilibrium_constant = kc(T)
    enthalpies = delta_h(T)
    heat_capacities = cp(T)

    R_1 = (
        rate_constants[0] * concentration[iA] * concentration[iB]
        - (concentration[iC] * concentration[iD]) / equilibrium_constant
    )
    R_2 = rate_constants[1] * concentration[iC] * concentration[iE] ** 2
    R_3 = rate_constants[2] * concentration[iC] ** 2

    cat = CATALYSTS[catalyst]
    rho_b = cat["rho_c"] * (1 - cat["porosity"])
    if membrane:
        R_D = (MEMBRANE_KC * concentration[iD]) / (
            rho_b / 1000
        )  # rho_b needs to be in kg/L
    else:
        R_D = 0

    dFA = -R_1
    dFB = -R_1 + (1 / 2) * R_3
    dFC = R_1 - R_2 - R_3
    dFD = 2 * R_1 - R_D
    dFE = -R_2
    dFF = R_2
    dFG = (1 / 2) * R_3
    dFI = 0

    a = 4 / D
    exchange_with_jacket = ((U * a) / rho_b) * (Ta - T)
    heat_reactions = (
        R_1 * (-enthalpies[0]) + R_2 * (-enthalpies[1]) + (R_3 / 2) * (-enthalpies[2])
    )
    total_cp_flow_rate = F @ heat_capacities

    dTdW = (exchange_with_jacket + heat_reactions) / total_cp_flow_rate

    A_c = np.pi * D**2 / 4
    G = (F @ M) / A_c
    y_frac = F / F.sum()
    M_bar = y_frac @ M
    mu = y_frac @ MU
    rho_g = (P * M_bar) / (R_J * T)
    phi = cat["porosity"]
    D_p = cat["D_p"]
    rho_c = cat["rho_c"]

    dPdW = (
        -((G * (1 - phi)) / (rho_g * D_p * phi**3))
        * (((150 * (1 - phi) * mu) / D_p) + 1.75 * G)
        / (A_c * rho_c * (1 - phi))
    )

    return np.array([dFA, dFB, dFC, dFD, dFE, dFF, dFG, dFI, dTdW, dPdW])


LABELS = ["dFA", "dFB", "dFC", "dFD", "dFE", "dFF", "dFG", "dFI", "dTdW", "dPdW"]


def check(name, got, expected, rtol=1e-4):
    """
    Compares each obtained result with an independently-calculated set of values.

    Raises:
        AssertionError if two values don't match. It also mentions where the mismatch is.
    """
    ok = np.isclose(got, expected, rtol=rtol)  # one True/False per term
    if not ok.all():
        bad = [
            f"{LABELS[i]}: got {got[i]:.6g}, expected {expected[i]:.6g}"
            for i in np.where(~ok)[0]
        ]
        raise AssertionError(f"{name} failed → " + "; ".join(bad))


def pbr(stream_in, W, catalyst, D, U=0.0, Ta=300.0, membrane=False):
    """
    Integrates the governing equations (to find the molar flow rates, the temperature, and the pressure) from W = 0 to W = W kg

    Arguments:
        stream_in: a Stream object containing the original state vector
        W: the upper bound of integration (kg)
        catalyst: the choice of catalyst ("a", "b", or "c")
        D: the tube's inner diameter (m)
        U: the heat transfer coefficient between the reactor and the jacket (W/(m²·K))
        Ta: the temperature of the cooling fluid (K)
        membrane: whether it has a membrane (membrane=True) or not (membrane=False)

    Returns:
        stream_out: the Stream object containing the state vector of the resulting stream (the original stream_in is left unchanged)
        sol: the solution of the differential equation containing the molar flow, temperature, and pressure profiles

    Raises:
        RuntimeError if it cannot find a solution to the equation
    """
    # 1. initial state from the stream
    y0 = np.append(stream_in.F, [stream_in.T, stream_in.P])

    # 2. integrate
    sol = solve_ivp(
        rhs,  # the derivative function
        (0, W),  # from W = 0 to W = W (kg of catalyst)
        y0,  # initial state (10 values)
        method="LSODA",
        args=(catalyst, D, U, Ta, membrane),
        t_eval=np.linspace(0, W, 200),
    )

    # 3. fail check
    if not sol.success:
        raise RuntimeError(f"PBR integration failed: {sol.message}")

    # 4. build the outlet stream from the last column
    y_out = sol.y[:, -1]
    stream_out = Stream(y_out[:8], y_out[8], y_out[9])

    return stream_out, sol


if __name__ == "__main__":
    # Exerts check(...) with a given set of values.
    y = np.array([20, 20, 2, 8, 48, 3, 0.5, 30, 600.0, 49e5])
    base = np.array(
        [
            -5.75418,
            -5.75204,
            5.58326,
            11.5084,
            -0.166640,
            0.166640,
            0.00213926,
            0,
            -19.2511,
            -12.3514,
        ]
    )

    check("base", rhs(0, y, "b", 0.9, 2000, 393.15, False), base)

    mem = base.copy()
    mem[iD] = 11.3755
    check("membrane", rhs(0, y, "b", 0.9, 2000, 393.15, True), mem)

    adiab = base.copy()
    adiab[8] = -18.6642
    check("U=0", rhs(0, y, "b", 0.9, 0, 393.15, False), adiab)

    feed = Stream([20, 20, 0, 0, 48, 0, 0, 30], 600.0, 50e5)
    out, sol = pbr(feed, 100, "b", 0.9)
    print(out)
    assert np.isclose(out.mass_flow, feed.mass_flow, rtol=1e-4)
    assert out.F[iI] == 30

    print("All checks passed")
