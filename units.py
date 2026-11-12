import numpy as np
from scipy.integrate import solve_ivp

from properties import concentrations, k, kc, delta_h, cp, cp_integral
from constants import (
    CATALYSTS,
    MEMBRANE_KC,
    M,
    R_J,
    MU,
    T_MAX_CATALYST,
    UTILITIES,
    COMPRESSOR_MAX_DP,
    PBR_MAX_P,
)
from stream import Stream

iA, iB, iC, iD, iE, iF, iG, iI = range(8)


def rhs(W, y, catalyst, D, U, Ta, membrane):
    """
    Computes and returns the derivatives dy/dW at a given point in the bed.

    Arguments:
        W: mass of catalyst (kg)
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


def too_hot(W, y, *args):
    """Computes and returns T - T_MAX_CATALYST which is 0 at the limit that solve_ivp uses as an event"""
    return y[8] - T_MAX_CATALYST


too_hot.terminal = True  # stops integrating once too_hot reaches 0
# too_hot reaches 0 by going from negative to positive (direction 1)
too_hot.direction = 1


def pbr(stream_in, W, catalyst, D, U=0.0, Ta=300.0, membrane=False):
    """
    Integrates the governing equations (to find the molar flow rates, the temperature, and the pressure) from W = 0 to W = W kg

    Arguments:
        stream_in: the inlet Stream (F, T, P)
        W: the upper bound of integration (kg)
        catalyst: the choice of catalyst ("a", "b", or "c")
        D: the tube's inner diameter (m)
        U: the heat transfer coefficient between the reactor and the jacket (W/(m²·K))
        Ta: the temperature of the cooling fluid (K)
        membrane: whether it has a membrane (membrane=True) or not (membrane=False)

    Returns:
        stream_out: the outlet Stream object containing F, T, and P of the resulting stream (the original stream_in is left unchanged)
        sol: the solution of the differential equation containing the molar flow, temperature, and pressure profiles
        W_limit: W (kg) at which the maximum temperature is reached. W_limit = None if the temperature never crosses T_MAX_CATALYST

    Raises:
        ValueError if the stream's temperature is higher than the maximum catalyst temperature
        RuntimeError if it cannot find a solution to the equation
    """
    # important preliminary check to avoid wasting computation
    if stream_in.T > T_MAX_CATALYST:
        raise ValueError(
            f"Temperature is above the maximum. It is exceeded by: {stream_in.T - T_MAX_CATALYST:.1f} K"
        )

    # 1. initial state from the stream
    y0 = np.append(stream_in.F, [stream_in.T, stream_in.P])

    # 2. integrate
    sol = solve_ivp(
        rhs,  # the derivative function
        (0, W),  # from W = 0 to W = W (kg of catalyst)
        y0,  # initial state (10 values)
        method="LSODA",  # automatically adjusts for stiffness
        args=(catalyst, D, U, Ta, membrane),
        # linearly spaced W values (where solve_ivp stores the profile)
        t_eval=np.linspace(0, W, 200),
        events=too_hot,
    )

    # 3. fail check
    if not sol.success:
        raise RuntimeError(f"PBR integration failed: {sol.message}")

    # 4. outlet stream: the event point if T hit the limit, else the end of the bed
    if sol.status == 1:
        # y_out takes the value of the state vector the first (and only) time too_hot was triggered
        y_out = sol.y_events[0][0]
    else:
        # y_out takes the value of the last column of the solution (last state of the bed)
        y_out = sol.y[:, -1]
    stream_out = Stream(y_out[:8], y_out[8], y_out[9])
    # W (kg) at which T reaches T_MAX_CATALYST or None if it never did
    W_limit = sol.t_events[0][0] if sol.status == 1 else None

    return stream_out, sol, W_limit


def heat_exchanger(stream, T_out, utility="cooling_water"):
    """
    Heat exchangers only increase or decrease the temperature of the stream (cooling or heating)
    The function computes and returns the heat duty Q (W) and the outlet stream.

    Arguments:
        stream: inlet Stream (F, T [K], P)
        T_out: desired outlet temperature (K)
        utility: heat exchanger utility (cooling water by default)

    Returns:
        stream_out: outlet stream (F, T_out [K], P)
        Q: the heat duty of the heat exchanger (W)

    Raises:
        ValueError if utilities aren't fit for the specified T_out
    """
    Q = stream.F @ cp_integral(stream.T, T_out)
    util = UTILITIES[utility]

    if stream.T < T_out:  # heating
        # Heating works if T_out ≤ T_utility,min - 5
        if util["T_min"] - 5 < T_out:
            raise ValueError(
                f"{utility} can only heat to ≤ {util['T_min'] - 5:.1f} K; requested {T_out:.1f} K"
            )
    elif stream.T > T_out:  # cooling
        # Cooling works if T_out ≥ T_utility,max + 5
        if util["T_max"] + 5 > T_out:
            raise ValueError(
                f"{utility} can only cool to ≥ {util['T_max'] + 5:.1f} K; requested {T_out:.1f} K"
            )
    stream_out = Stream(stream.F, T_out, stream.P)
    return (stream_out, Q)


def compressor(stream, P_out):
    """
    A compressor only raises the pressure by dP. T and F are unchanged

    Arguments:
        stream: inlet Stream [F, T, P]
        P_out: outlet desired pressure (Pa)

    Returns:
        stream_out: outlet Stream with stream_out.P = P_out

    Raises:
        ValueError if:
            1. dP <= 0
            2. dP > COMPRESSOR_MAX_DP
            3. P_out > PBR_MAX_P
    """
    dP = P_out - stream.P

    if dP <= 0:
        raise ValueError(
            f"dP = {dP/1e5:.2f} bar. It is either negative (a compressor can only have positive dP), or it is 0, which makes the compressor useless"
        )
    if dP > COMPRESSOR_MAX_DP:
        raise ValueError(
            f"Compressors can only increase the pressure by {COMPRESSOR_MAX_DP/1e5:.2f} bar. It is exceeded by {(dP-COMPRESSOR_MAX_DP)/1e5:.2f} bar"
        )
    if P_out > PBR_MAX_P:
        raise ValueError(
            f"Reactor cannot withstand a pressure larger than {PBR_MAX_P/1e5} bar. Requested: {P_out/1e5:.2f} bar"
        )
    stream_out = Stream(stream.F, stream.T, P_out)
    return stream_out


if __name__ == "__main__":
    # Runs some test to make sure that the code functions as intended.

    y = np.array([20, 20, 2, 8, 48, 3, 0.5, 30, 600.0, 49e5])
    base = np.array(
        [
            -5.75418,  # dFA
            -5.75204,  # dFB
            5.58326,  # dFC
            11.5084,  # dFD
            -0.166640,  # dFE
            0.166640,  # dFF
            0.00213926,  # dFG
            0,  # dFI
            -19.2511,  # dTdW
            -12.3514,  # dPdW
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
    out, sol, W_limit = pbr(feed, 100, "b", 0.9)
    print(out)
    assert np.isclose(out.mass_flow, feed.mass_flow, rtol=1e-4)
    assert out.F[iI] == 30

    assert W_limit is not None and np.isclose(W_limit, 17.357, rtol=1e-3)
    assert np.isclose(out.T, 650.0)

    out10, sol10, W_lim10 = pbr(feed, 10, "b", 0.9)
    assert W_lim10 is None
    assert sol10.y.shape == (10, 200)

    # tests whether a too hot inlet stream gets rejected. If it does, pass, otherwise, AssertionError.
    try:
        pbr(Stream(feed.F, 660.0, feed.P), 10, "b", 0.9)
        raise AssertionError("hot inlet was not rejected")
    except ValueError:
        pass

    # tests whether the utilities limitations are respected (cooling)
    try:
        heat_exchanger(Stream(feed.F, 650.0, feed.P), 300.0, "cooling_water")
        raise AssertionError("utility limitations are not respected")
    except ValueError:
        pass

    # tests whether the utilities limitations are respected (heating)
    try:
        heat_exchanger(Stream(feed.F, 300.0, feed.P), 600.0, "steam")
        raise AssertionError("utility limitations are not respected")
    except ValueError:
        pass

    # new inlet stream containing 100 mol/s of inert at 650 K and 50 bar (P same as feed)
    inert = Stream([0, 0, 0, 0, 0, 0, 0, 100], 650.0, feed.P)

    stream_out, Q = heat_exchanger(Stream(inert.F, inert.T, inert.P), 600.0)
    assert np.isclose(Q, -144540, rtol=1e-3)  # verifies Q
    assert np.isclose(stream_out.T, 600.0, rtol=1e-3)  # verifies stream_out temperature

    # heating from 500 to 600 K with molten salts
    stream_out, Q = heat_exchanger(
        Stream(inert.F, 500.0, inert.P), 600.0, "molten_salts"
    )
    assert np.isclose(stream_out.T, 600.0, rtol=1e-3)  # heating complete

    stream_out, Q = heat_exchanger(inert, 600.0)
    assert inert.T == 650.0  # inlet stream unaffected
    stream_out.F[iI] = 0  # modify the outlet's array...
    assert inert.F[iI] == 100  # ...the inlet's array must be unaffected

    stream_out = compressor(Stream(feed.F, feed.T, 45e5), 50e5)
    assert np.allclose(stream_out.F, feed.F)  # flows must be unaffected
    assert np.allclose(stream_out.T, feed.T)  # temperatures must be unaffected
    assert np.allclose(stream_out.P, 50e5)  # pressure must be updated

    # tests whether dP is beyond max dP
    try:
        compressor(Stream(feed.F, feed.T, 40e5), 50e5)
        raise AssertionError("beyond maximum dP")
    except ValueError as e:
        assert "Compressors" in str(e), f"wrong check fired {e}"

    # tests whether max PBR pressure was surpassed
    try:
        compressor(Stream(feed.F, feed.T, 48e5), 52e5)
        raise AssertionError("beyond maximum reactor pressure")
    except ValueError as e:
        assert "Reactor" in str(e), f"wrong check fired {e}"

    # tests whether dP is negative
    try:
        compressor(Stream(feed.F, feed.T, 50e5), 45e5)
        raise AssertionError("negative dP")
    except ValueError as e:
        assert "negative" in str(e), f"wrong check fired {e}"

    print("All checks passed")
