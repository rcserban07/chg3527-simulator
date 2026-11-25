import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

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
    SPECIES,
    P_MIN,
)
from stream import Stream

iA, iB, iC, iD, iE, iF, iG, iI = range(8)


def rhs(W, y, catalyst, D, U, Ta, membrane, isothermal=False):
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
        isothermal: the ideal case that assumes perfect cooling. If True, dT/dW = 0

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

    R_1 = rate_constants[0] * (
        concentration[iA] * concentration[iB]
        - concentration[iC] * concentration[iD] ** 2 / equilibrium_constant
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

    dTdW = (
        0
        if isothermal
        else (exchange_with_jacket + heat_reactions) / total_cp_flow_rate
    )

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


def too_hot(W, y, *args):
    """Computes and returns T - T_MAX_CATALYST which is 0 at the limit that solve_ivp uses as an event"""
    return y[8] - T_MAX_CATALYST


too_hot.terminal = True  # stops integrating once too_hot reaches 0
# too_hot reaches 0 by going from negative to positive (direction 1)
too_hot.direction = 1


def pressure_too_low(W, y, *args):
    """Computes and returns P - P_MIN, which is 0 when the pressure reaches P_MIN (solve_ivp event)."""
    return y[9] - P_MIN


pressure_too_low.terminal = True
pressure_too_low.direction = -1


def pbr(stream_in, W, catalyst, D, U=0.0, Ta=300.0, membrane=False, isothermal=False):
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
        isothermal: the ideal case that assumes perfect cooling. False by default.


    Returns:
        stream_out: the outlet Stream object containing F, T, and P of the resulting stream (the original stream_in is left unchanged)
        sol: the solution of the differential equation containing the molar flow, temperature, and pressure profiles
        W_limit: W (kg) at which the maximum temperature is reached. W_limit = None if the temperature never crosses T_MAX_CATALYST

    Raises:
        ValueError if the stream's temperature is higher than the maximum catalyst temperature
        RuntimeError if it cannot find a solution to the equation
        ValueError if the pressure falls to P_MIN (bed infeasible: pressure drop too high)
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
        args=(catalyst, D, U, Ta, membrane, isothermal),
        # linearly spaced W values (where solve_ivp stores the profile)
        t_eval=np.linspace(0, W, 200),
        events=[pressure_too_low] if isothermal else [too_hot, pressure_too_low],
    )

    # 3. fail check
    if not sol.success:
        raise RuntimeError(f"PBR integration failed: {sol.message}")

    if len(sol.t_events[-1]) > 0:
        raise ValueError(
            f"Pressure dropped below {P_MIN / 1e5:.0f} bar at W = {sol.t_events[-1][0]:.3f} kg. "
            "Tubes may be too narrow for this flow."
        )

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
    return stream_out, Q


def choose_utility(T_in, T_out):
    """
    Picks the utility for a heat exchanger that takes a stream from T_in to T_out.

    Cooling (T_out ≤ T_in): cooling_water if T_out ≥ its T_max + 5 K, else refrigerant if T_out ≥ its T_max + 5 K.
    Heating (T_out > T_in): steam if T_out ≤ its T_min − 5 K, else molten_salts if T_out ≤ its T_min − 5 K.

    Returns:
        utility name (key of UTILITIES)

    Raises:
        ValueError if no utility respects the 5 K approach
    """
    if T_out <= T_in:
        if T_out >= UTILITIES["cooling_water"]["T_max"] + 5:
            return "cooling_water"
        elif T_out >= UTILITIES["refrigerant"]["T_max"] + 5:
            return "refrigerant"

    else:
        if T_out <= UTILITIES["steam"]["T_min"] - 5:
            return "steam"
        elif T_out <= UTILITIES["molten_salts"]["T_min"] - 5:
            return "molten_salts"

    raise ValueError(
        f"No utility can take a stream from {T_in:.1f} K to {T_out:.1f} K with a 5 K approach"
    )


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


def separator(stream, species, recovery=0.99):
    """
    Separates a species (e.g. 'D') from the inlet stream with a default recovery of 99%. T and P unchanged.

    Arguments:
        stream: inlet stream (F, T, P)
        species: the species that needs to be separated
        recovery: separator recovery (0.99 by default)

    Returns:
        stream_out: the outlet stream with the small remainder of unseparated species
        stream_separated: the separated stream with only the separated species

    Raises:
        ValueError if the species cannot be found in SPECIES
        ValueError if the recovery is not between 0 and 1
    """

    if species not in SPECIES:
        raise ValueError(f"Unknown species {species}")
    if not 0 <= recovery <= 1:
        raise ValueError(f"Recovery {recovery} must be between 0 and 1")

    position = SPECIES.index(species)
    stream_separated = Stream(np.zeros(8), stream.T, stream.P)
    stream_separated.F[position] = stream.F[position] * recovery
    stream_out = Stream(stream.F - stream_separated.F, stream.T, stream.P)

    return stream_out, stream_separated


def _mixer_energy_balance(T_out, stream, added):
    """
    Helper function that sets the system as adiabatic (Q_1 + Q_2 = 0).
    Used in the mixer function to find the outlet temperature

    Arguments:
        T_out: outlet temperature in K (unknown)
        stream: main stream (F, T, P)
        added: added stream (F, T, P)

    Returns:
        the residual (the heat gained minus the heat lost), which is zero only at the correct T_out
    """
    return stream.F @ cp_integral(stream.T, T_out) + added.F @ cp_integral(
        added.T, T_out
    )


def mixer(stream, added):
    """
    Computes and returns the outlet stream after mixing.

    Assumptions:
        - no reaction
        - no noticeable pressure change (P_out = P of the main stream)
        - adiabatic (difference in stream temperatures will modify the outlet stream temperature)

    Arguments:
        stream: main stream (F, T, P)
        added: external stream added to the main stream (F, T, P)

    Returns:
        stream_out: the outlet stream after mixing

    Raises:
        ValueError if the added stream is at lower pressure than the main stream (physically impossible)
    """
    if added.P < stream.P:
        raise ValueError(
            f"Added stream at {added.P/1e5:.2f} bar is below the main stream ({stream.P/1e5:.2f} bar)"
        )
    flow_out = stream.F + added.F

    if stream.T == added.T:
        outlet_temperature = stream.T
    else:
        outlet_temperature = brentq(
            _mixer_energy_balance,
            min(stream.T, added.T),
            max(stream.T, added.T),
            args=(stream, added),
        )
    stream_out = Stream(flow_out, outlet_temperature, stream.P)

    return stream_out
