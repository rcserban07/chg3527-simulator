from constants import (
    F_TARGET,
    C_MAX_FRACTION,
    I_MIN,
    T_MAX_CATALYST,
    MEMBRANE_T_MAX,
    PBR_MAX_P,
    PBR_MAX_FEED,
)
from units import iC, iF, iI


def _check(value, limit, ok):
    """Packs one constraint result into a dict."""
    return {"value": value, "limit": limit, "ok": bool(ok)}


def check_constraints(result, feed, n_trains=1):
    """
    Checks a flowsheet result against every project constraint.

    Arguments:
        result: FlowsheetResult of one train
        feed: feed Stream of one train (inert fraction is checked here)
        n_trains: number of identical parallel trains (scales production only)

    Returns:
        dict: constraint name -> {"value": measured value, "limit": limit, "ok": bool}

    Raises:
        ValueError if there's no pbr in the train, meaning that no reaction took place (C fraction is undefined)

    Notes:
        - C fraction is measured at the outlet of the last packed bed (separators don't count)
        - inert fraction is measured at the feed only
    """
    checks = {}

    last_bed = None

    for record in result.records:
        if record["name"] == "pbr":
            last_bed = record
    if last_bed is None:
        raise ValueError("Design has no packed bed: C fraction is undefined")

    # =====================================================================================

    production_F = last_bed["outlet"].F[iF] * n_trains
    checks["production"] = _check(production_F, F_TARGET, production_F >= F_TARGET)

    # =====================================================================================

    C_out = last_bed["outlet"].y[iC]
    checks["C_fraction"] = _check(C_out, C_MAX_FRACTION, C_out < C_MAX_FRACTION)

    # =====================================================================================

    I_feed = feed.y[iI]
    checks["inert_fraction"] = _check(I_feed, I_MIN, I_feed >= I_MIN)

    # =====================================================================================

    max_T_reached = 0.0
    for record in result.records:
        if record["name"] == "pbr":
            # the exact 650 K stopping point is only in the outlet stream, not in sol.y
            bed_max = max(record["info"]["sol"].y[8].max(), record["outlet"].T)
            max_T_reached = max(max_T_reached, bed_max)
    checks["max_T"] = _check(
        max_T_reached, T_MAX_CATALYST, max_T_reached <= T_MAX_CATALYST + 1e-6
    )

    # =====================================================================================

    max_T_mem = None
    for record in result.records:
        if record["name"] == "pbr" and record["settings"].get("membrane", False):
            mem_max = max(record["info"]["sol"].y[8].max(), record["outlet"].T)
            max_T_mem = mem_max if max_T_mem is None else max(max_T_mem, mem_max)

    if max_T_mem is None:
        checks["membrane_T"] = _check(None, MEMBRANE_T_MAX, True)
    else:
        checks["membrane_T"] = _check(
            max_T_mem, MEMBRANE_T_MAX, max_T_mem <= MEMBRANE_T_MAX
        )

    # =====================================================================================

    max_P = feed.P
    for record in result.records:
        max_P = max(max_P, record["outlet"].P)
    checks["max_P"] = _check(max_P, PBR_MAX_P, max_P <= PBR_MAX_P)

    # =====================================================================================

    max_feed = 0.0
    for record in result.records:
        if record["name"] == "pbr":
            max_feed = max(max_feed, record["inlet"].F_T)
    checks["pbr_feed_flow"] = _check(max_feed, PBR_MAX_FEED, max_feed <= PBR_MAX_FEED)

    return checks


def all_satisfied(checks):
    """Returns True only if every constraint in checks passed."""
    return all(check["ok"] for check in checks.values())
