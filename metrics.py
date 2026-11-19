from flowsheet import last_bed
from units import iA, iC, iG, iF


def performance(result, feed, n_trains=1):
    """
    Reactor performance of a design, measured at the outlet of the last packed bed.

    Arguments:
        result: FlowsheetResult of one train
        feed: feed Stream of one train (reactor inlet, including any recycle)
        n_trains: number of identical parallel trains

    Returns:
        dict:
            "conversion_A": fraction of the A fed that reacted (-)
            "yield_F": mol of F produced per mol of A fed (-), at most 1
            "selectivity_FG": F/G molar ratio at the last bed outlet (-), nan if no G
            "y_C": mole fraction of C at the last bed outlet (-)
            "F_production": F leaving the last bed, all trains (mol/s)
            "catalyst_kg": catalyst in all beds, all tubes, all trains (kg)

    Raises:
        ValueError if no A is fed (conversion and yield undefined)

    Notes:
        - A fed = feed + A added by mixers
        - this is the ONE place where per-tube values are converted to totals
    """

    A_fed = feed.F[iA]
    for record in result.records:
        if record["name"] == "mixer":
            A_fed += record["settings"]["added"].F[iA]
    if A_fed == 0:
        raise ValueError(
            "No A was fed into the reactor. Conversion and yield are undefined."
        )

    out = last_bed(result)["outlet"]
    conversion_A = (A_fed - out.F[iA]) / A_fed
    yield_F = out.F[iF] / A_fed
    selectivity = out.F[iF] / out.F[iG] if out.F[iG] > 0 else float("nan")
    y_C = out.y[iC]
    F_production = out.F[iF] * n_trains

    catalyst = 0
    for record in result.records:
        if record["name"] == "pbr":
            catalyst += record["info"]["W_total"]
    catalyst *= n_trains

    metrics = {
        "conversion_A": conversion_A,
        "yield_F": yield_F,
        "selectivity_FG": selectivity,
        "y_C": y_C,
        "F_production": F_production,
        "catalyst_kg": catalyst,
    }

    return metrics
