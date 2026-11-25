"""
The stopping rule used in the case studies: a change is accepted only if it raises the profit
by more than THRESHOLD (0.5 %). It refines the final design (final_design.py) and chooses the
number of beds of design 3 (study 4).
"""

THRESHOLD = 0.005  # 0.5 %


def worth_it(new_profit, old_profit, threshold=THRESHOLD):
    """
    True if new_profit beats old_profit by strictly more than threshold (relative gain).
    A gain of exactly the threshold is not worth it. old_profit must be positive.
    """
    return (new_profit - old_profit) / old_profit > threshold


def stopping_rule(run, p, candidates, threshold=THRESHOLD):
    """
    Greedy improvement with a stopping rule.

    Each round: build every candidate from the current parameters, run the feasible ones,
    and accept the one with the largest gain if worth_it(); otherwise stop.

    Arguments:
        run: function taking a parameter dict and returning a dict with "feasible" and "profit"
             (e.g. an evaluate() row)
        p: starting parameters (not modified)
        candidates: function taking a parameter dict and returning a list of (label, new_params),
                    one per step to try (each new_params must be a new dict)
        threshold: minimum relative gain to accept a step

    Returns:
        (final parameters, final profit, log) where log is a list of dicts with keys
        "round", "step" (the label), "profit", "gain (%)", "accepted"
    """
    p = dict(p)
    base = run(p)["profit"]
    log = []
    round_number = 0

    while True:
        round_number += 1
        best_profit, best_q, best_index = None, None, None

        for label, q in candidates(p):
            row = run(q)
            if not row["feasible"]:
                continue  # infeasible attempts are skipped, not logged
            log.append(
                {
                    "round": round_number,
                    "step": label,
                    "profit": row["profit"],
                    "gain (%)": 100 * (row["profit"] - base) / base,
                    "accepted": False,
                }
            )
            if best_profit is None or row["profit"] > best_profit:
                best_profit, best_q, best_index = row["profit"], q, len(log) - 1

        if best_profit is None or not worth_it(best_profit, base, threshold):
            return p, base, log  # no step is worth it: stop
        log[best_index]["accepted"] = True
        p, base = best_q, best_profit


def beds_by_rule(df, threshold=THRESHOLD):
    """
    Rows of df (one design-3 case, with "n_beds", "feasible" and "profit" columns) with the
    bed count chosen by the stopping rule: starting from the fewest beds, add a bed only if the
    best feasible profit with one more bed is worth_it() compared with the current count.

    Returns:
        only the rows of df with the chosen number of beds

    Raises:
        ValueError if df has no feasible row
    """
    best = df[df["feasible"]].groupby("n_beds")["profit"].max()
    if best.empty:
        raise ValueError("No feasible run: cannot choose the number of beds.")
    n = best.index[0]
    for more in best.index[1:]:
        if not worth_it(best[more], best[n], threshold):
            break
        n = more
    return df[df["n_beds"] == n]
