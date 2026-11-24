import pandas as pd
from studies.common import F_A_for_total, tubes_for_length, BEST_2, OUTPUTS
from designs import design_2
from sweep import evaluate
from results import export_tables

STEPS = [
    ("W1", "catalyst"),
    ("W2", "catalyst"),
    ("T_in", "temperature"),
    ("T2_in", "temperature"),
]
THRESHOLD = 0.005  # 0.5 %


def step(p, key, kind):
    """Copy of the design parameters p with one step applied: catalyst x1.5, or temperature -20 K."""
    q = dict(p)
    if kind == "catalyst":
        q[key] = q[key] * 1.5
    else:  # "temperature"
        q[key] = q[key] - 20
    return q


def run(p):
    """Builds design 2 from p (adding F_A and n_tubes1/2, as in study 4) and returns evaluate()'s row."""
    q = dict(p)
    q["F_A"] = F_A_for_total(q["E_to_A"], q["inert_fraction"], q["B_to_A"])
    q["n_tubes1"] = tubes_for_length(q["W1"], q["nps1"], q["catalyst"])
    q["n_tubes2"] = tubes_for_length(q["W2"], q["nps2"], q["catalyst"])
    return evaluate(design_2(q))


p = dict(BEST_2)
base = run(p)["profit"]
log = []
round_number = 0

while True:
    round_number += 1
    best_gain, best_q, best_index = None, None, None

    for key, kind in STEPS:
        q = step(p, key, kind)
        row = run(q)
        if not row["feasible"]:
            continue  # skip infeasible attempts
        gain = (row["profit"] - base) / base
        log.append(
            {
                "round": round_number,
                "step": key,
                "new value": q[key],
                "profit": row["profit"],
                "gain (%)": 100 * gain,
                "accepted": False,
            }
        )
        if best_gain is None or gain > best_gain:
            best_gain, best_q = gain, q
            best_index = len(log) - 1

    if best_gain is None or best_gain <= THRESHOLD:
        break  # no step is worth it: stop
    log[best_index]["accepted"] = True
    p = best_q  # accept the best step
    base = run(p)["profit"]

export_tables(
    {"stopping_rule": pd.DataFrame(log)},
    OUTPUTS / "final_design" / "stopping_rule.xlsx",
)
print(pd.DataFrame(log).round(3))
print("Final design:", {k: p[k] for k in ("W1", "W2", "T_in", "T2_in")}, "profit", base)
