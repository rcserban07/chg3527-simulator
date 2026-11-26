# CHG3527 – Catalytic packed-bed reactor simulator

Simulator for the CHG3527 reactor design project (University of Ottawa, Fall 2026): a gas-phase catalytic system

```
A + B ⇌ C + 2D        −r₁A = k′₁ (C_A·C_B − C_C·C_D² / K_C)
C + E → F              −r₂E = k′₂ C_C·C_E²
2C → G + B             −r₃C = k′₃ C_C²
```

in packed-bed reactors (PBRs), with heat exchangers, separators, mixers and compressors between them. It solves the
mole balances, the energy balance and the Ergun pressure drop along each bed, checks the project constraints, and
computes performance and economics. It was used to compare three reactor configurations and to choose the final design.

**Run it in your browser, without installing anything:**
[Open the notebook in Google Colab](https://colab.research.google.com/github/rcserban07/chg3527-simulator/blob/main/CHG3527_simulator.ipynb)
(click *Runtime → Run all*; the first run takes about 20 seconds).

## Final design

Design 3 with interstage D separation: three adiabatic packed beds in series (catalyst b, 2,000 kg each, one 1.2 m
vessel per bed), a cooler to 400 K and a separator for D after beds 1 and 2, then a separation train (F, D and G sold;
unreacted A and E recycled). Feed: 250 mol/s at 380 K and 50 bar, E/A = 1.1, B/A = 1, 12 % inert.

| Profit | F production | Yield of F | Conversion of A | Peak T | Catalyst | C at the outlet |
| --- | --- | --- | --- | --- | --- | --- |
| $1,388.7M/yr | 64.1 mol/s (target 34.4) | 0.904 | 99.86 % | 556.6 K | 6,000 kg | 0.016 % |

## Quick start

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m pytest                # 193 tests, about 10 s
```

Simulate the final design from Python (run from this folder):

```python
from simulator import simulate
from sweep import evaluate
from studies.common import FINAL_3

design, result = simulate("design_3", FINAL_3)   # runs the flowsheet
row = evaluate(design)                            # constraints, performance and economics in one dict
print(row["feasible"], row["profit"] / 1e6, "M$/yr")
```

Re-run a case study (from this folder):

```bash
python -m studies.s4_design_comparison
```

The study scripts write their tables (`.xlsx`) and figures (`.png`) to an `outputs/` folder **next to** this folder
(one level up), one subfolder per study.

## How the code is organised

Every unit takes a `Stream` (8 molar flows, T, P) and returns a new one. A design is a list of steps, which
`run_flowsheet` runs in order. SI units throughout (mol/s, K, Pa, kg); concentrations are in mol/L.

| File | What it does |
| --- | --- |
| `constants.py` | All data from the project description: species, kinetics, catalysts, prices, equipment limits, utilities, Schedule 40 sizes |
| `properties.py` | Heat capacities, heats of reaction, rate constants (Arrhenius), K_C (van't Hoff), concentrations |
| `stream.py` | `Stream` (flows, T, P) and `make_feed` (builds a feed from ratios) |
| `units.py` | The units: `pbr` (the ODEs, integrated with LSODA), `heat_exchanger`, `choose_utility`, `separator`, `mixer`, `compressor` |
| `flowsheet.py` | `run_flowsheet`: runs a list of steps; multitubular beds are simulated as one tube and scaled up |
| `designs.py` | The three configurations (`design_1`, `design_2`, `design_3`) and the sizing rules (`F_A_for_total`, `tubes_for_length`) |
| `constraints.py` | Checks every project constraint |
| `metrics.py` | Conversion, yield, selectivity, outlet C, production, catalyst mass |
| `economics.py` | Capital cost and annual economics (revenue, raw materials, C disposal, profit) |
| `sweep.py` | `evaluate` (one design → one table row), `sweep` and `grid` (parameter studies) |
| `stopping.py` | The 0.5 % stopping rule used to refine the final design and to choose the number of beds |
| `results.py` | Tables, Excel export and figures |
| `simulator.py` | `prepare` and `simulate`: one-call entry point (fills in the feed flow and tube counts) |
| `studies/` | The case-study scripts (see below); `common.py` holds the reference and final designs |
| `tests/` | The test suite (pytest) |
| `CHG3527_simulator.ipynb` | The Colab notebook |

## The three configurations

All designs share the feed parameters: `E_to_A`, `B_to_A` (1.0), `inert_fraction` (mole fraction of I in the feed),
`T_in` (K), `P_in` (Pa, 50 bar), `catalyst` ("a", "b" or "c"), `recycle_A`, `recycle_E`, `n_trains`. `F_A` (mol/s) is
set by `prepare` so that the total feed is 250 mol/s. The default values in `designs.py` are test values, not a
design: start from the designs in `studies/common.py`.

| Design | Layout | Its own parameters |
| --- | --- | --- |
| `design_1` | One multitubular PBR with a cooling jacket | `W` (total catalyst, kg), `nps` (Schedule 40 tube size, in), `n_tubes`, `coolant` ("cooling_water", "refrigerant" or None for adiabatic) |
| `design_2` | Two multitubular PBRs in series, heat exchanger between them, optional D separator, optional E injection | `W1`, `W2`, `nps1`, `nps2`, `n_tubes1`, `n_tubes2`, `coolant1`, `coolant2`, `T2_in` (K), `separate_D`, `E_inject` (mol/s), `membrane2` (D-permeable membrane on bed 2) |
| `design_3` | Adiabatic PBRs in series (one large vessel each), a cooler after every bed but the last, optional D separator after each cooler | `W_beds` (tuple: catalyst per bed, kg; its length is the number of beds), `D` (vessel diameter: 0.7, 0.9 or 1.2 m), `T_inter` (inlet T of beds 2, 3, …, K), `separate_D` |

Every design ends with the same separation train: F, D and G are separated (99 % recovery) and sold; A and E are
separated and recycled. Unknown parameter names raise an error, so typos are caught. `prepare` sets `n_tubes`
(designs 1 and 2) so that the tubes are about 3 m long.

## Case studies

| Script | What it does |
| --- | --- |
| `studies/s1_inlet_temperature.py` | Design 1: inlet temperature, with cooling water and with refrigerant |
| `studies/s2_E_A_ratio.py` | Design 1: E/A ratio at a fixed total feed |
| `studies/s3_tube_diameter.py` | Design 1: tube size at a fixed tube length |
| `studies/s4_design_comparison.py` | Grids over all three designs, with and without interstage D separation; picks the best of each and the number of beds (stopping rule) |
| `studies/s5_membrane.py` | Membrane on bed 2 of the best design 2, adiabatic or cooled |
| `studies/final_design.py` | Refines the best design of study 4 with the stopping rule, then exports the final design |
| `studies/isothermal.py` | Isothermal beds at 550, 600 and 650 K (early exploration); run it from this folder |

**Stopping rule:** a change (more catalyst in a bed ×1.5, an inlet temperature −20 K, one more bed) is accepted only
if it raises the profit by more than 0.5 %.

## Constraints checked

| Constraint | Limit |
| --- | --- |
| Production of F | ≥ 50,000 t/yr (34.41 mol/s, 8,760 h/yr) |
| Mole fraction of C at the outlet of the last bed | < 1 % |
| Mole fraction of inert in the feed | ≥ 12 % |
| Temperature in every bed | below 650 K (a bed that reaches 650 K is stopped there and is infeasible) |
| Temperature of a membrane bed | ≤ 573.15 K |
| Pressure | ≤ 50 bar |
| Feed to each reactor | ≤ 250 mol/s |

## Assumptions and limitations

* Ideal gas everywhere. The species are given as gases; using the normal boiling points of the project description,
  the dew point of the mixture at 50 bar is estimated at about 500–525 K, so the colder parts of the final design
  (380–476 K) are an idealisation.
* Rate constants and K_C are given at 298 K; K_C varies with temperature by the van't Hoff equation with ΔH₁(T).
* Inert fraction is measured at the feed (it drops to 11.6 % inside bed 1 of the final design, because reaction 1
  creates moles).
* Recycled A and E are pure and only appear in the raw-material cost (the recycle loop is not simulated).
* Utilities are free (no prices given); a jacket's coolant is at the middle of its temperature range.
* B and I are free (no prices given). A product is sold only if it is separated; separators recover 99 % of a
  species, and the separated stream is treated as pure.
* 8,760 operating hours per year. Capital cost (about $1M) is reported but not annualised, since it is negligible next
  to the profit.
* The catalyst "porosity" of the project description is used as the bed void fraction; the gas viscosity is the
  mole-fraction average of the pure-species values.
* Multitubular beds: all tubes are identical, so one tube is simulated and the flows are scaled by the number of tubes.
