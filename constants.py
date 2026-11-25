# This file stores all the constants used in the project

# =====================================================================================

import numpy as np

OPERATING_HOURS_PER_YEAR = 8760

# =====================================================================================

SPECIES = ["A", "B", "C", "D", "E", "F", "G", "I"]

SPECIES_DATA = {
    # Species: (M [g/mol], mu [µPa·s], price($/kg), Cp a, b×10^3, c×10^4, d×10^7)
    "A": (90.12, 0.5, 2.00, 15.0, 300, -1.50, 0.25),
    "B": (18.02, 13.0, 0, 30.1, 10.0, -0.030, 0.0030),
    "C": (44.05, 0.21, -2.50, 18.0, 140, -0.70, 0.12),
    "D": (32.04, 0.54, 3.00, 19.5, 120, -0.60, 0.10),
    "E": (2.016, 8.9, 8.00, 28.8, 0.80, -0.010, 0.0050),
    "F": (46.07, 12.0, 15.00, 16.0, 180, -0.90, 0.15),
    "G": (70.09, 1.0, 1.50, 22.0, 200, -1.00, 0.17),
    "I": (28.02, 17.8, 0, 28.9, 0.16, -0.003, 0.001),
}

_rows_species = np.array([SPECIES_DATA[s] for s in SPECIES])
M = _rows_species[:, 0] * 1e-3  # Molar mass [kg/mol]
MU = _rows_species[:, 1] * 1e-6  # Dynamic viscosity [Pa·s]
PRICE = _rows_species[:, 2]  # Price of each species per kg
CP_A = _rows_species[:, 3]  # Heat capacity coefficients a
CP_B = _rows_species[:, 4] * 1e-3  # Heat capacity coefficients b
CP_C = _rows_species[:, 5] * 1e-4  # Heat capacity coefficients c
CP_D = _rows_species[:, 6] * 1e-7  # Heat capacity coefficients d

# =====================================================================================

# stoechiometric matrix
NU = np.array(
    [
        [-1, -1, +1, +2, 0, 0, 0, 0],
        [0, 0, -1, 0, -1, +1, 0, 0],
        [0, +1, -2, 0, 0, 0, +1, 0],
    ]
)

REACTIONS = ["R1", "R2", "R3"]

REACTIONS_DATA = {
    # Reactions: (k_i, E_a, ΔH at 298 K)
    "R1": (0.01, 50000, 13_800),  # Reaction 1: A + B <=> C + 2D
    "R2": (4.12, 15000, -69_000),  # Reaction 2: C + E -> F
    "R3": (3.08, 9000, -35_800),  # Reaction 3: 2C -> G + B
}

_rows_reaction = np.array([REACTIONS_DATA[k] for k in REACTIONS])
K_REF = _rows_reaction[:, 0]  # Reaction rate constants
E_ACT = _rows_reaction[:, 1]  # Activation energy [J/mol]
H_T_REF = _rows_reaction[:, 2]  # ΔHf_products - ΔHf_reactants [J/mol]
KC_REF = 0.0109  # K_C of reaction 1 at T_REF [mol/dm³] (A + B <=> C + 2D, Δn = +1)

# =====================================================================================

CATALYSTS = {
    "a": {
        "porosity": 0.32,  # Porosity of the catalyst
        "D_p": 4.1e-3,  # Diameter (m)
        "rho_c": 715,  # Density (kg/m^3)
        "cost": 300,  # Cost of the catalyst ($/kg)
    },
    "b": {
        "porosity": 0.48,  # Porosity of the catalyst
        "D_p": 2.86e-3,  # Diameter (m)
        "rho_c": 865,  # Density (kg/m^3)
        "cost": 100,  # Cost of the catalyst ($/kg)
    },
    "c": {
        "porosity": 0.62,  # Porosity of the catalyst
        "D_p": 3.2e-3,  # Diameter (m)
        "rho_c": 995,  # Density (kg/m^3)
        "cost": 200,  # Cost of the catalyst ($/kg)
    },
}
T_MAX_CATALYST = 650.0  # K

# =====================================================================================

# Physical constants
R_J = 8.314  # J/mol·K
R_LBAR = 0.08314  # (L·bar)/(mol·K)
T_REF = 298  # K

# =====================================================================================

# Limits and targets
F_TARGET = (
    50_000e3 / M[SPECIES.index("F")] / (OPERATING_HOURS_PER_YEAR * 3600)
)  # 50,000 t/yr → mol/s ≈ 34.41
I_MIN = 0.12  # minimum fraction of inert needed to be present for safety reasons
C_MAX_FRACTION = 0.01  # maximum fraction of C at the outlet of the last packed bed
P_MIN = 1e5  # Pa; a bed can't discharge gas below atmospheric pressure

# =====================================================================================

# Equipment
# PBR (same cost, diameters, and constraints as PFR)
PBR_COST_PER_M3 = 8000.0  # $/m^3
JACKET_COST = 2000.0  # $/unit
PBR_MAX_P = 50e5  # Pa
PBR_MAX_FEED = 250.0  # mol/s

# Membrane
MEMBRANE_COST_PER_M2 = 1000.0  # $/m²
MEMBRANE_KC = 1.00  # 1/s
MEMBRANE_T_MAX = 573.15  # K

# CSTR
CSTR_COST_PER_M3 = 2000.0  # $/m^3
CSTR_MAX_P = 30e5  # Pa
CSTR_MAX_FEED = 100.0  # mol/s

# Heat Exchangers
HX_COST = 4000.0  # $/unit
MIN_APPROACH_DT = 5.0  # K

# Separators
SEPARATOR_COST = 50_000.0  # $/species

# Compressors
COMPRESSOR_MAX_DP = 5e5  # Pa
COMPRESSOR_EFFICIENCY = 1  # 100% efficiency
COMPRESSOR_COST = 10_000.0  # $/unit

# Reactor dimensions
PBR_DIAMETERS = (0.7, 0.9, 1.2)  # m
SCHEDULE_40_ID_IN = {
    1: 1.049,
    1.25: 1.380,
    1.5: 1.610,
    2: 2.067,
    2.5: 2.469,
    3: 3.068,
    3.5: 3.548,
    4: 4.026,
    5: 5.047,
    6: 6.065,
    8: 7.981,
    10: 10.020,
    12: 11.938,
    14: 13.124,
    16: 15.000,
    18: 16.876,
    20: 18.812,
    24: 22.624,
}  # inches
SCHEDULE_40_ID = {nps: d * 0.0254 for nps, d in SCHEDULE_40_ID_IN.items()}  # m

# =====================================================================================

UTILITIES = {
    "refrigerant": {"U": 1500, "T_min": 263.15, "T_max": 273.15},
    "cooling_water": {"U": 750, "T_min": 298.15, "T_max": 303.15},
    "steam": {"U": 2000, "T_min": 373.15, "T_max": 393.15},
    "molten_salts": {"U": 300, "T_min": 773.15, "T_max": 773.15},
}
