"""Parámetros globales del sistema físico, del PG-GNE y del MPC."""

# ── Sistema físico ────────────────────────────────────────────────
N = 10                      # número de EVs
T = 24                       # slots horarios
Delta_t = 1.0                # [h]
ALPHA = 0.05                 # penalización cuadrática (monotonía fuerte)
ETA = 1.0                    # eficiencia de carga (homogénea)
SEED = 42

E_RANGE = (5.0, 20.0)         # [kWh] energía objetivo
PMAX_RANGE = (3.0, 7.4)       # [kW] potencia máxima del cargador

CAP_BY_SCENARIO = {'S1': 15.0, 'S2': 22.0, 'S3': 12.0}
SID_OFFSETS = {'S1': 304, 'S2': 441, 'S3': 342}
SCENARIOS = ['S1', 'S2', 'S3']

# ── PG-GNE: integración determinista EDM-PDM ────────────────────────
# Simulator.integrate_edm_pdm() invoca scipy.solve_ivp(Radau) sobre el
# sistema acoplado EDM-PDM. Equivalente al límite de población grande,
# donde la teoría garantiza convergencia al GNE exacto.
PG_CLOCK_RATE = 20.0          # tasa reloj Poisson (clock_rate × scale = 1.0)
PG_SMITH_SCALE = 0.05         # escala del protocolo de revisión de Smith
PG_PDM_TAU_B = 0.20           # tau_b del PDM Lagrangiano
PG_T_MAX = 300.0              # tiempo máximo de integración
PG_RTOL = 1e-6                # tolerancia relativa del integrador
PG_ATOL = 1e-8                # tolerancia absoluta del integrador
PG_EPS_COST_PCT = 1e-4        # umbral de convergencia: gap_J < 1e-4 %
_PG_NUM_AGENTS = 50           # requerido por Simulator.__init__, no afecta la ODE

# ── MPC ──────────────────────────────────────────────────────────
MPC_HORIZON = 6               # horizonte rodante
MPC_RHO_DEM = 1e4             # peso del relajamiento de demanda
MPC_RHO_CAP = 1e5             # peso del relajamiento de capacidad
