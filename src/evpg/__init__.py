"""evpg: coordinación distribuida de carga de EVs vía Juegos Poblacionales
Generalizados de Nash (PG-GNE), con métodos de referencia (UNC, OPT, MPC).
"""

__version__ = "0.1.0"

from .scenarios import generate_scenario
from .baselines import run_uncoordinated, run_opt, run_mpc
from .pg_gne import run_pg_gne, run_pg_gne_online
from .metrics import compute_metrics, verify_kkt

__all__ = [
    "generate_scenario",
    "run_uncoordinated", "run_opt", "run_mpc",
    "run_pg_gne", "run_pg_gne_online",
    "compute_metrics", "verify_kkt",
]
