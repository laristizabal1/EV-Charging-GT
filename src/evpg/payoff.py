"""Mecanismo de payoff Lagrangiano (PDM)."""
import numpy as np

from . import config


def make_pdm_maps(fitness_fn, A_ineq, b_ineq, tau_b=None):
    """Construye los mapas H y W del PDM Lagrangiano para popgames.

      H(q, x) = f(x) - A^T q                       (payoff percibido)
      W(q, x) = tau_b [(Ax-b)+ - q * (b-Ax)+]        (dinámica dual)
    """
    tau_b = config.PG_PDM_TAU_B if tau_b is None else tau_b
    AT = A_ineq.T.copy()
    A_copy = A_ineq.copy()
    b_col = b_ineq.reshape(-1, 1).copy()

    def h_map(q, x):
        return fitness_fn(x) - AT @ q

    def w_map(q, x):
        g = A_copy @ x.reshape(-1, 1) - b_col
        gp = np.maximum(g, 0.0)
        gn = np.maximum(-g, 0.0)
        return tau_b * (gp - q * gn)

    return h_map, w_map
