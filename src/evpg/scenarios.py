"""Generación de escenarios de llegada/salida y demanda de los EVs."""
import numpy as np

from . import config
from .tariff import build_tou

_TOU_CACHE = None


def _get_tou():
    global _TOU_CACHE
    if _TOU_CACHE is None:
        _TOU_CACHE = build_tou(config.T)
    return _TOU_CACHE


def generate_scenario(sid, tou=None):
    """Genera un escenario reproducible (semilla SEED + offset por sid).

    Parameters
    ----------
    sid : str
        Identificador del escenario ('S1', 'S2' o 'S3').
    tou : np.ndarray, optional
        Vector de tarifa TOU. Si es None, se calcula con build_tou().
    """
    N, T, Delta_t = config.N, config.T, config.Delta_t
    tou = _get_tou() if tou is None else tou

    rng = np.random.default_rng(config.SEED + config.SID_OFFSETS[sid])
    E = rng.uniform(*config.E_RANGE, size=N).round(2)
    p_mx = rng.uniform(*config.PMAX_RANGE, size=N).round(2)

    if sid == 'S2':
        n_concentrated = int(0.8 * N)
        arrival = np.zeros(N, dtype=int)
        arrival[:n_concentrated] = 18
        arrival[n_concentrated:] = rng.integers(0, 6, size=N - n_concentrated)
        rng.shuffle(arrival)
        departure = np.minimum(arrival + rng.integers(6, 12, size=N), T)
    else:
        arrival = rng.integers(0, 8, size=N)
        departure = np.minimum(arrival + rng.integers(8, 22, size=N), T)

    T_i = [list(range(int(arrival[k]), int(departure[k]))) for k in range(N)]

    # Factibilidad: E_k <= 0.9 * |T^k| * p_max_k * Delta_t
    for k in range(N):
        max_E = 0.9 * len(T_i[k]) * p_mx[k] * Delta_t
        if E[k] > max_E:
            E[k] = round(max_E, 2)

    p_max_mat = np.zeros((N, T))
    for k in range(N):
        for t in T_i[k]:
            p_max_mat[k, t] = p_mx[k]

    return {
        'sid': sid, 'N': N, 'T': T, 'Delta_t': Delta_t,
        'E': E, 'p_max': p_max_mat, 'arrival': arrival, 'departure': departure,
        'T_i': T_i, 'c': tou, 'C': np.full(T, config.CAP_BY_SCENARIO[sid]),
    }
