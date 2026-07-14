"""Función de fitness y restricción acoplada de capacidad."""
import numpy as np

from . import config


def make_fitness(scen, indexer):
    """Retorna la función f: x -> f(x) requerida por popgames."""
    c_tou = scen['c']
    dt = scen['Delta_t']
    alpha = config.ALPHA
    starts = indexer.starts
    slot_pos_list = indexer._slot_pos

    def fitness(x):
        x_f = x.flatten()
        f = np.zeros(indexer.n_total, dtype=np.float64)
        for k in range(indexer.N):
            base = starts[k]
            for t, pos in slot_pos_list[k].items():
                g = base + pos
                f[g] = -(c_tou[t] + 2.0 * alpha * x_f[g]) * dt
        return f.reshape(-1, 1)
    return fitness


def build_A_ineq(scen, indexer):
    """Construye A x <= b para sum_k x_k^t <= C(t)."""
    T_ = scen['T']
    A = np.zeros((T_, indexer.n_total), dtype=np.float64)
    for k in range(indexer.N):
        base = indexer.starts[k]
        for t, pos in indexer._slot_pos[k].items():
            A[t, base + pos] = 1.0
    b = scen['C'].astype(np.float64).copy()
    return A, b
