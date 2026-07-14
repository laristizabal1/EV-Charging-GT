"""Indexador EV -> vector global de decisión."""
import numpy as np


class EVIndexer:
    """Mapeo (k, t) <-> índice global j en [0, n_total)."""

    def __init__(self, T_i):
        self.N = len(T_i)
        self.T_i = [list(ti) for ti in T_i]
        self.num_strategies = [len(ti) for ti in self.T_i]
        self.starts = np.cumsum([0] + self.num_strategies[:-1]).astype(int)
        self.n_total = int(sum(self.num_strategies))
        self._slot_pos = [{t: i for i, t in enumerate(self.T_i[k])}
                           for k in range(self.N)]

    def slot_idx(self, k, t):
        return self.starts[k] + self._slot_pos[k][t]
