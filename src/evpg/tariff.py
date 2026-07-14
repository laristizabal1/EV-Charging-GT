"""Tarifa eléctrica por tiempo de uso (TOU)."""
import numpy as np

from . import config


def build_tou(T_=None):
    """Construye el vector de precios c(t) por franja horaria.

    Franjas: valle (0.08 $/kWh), llano (0.14 $/kWh), pico (0.22 $/kWh).
    """
    T_ = config.T if T_ is None else T_
    c = np.empty(T_)
    for t in range(T_):
        if 9 <= t <= 19:
            c[t] = 0.22
        elif (6 <= t <= 8) or (20 <= t <= 21):
            c[t] = 0.14
        else:
            c[t] = 0.08
    return c
