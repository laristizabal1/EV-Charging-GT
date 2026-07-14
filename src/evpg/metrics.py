"""Métricas de desempeño y verificación de optimalidad (KKT)."""
import numpy as np

from . import config


def compute_metrics(p, scen):
    """Costo total, pico agregado, violación de capacidad, cumplimiento e índice de Jain."""
    dt = scen['Delta_t']
    cost = float(np.sum(scen['c'][None, :] * p + config.ALPHA * p ** 2) * dt)
    peak = float(np.max(p.sum(0)))
    viol = float(np.sum(np.maximum(p.sum(0) - scen['C'], 0.0)) * dt)
    fulfillment = (p.sum(1) * dt) / np.maximum(scen['E'], 1e-9)
    cost_per_ev = (scen['c'][None, :] * p + config.ALPHA * p ** 2).sum(1) * dt
    if cost_per_ev.sum() > 1e-9:
        jain = float(cost_per_ev.sum() ** 2 / (len(cost_per_ev) * (cost_per_ev ** 2).sum()))
    else:
        jain = 1.0
    return {'cost_total': cost, 'peak_power': peak,
            'capacity_violation': viol, 'fulfillment': fulfillment,
            'jain_index': jain}


def verify_kkt(p_gne, p_opt, lam_gne, lam_opt, J_gne, J_opt, C):
    """Compara los multiplicadores de capacidad del PG-GNE offline contra OPT."""
    abs_diff = float(np.linalg.norm(lam_opt - lam_gne))
    denom = max(float(np.linalg.norm(lam_opt)),
                float(np.linalg.norm(lam_gne)), 1e-3)
    rel = abs_diff / denom
    dp_frob = float(np.linalg.norm(p_gne - p_opt))
    gap_pct = 100.0 * (J_gne - J_opt) / max(abs(J_opt), 1e-12)
    cs_gne = float(np.max(np.abs(lam_gne * (C - p_gne.sum(0)))))
    kkt_match = (abs(gap_pct) < 2.0) and (cs_gne < 0.1)
    return {'lam_opt': lam_opt, 'lam_gne': lam_gne,
            'norm_diff': abs_diff, 'rel_err': rel,
            'p_diff_frob': dp_frob, 'gap_cost_pct': gap_pct,
            'cs_gne': cs_gne, 'kkt_match': kkt_match}
