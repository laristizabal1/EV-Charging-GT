"""Tests de invariantes del sistema: no verifican optimalidad numérica
(eso lo hace scripts/run_experiments.py contra el paper), sino que el
código respeta las propiedades que la formulación exige por construcción.
"""
import numpy as np
import pytest

from evpg import config
from evpg.tariff import build_tou
from evpg.indexer import EVIndexer
from evpg.scenarios import generate_scenario
from evpg.baselines import run_uncoordinated
from evpg.metrics import compute_metrics


def test_build_tou_franjas():
    tou = build_tou(24)
    assert tou[10] == pytest.approx(0.22)   # hora pico
    assert tou[7] == pytest.approx(0.14)    # hora llano
    assert tou[2] == pytest.approx(0.08)    # hora valle
    assert len(tou) == 24


def test_ev_indexer_roundtrip():
    T_i = [[0, 1, 2], [5, 6], [10]]
    idx = EVIndexer(T_i)
    assert idx.n_total == 6
    assert idx.slot_idx(0, 0) == 0
    assert idx.slot_idx(0, 2) == 2
    assert idx.slot_idx(1, 5) == 3
    assert idx.slot_idx(2, 10) == 5


@pytest.mark.parametrize("sid", config.SCENARIOS)
def test_scenario_feasibility(sid):
    """Por construcción, E_k debe ser alcanzable dentro de la ventana con margen del 10%."""
    scen = generate_scenario(sid)
    for k in range(scen['N']):
        window = len(scen['T_i'][k])
        p_max_k = scen['p_max'][k].max() if window else 0.0
        max_E = 0.9 * window * p_max_k * scen['Delta_t']
        assert scen['E'][k] <= max_E + 1e-6


@pytest.mark.parametrize("sid", config.SCENARIOS)
def test_uncoordinated_respects_power_limits(sid):
    scen = generate_scenario(sid)
    res = run_uncoordinated(scen)
    p = res['p_final']
    assert np.all(p >= -1e-9)
    assert np.all(p <= scen['p_max'] + 1e-9)

    metrics = compute_metrics(p, scen)
    # UNC debería completar casi toda la demanda (existe margen del 10% por construcción)
    assert np.all(metrics['fulfillment'] > 0.99)
