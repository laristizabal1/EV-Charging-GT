"""Tablas de texto: resumen de métodos por escenario y verificación KKT."""
import numpy as np

from . import config

METHODS = [
    ('m_unc', 'UNC'),
    ('m_orc', 'OPT'),
    ('m_mpi', 'MPC (H=6)'),
    ('m_gne_on', 'PG-GNE online'),
    ('m_gne', 'PG-GNE offline'),
]


def print_summary_table(results):
    """Tabla III del artículo: J, pico, violación, cumplimiento, Jain y gap vs OPT."""
    print(f'{"Esc":<4} {"Método":<16} {"J [$]":>8} {"Pico [kW]":>10} '
          f'{"Viol [kWh]":>11} {"Cumpl [%]":>10} {"Jain":>7} {"gap_OPT [%]":>11}')
    print('─' * 90)
    for sid in config.SCENARIOS:
        r = results[sid]
        J_opt = r['m_orc']['cost_total']
        for mk, name in METHODS:
            m = r[mk]
            cumpl = 100 * np.mean(m['fulfillment'])
            gap = 100 * (m['cost_total'] - J_opt) / J_opt
            gap_str = f'{gap:+.4f}' if name != 'OPT' else '  -- '
            print(f'{sid:<4} {name:<16} {m["cost_total"]:>8.2f} {m["peak_power"]:>10.2f} '
                  f'{m["capacity_violation"]:>11.4f} {cumpl:>9.1f} {m["jain_index"]:>7.4f} '
                  f'{gap_str:>11}')
        print('─' * 90)


def print_kkt_table(results):
    """Tabla II del artículo: verificación KKT del PG-GNE offline contra OPT."""
    print(f'{"Esc":<4} {"T_conv":>7} {"reason":<10} {"gap_J [%]":>10} '
          f'{"CS_GNE":>10} {"||dλ||":>9} {"||dp||_F":>9} {"match":>6}')
    print('─' * 75)
    for sid in config.SCENARIOS:
        r = results[sid]
        k = r['kkt']
        gne = r['gne']
        match = 'sí' if k['kkt_match'] else 'no'
        print(f'{sid:<4} {gne["T_conv"]:>7.1f} {gne["conv_reason"]:<10} '
              f'{k["gap_cost_pct"]:>+10.4f} {k["cs_gne"]:>10.4f} '
              f'{k["norm_diff"]:>9.4f} {k["p_diff_frob"]:>9.4f}   {match}')
