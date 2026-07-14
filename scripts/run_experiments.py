"""Reproduce Tabla II, Tabla III y las Figuras 2-6: corre UNC, OPT, MPC,
PG-GNE offline y PG-GNE online sobre los tres escenarios (S1, S2, S3),
guarda los resultados en results/results_final.pkl y las figuras en
results/figures/.

Uso:
    python scripts/run_experiments.py
"""
import os
import pickle
import time
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from evpg import config
from evpg.scenarios import generate_scenario
from evpg.baselines import run_uncoordinated, run_opt, run_mpc
from evpg.pg_gne import run_pg_gne, run_pg_gne_online
from evpg.metrics import compute_metrics, verify_kkt
from evpg import report, plotting

RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    results = {}

    for sid in config.SCENARIOS:
        print('=' * 60)
        print(f'  Escenario {sid}')
        print('=' * 60)

        scen = generate_scenario(sid)
        print(f'  SUM(E) = {scen["E"].sum():.1f} kWh, C = {scen["C"][0]:.0f} kW')

        t0 = time.perf_counter()
        res_unc = run_uncoordinated(scen)
        m_unc = compute_metrics(res_unc['p_final'], scen)
        print(f'\n  UNC   ({1000 * (time.perf_counter() - t0):.0f} ms): '
              f'J={m_unc["cost_total"]:.2f}, pico={m_unc["peak_power"]:.2f} kW, '
              f'violacion={m_unc["capacity_violation"]:.4f} kWh')

        t0 = time.perf_counter()
        res_opt = run_opt(scen)
        m_opt = compute_metrics(res_opt['p_final'], scen)
        print(f'  OPT   ({1000 * (time.perf_counter() - t0):.0f} ms): '
              f'J={m_opt["cost_total"]:.2f}, pico={m_opt["peak_power"]:.2f} kW, '
              f'cumpl_avg={100 * m_opt["fulfillment"].mean():.2f}%')

        t0 = time.perf_counter()
        res_mpc = run_mpc(scen)
        m_mpc = compute_metrics(res_mpc['p_final'], scen)
        print(f'  MPC   ({1000 * (time.perf_counter() - t0):.0f} ms): '
              f'J={m_mpc["cost_total"]:.2f}, pico={m_mpc["peak_power"]:.2f} kW, '
              f'cumpl_avg={100 * m_mpc["fulfillment"].mean():.2f}%')

        print('  PG-GNE (corriendo...):')
        res_gne = run_pg_gne(scen, x_opt=res_opt['p_final'],
                              J_opt=m_opt['cost_total'], verbose=True)
        m_gne = compute_metrics(res_gne['p_final'], scen)
        print(f'  PG-GNE ({res_gne["wall_time"]:.1f} s): '
              f'T_conv={res_gne["T_conv"]}, conv={res_gne["converged"]} '
              f'({res_gne["conv_reason"]})')
        print(f'           J={m_gne["cost_total"]:.2f}, pico={m_gne["peak_power"]:.2f} kW, '
              f'cumpl_avg={100 * m_gne["fulfillment"].mean():.2f}%')

        kkt = verify_kkt(res_gne['p_final'], res_opt['p_final'],
                          res_gne['lam_cap'], res_opt['lambda_opt'],
                          m_gne['cost_total'], m_opt['cost_total'], scen['C'])
        print(f'\n  KKT:  gap_J={kkt["gap_cost_pct"]:+.4f}%, '
              f'CS={kkt["cs_gne"]:.4f}, match={kkt["kkt_match"]}')

        res_gne_on = run_pg_gne_online(scen, H=config.MPC_HORIZON)
        m_gne_on = compute_metrics(res_gne_on['p_final'], scen)
        gap_on = 100 * (m_gne_on['cost_total'] - m_opt['cost_total']) / m_opt['cost_total']
        print(f'  GNE-on ({config.MPC_HORIZON}h): J={m_gne_on["cost_total"]:.2f}, '
              f'gap={gap_on:+.4f}%, pico={m_gne_on["peak_power"]:.2f} kW')

        results[sid] = {
            'sid': sid, 'scen': scen,
            'unc': res_unc, 'orc': res_opt, 'mpi': res_mpc,
            'gne': res_gne, 'gne_on': res_gne_on,
            'm_unc': m_unc, 'm_orc': m_opt, 'm_mpi': m_mpc,
            'm_gne': m_gne, 'm_gne_on': m_gne_on,
            'kkt': kkt,
        }

    with open(os.path.join(RESULTS_DIR, 'results_final.pkl'), 'wb') as f:
        pickle.dump(results, f)
    print('\nresults_final.pkl guardado en results/')

    print('\n' + '#' * 90)
    print('Tabla III — métricas por método y escenario')
    print('#' * 90)
    report.print_summary_table(results)

    print('\n' + '#' * 90)
    print('Tabla II — verificación KKT (PG-GNE offline vs OPT)')
    print('#' * 90)
    report.print_kkt_table(results)

    print('\nGenerando figuras en results/figures/ ...')
    plotting.plot_aggregate_profiles(results, os.path.join(FIGURES_DIR, 'fig_profiles.png'))
    plotting.plot_kkt_duals(results, os.path.join(FIGURES_DIR, 'fig_kkt_duals.png'))
    plotting.plot_convergence(results, os.path.join(FIGURES_DIR, 'fig_ode_convergence.png'))
    plotting.plot_cost_gap_bars(results, os.path.join(FIGURES_DIR, 'fig_gap_bars.png'))
    plotting.plot_cost_per_ev(results, os.path.join(FIGURES_DIR, 'fig_cost_per_ev.png'))
    print('Listo.')

    return results


if __name__ == '__main__':
    main()
