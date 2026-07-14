"""Algoritmo PG-GNE: dinámica acoplada EDM-PDM sobre popgames."""
import time

import numpy as np
from popgames import (PopulationGame, PayoffMechanism,
                       PoissonRevisionProcess, Simulator)
from popgames.revision_protocol import Smith

from . import config
from .indexer import EVIndexer
from .fitness import make_fitness, build_A_ineq
from .payoff import make_pdm_maps


def run_pg_gne(scen, x_opt=None, J_opt=None, verbose=True):
    """
    Resuelve el GNE mediante la dinámica determinista EDM-PDM de popgames.

    Usa Simulator.integrate_edm_pdm() con scipy.solve_ivp (Radau).
    Límite de población grande: convergencia asintótica al GNE único
    bajo monotonía fuerte (alpha > 0).
    """
    N_ = scen['N']
    indexer = EVIndexer(scen['T_i'])
    n = indexer.n_total
    d = scen['T']

    fitness_fn = make_fitness(scen, indexer)
    A_ineq, b_ineq = build_A_ineq(scen, indexer)
    h_map, w_map = make_pdm_maps(fitness_fn, A_ineq, b_ineq)
    masses = [float(scen['E'][k] / (config.ETA * scen['Delta_t']))
              for k in range(N_)]

    population_game = PopulationGame(
        num_populations=N_,
        num_strategies=indexer.num_strategies,
        fitness_function=fitness_fn,
        masses=masses,
        A_ineq=A_ineq,
        b_ineq=b_ineq,
    )
    payoff_mechanism = PayoffMechanism(
        h_map=h_map, n=n,
        w_map=w_map, d=d,
    )
    revision_processes = [
        PoissonRevisionProcess(
            Poisson_clock_rate=config.PG_CLOCK_RATE,
            revision_protocol=Smith(scale=config.PG_SMITH_SCALE),
        )
        for _ in range(N_)
    ]
    sim = Simulator(
        population_game=population_game,
        payoff_mechanism=payoff_mechanism,
        revision_processes=revision_processes,
        num_agents=[config._PG_NUM_AGENTS] * N_,
    )

    x0 = np.zeros((n, 1))
    for k in range(N_):
        sl = slice(indexer.starts[k],
                   indexer.starts[k] + indexer.num_strategies[k])
        x0[sl, 0] = masses[k] / indexer.num_strategies[k]

    t_eval = np.unique(np.concatenate([
        [0.0], np.logspace(-2, np.log10(config.PG_T_MAX), 80)
    ]))
    t_eval = np.clip(t_eval, 0.0, config.PG_T_MAX)

    t_start = time.perf_counter()
    sol = sim.integrate_edm_pdm(
        t_span=(0.0, config.PG_T_MAX), x0=x0,
        t_eval=list(t_eval), method='Radau',
        output_trajectory=True,
    )
    wall = time.perf_counter() - t_start

    x_final = sol.x[:, -1]
    q_final = sol.q[:, -1]

    p_final = np.zeros((N_, scen['T']))
    for k in range(N_):
        for t, pos in indexer._slot_pos[k].items():
            p_final[k, t] = x_final[indexer.starts[k] + pos]

    cost_trajectory = []
    for i in range(sol.x.shape[1]):
        x_i = sol.x[:, i]
        p_i = np.zeros((N_, scen['T']))
        for k in range(N_):
            for t, pos in indexer._slot_pos[k].items():
                p_i[k, t] = x_i[indexer.starts[k] + pos]
        J_i = float(np.sum(scen['c'][None, :] * p_i + config.ALPHA * p_i ** 2)
                    * scen['Delta_t'])
        cost_trajectory.append((sol.t[i], J_i))

    T_conv, conv_reason = config.PG_T_MAX, 'max_time'
    if J_opt is not None:
        for t_i, J_i in cost_trajectory:
            gap_i = 100.0 * abs(J_i - J_opt) / max(abs(J_opt), 1e-12)
            if gap_i < config.PG_EPS_COST_PCT:
                T_conv, conv_reason = t_i, 'gap_cost'
                break

    if verbose:
        J_fin = cost_trajectory[-1][1]
        gap = (100 * (J_fin - J_opt) / J_opt) if J_opt else float('nan')
        print(f'    EDM-PDM (Radau): {wall:.1f}s | '
              f'J={J_fin:.6f} | gap={gap:+.6f}% | T_conv={T_conv:.2f}')

    return {
        'p_final': p_final,
        'lam_cap': q_final,
        'x_final': x_final,
        'cost_trajectory': cost_trajectory,
        'T_conv': T_conv,
        'converged': (conv_reason != 'max_time'),
        'conv_reason': conv_reason,
        'wall_time': wall,
    }


def run_pg_gne_online(scen, H=None):
    """
    PG-GNE distribuido con horizonte rodante H (receding-horizon).

    Misma información que MPC: solo EVs conectados en t_now y H slots
    adelante. Usa integrate_edm_pdm (determinista) en cada slot.
    """
    H = config.MPC_HORIZON if H is None else H
    N_, T_, dt = scen['N'], scen['T'], scen['Delta_t']
    p_out = np.zeros((N_, T_))
    E_rem = scen['E'].copy().astype(float)

    for t_now in range(T_):
        connected = [k for k in range(N_)
                     if int(scen['arrival'][k]) <= t_now < int(scen['departure'][k])
                     and E_rem[k] > 1e-9]
        if not connected:
            continue

        horizon = [t for t in range(t_now, min(t_now + H, T_))
                   if any(int(scen['arrival'][k]) <= t < int(scen['departure'][k])
                          for k in connected)]
        if not horizon:
            continue

        Hs = len(horizon)
        slot_map = {t: j for j, t in enumerate(horizon)}

        T_i_loc, masses_loc = [], []
        for k in connected:
            avail = [slot_map[t] for t in horizon
                     if scen['arrival'][k] <= t < scen['departure'][k]]
            T_i_loc.append(avail)
            masses_loc.append(max(0., E_rem[k]) / (config.ETA * dt))
        masses_loc = np.array(masses_loc)

        active = [ki for ki in range(len(connected))
                  if len(T_i_loc[ki]) > 0 and masses_loc[ki] > 1e-9]
        if not active:
            continue

        T_i_act = [T_i_loc[ki] for ki in active]
        masses_act = masses_loc[active]
        idx = EVIndexer(T_i_act)
        n = idx.n_total
        tou_loc = scen['c'][np.array(horizon)]
        C_loc = scen['C'][np.array(horizon)]

        tl = tou_loc.copy()
        st_ = idx.starts[:]
        sp_ = idx._slot_pos[:]

        def fn(x, tl=tl, st_=st_, sp_=sp_, n_=n, dt_=dt):
            xf = x.flatten()
            f = np.zeros(n_)
            for k in range(len(T_i_act)):
                for t, pos in sp_[k].items():
                    f[st_[k] + pos] = -(tl[t] + 2 * config.ALPHA * xf[st_[k] + pos]) * dt_
            return f.reshape(-1, 1)

        A = np.zeros((Hs, n))
        for ki in range(len(T_i_act)):
            for t, pos in idx._slot_pos[ki].items():
                A[t, idx.starts[ki] + pos] = 1.0
        b = C_loc.copy()
        AT = A.T.copy()
        Ac = A.copy()
        bc = b.reshape(-1, 1).copy()
        fn_ = fn

        def h(q, x, f=fn_, AT_=AT):
            return f(x) - AT_ @ q

        def w(q, x, Ac_=Ac, bc_=bc):
            g = Ac_ @ x.reshape(-1, 1) - bc_
            return config.PG_PDM_TAU_B * (np.maximum(g, 0) - q * np.maximum(-g, 0))

        Na = len(active)
        if Na == 1:
            pg_s = PopulationGame(num_populations=1,
                                   num_strategies=idx.num_strategies,
                                   fitness_function=fn,
                                   masses=list(masses_act),
                                   A_ineq=A, b_ineq=b)
            pm_s = PayoffMechanism(h_map=h, n=n, w_map=w, d=Hs)
            rp_s = PoissonRevisionProcess(
                Poisson_clock_rate=config.PG_CLOCK_RATE,
                revision_protocol=Smith(scale=config.PG_SMITH_SCALE))
            sim_s = Simulator(population_game=pg_s, payoff_mechanism=pm_s,
                               revision_processes=rp_s, num_agents=config._PG_NUM_AGENTS)
        else:
            pg_s = PopulationGame(num_populations=Na,
                                   num_strategies=idx.num_strategies,
                                   fitness_function=fn,
                                   masses=list(masses_act),
                                   A_ineq=A, b_ineq=b)
            pm_s = PayoffMechanism(h_map=h, n=n, w_map=w, d=Hs)
            rp_s = [PoissonRevisionProcess(
                Poisson_clock_rate=config.PG_CLOCK_RATE,
                revision_protocol=Smith(scale=config.PG_SMITH_SCALE))
                for _ in range(Na)]
            sim_s = Simulator(population_game=pg_s, payoff_mechanism=pm_s,
                               revision_processes=rp_s,
                               num_agents=[config._PG_NUM_AGENTS] * Na)

        x0 = np.zeros((n, 1))
        for ki in range(Na):
            sl = slice(idx.starts[ki], idx.starts[ki] + idx.num_strategies[ki])
            x0[sl, 0] = masses_act[ki] / max(idx.num_strategies[ki], 1)

        sol = sim_s.integrate_edm_pdm(
            t_span=(0., 50.), x0=x0, method='Radau', output_trajectory=False)
        x_fin = sol.x.flatten()

        for ki_act, ki in enumerate(active):
            k = connected[ki]
            p_app = 0.
            if 0 in T_i_act[ki_act]:
                pos0 = T_i_act[ki_act].index(0)
                p_app = float(x_fin[idx.starts[ki_act] + pos0])
            p_out[k, t_now] = np.clip(p_app, 0., scen['p_max'][k, t_now])
            E_rem[k] = max(0., E_rem[k] - p_out[k, t_now] * dt)

    cost = float(np.sum(scen['c'][None, :] * p_out + config.ALPHA * p_out ** 2) * dt)
    return {'p_final': p_out, 'cost_total': cost}
