"""Métodos de referencia: UNC (sin coordinación), OPT (centralizado) y MPC."""
import casadi as ca
import numpy as np

from . import config


def run_uncoordinated(scen):
    """UNC: cada EV carga a p_max desde su llegada hasta completar E_k."""
    N_, T_, dt = scen['N'], scen['T'], scen['Delta_t']
    p = np.zeros((N_, T_))
    for k in range(N_):
        E_rem = scen['E'][k]
        for t in scen['T_i'][k]:
            if E_rem <= 1e-9:
                break
            p[k, t] = min(scen['p_max'][k, t], E_rem / dt)
            E_rem -= p[k, t] * dt
    cost = float(np.sum(scen['c'][None, :] * p + config.ALPHA * p ** 2) * dt)
    return {'p_final': p, 'cost_total': cost}


def run_opt(scen):
    """OPT: problema convexo centralizado de referencia, resuelto con CasADi + IPOPT."""
    N_, T_, dt = scen['N'], scen['T'], scen['Delta_t']
    opti = ca.Opti()
    P = opti.variable(N_, T_)
    J = 0
    for k in range(N_):
        for t in range(T_):
            J += scen['c'][t] * P[k, t] + config.ALPHA * P[k, t] ** 2
    opti.minimize(J)

    cap_cons = []
    for t in range(T_):
        ct = ca.sum1(P[:, t]) <= scen['C'][t]
        opti.subject_to(ct)
        cap_cons.append(ct)
    for k in range(N_):
        for t in range(T_):
            if t in scen['T_i'][k]:
                opti.subject_to(P[k, t] >= 0)
                opti.subject_to(P[k, t] <= scen['p_max'][k, t])
            else:
                opti.subject_to(P[k, t] == 0)
        opti.subject_to(ca.sum2(P[k, :]) * dt >= scen['E'][k])

    opti.solver('ipopt', {'print_time': 0}, {'print_level': 0})
    sol = opti.solve()
    p = np.array(sol.value(P)).reshape(N_, T_)
    lam = np.array([float(sol.value(opti.dual(c))) for c in cap_cons])
    cost = float(np.sum(scen['c'][None, :] * p + config.ALPHA * p ** 2) * dt)
    return {'p_final': p, 'lambda_opt': lam, 'cost_total': cost}


def _solve_mpc_window(t_now, connected, horizon, scen, E_rem):
    dt = scen['Delta_t']
    c, C = scen['c'], scen['C']
    H = len(horizon)
    opti = ca.Opti()
    P = opti.variable(len(connected), H)
    s_dem = opti.variable(len(connected))
    s_cap = opti.variable(H)
    J = 0
    for ki in range(len(connected)):
        for j, t in enumerate(horizon):
            J += c[t] * P[ki, j] + config.ALPHA * P[ki, j] ** 2
    J = J + config.MPC_RHO_DEM * ca.sum1(s_dem) + config.MPC_RHO_CAP * ca.sum1(s_cap)

    for ki, i in enumerate(connected):
        for j, t in enumerate(horizon):
            opti.subject_to(P[ki, j] >= 0)
            opti.subject_to(P[ki, j] <= scen['p_max'][i, t])

    for ki, i in enumerate(connected):
        valid = [j for j, t in enumerate(horizon) if t < scen['departure'][i]]
        if valid and E_rem[i] > 1e-9:
            opti.subject_to(ca.sum2(P[ki, valid]) * dt + s_dem[ki] >= E_rem[i])
            opti.subject_to(s_dem[ki] >= 0)
        else:
            opti.subject_to(s_dem[ki] == 0)

    cap_cons = []
    for j, t in enumerate(horizon):
        ct = ca.sum1(P[:, j]) <= C[t] + s_cap[j]
        opti.subject_to(ct)
        opti.subject_to(s_cap[j] >= 0)
        cap_cons.append(ct)

    opti.minimize(J)
    opti.solver('ipopt', {'print_time': 0}, {'print_level': 0})
    sol = opti.solve()
    pw = np.array(sol.value(P)).reshape(len(connected), H)
    lam0 = 0.0
    try:
        lam0 = float(sol.value(opti.dual(cap_cons[0])))
    except Exception:
        pass
    return pw, lam0


def run_mpc(scen, H=None):
    """MPC centralizado con horizonte rodante H (receding-horizon), restricciones suavizadas."""
    H = config.MPC_HORIZON if H is None else H
    N_, T_, dt = scen['N'], scen['T'], scen['Delta_t']
    E_rem = scen['E'].copy()
    p_applied = np.zeros((N_, T_))
    lam_applied = np.zeros(T_)
    for t_now in range(T_):
        connected = [i for i in range(N_)
                     if scen['arrival'][i] <= t_now < scen['departure'][i]
                     and E_rem[i] > 1e-6]
        if not connected:
            continue
        H_eff = min(H, T_ - t_now)
        horizon = list(range(t_now, t_now + H_eff))
        try:
            pw, lam0 = _solve_mpc_window(t_now, connected, horizon, scen, E_rem)
        except RuntimeError:
            pw = np.zeros((len(connected), H_eff))
            for ki, i in enumerate(connected):
                pw[ki, 0] = min(scen['p_max'][i, t_now], scen['C'][t_now] / len(connected))
            lam0 = 0.0
        for ki, i in enumerate(connected):
            p_applied[i, t_now] = max(0.0, pw[ki, 0])
            E_rem[i] = max(0.0, E_rem[i] - p_applied[i, t_now] * dt)
        lam_applied[t_now] = lam0
    cost = float(np.sum(scen['c'][None, :] * p_applied + config.ALPHA * p_applied ** 2) * dt)
    return {'p_final': p_applied, 'lambda_mpc': lam_applied,
            'cost_total': cost, 'horizon': H}
