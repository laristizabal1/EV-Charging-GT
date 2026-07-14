"""Figuras del artículo: TOU, escenarios, perfiles agregados, KKT, convergencia,
brechas de costo y costo individual por EV.

Cada función recibe el diccionario ``results`` producido por
``scripts/run_experiments.py`` y, opcionalmente, una ruta de guardado.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from . import config

plt.rcParams.update({
    'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3,
    'axes.spines.top': False, 'axes.spines.right': False,
    'figure.dpi': 110, 'savefig.dpi': 150, 'savefig.bbox': 'tight',
})

# Paleta por método
COL_UNC, COL_ORC, COL_MPI, COL_GNE = '#a07060', '#7a5d9c', '#3aa6c4', '#1f5d8a'
COL_GNE_ON = '#2ca02c'  # PG-GNE online (H=6)


def plot_tou(tou, save_path=None):
    """Franjas horarias de la tarifa TOU (valle/llano/pico)."""
    T = len(tou)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.step(range(T), tou, where='post', color='black', lw=1.8)
    ax.fill_between(range(T), 0, tou, where=tou <= 0.1, step='post',
                    color='#c8e6c8', alpha=0.6, label='Valle')
    ax.fill_between(range(T), 0, tou, where=(tou > 0.1) & (tou < 0.2), step='post',
                    color='#fdecb0', alpha=0.6, label='Llano')
    ax.fill_between(range(T), 0, tou, where=tou >= 0.2, step='post',
                    color='#f4b6b6', alpha=0.6, label='Pico')
    ax.set_xlabel('hora del día')
    ax.set_ylabel(r'$c(t)$ [\$/kWh]')
    ax.set_xlim(0, T)
    ax.legend(loc='upper left', ncol=3, fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    return fig


def plot_scenarios(scenarios_by_sid, save_path=None):
    """Ventanas de disponibilidad de los EVs por escenario (barras horizontales)."""
    sids = list(scenarios_by_sid.keys())
    fig, axs = plt.subplots(1, len(sids), figsize=(13, 3.5))
    if len(sids) == 1:
        axs = [axs]
    cmap = plt.cm.plasma
    for ax, sid in zip(axs, sids):
        scen = scenarios_by_sid[sid]
        N, T = scen['N'], scen['T']
        for k in range(N):
            if scen['T_i'][k]:
                a, d = scen['T_i'][k][0], scen['T_i'][k][-1] + 1
                ax.barh(k, d - a, left=a, height=0.7,
                        color=cmap(scen['E'][k] / config.E_RANGE[1]),
                        edgecolor='black', lw=0.4)
                ax.text(a + 0.2, k, f'{int(scen["E"][k])}', va='center', fontsize=8)
        ax.set_xlabel('hora')
        ax.set_xlim(0, T)
        ax.set_xticks(range(0, T + 1, 6))
        ax.set_title(f'{sid}: $C$={config.CAP_BY_SCENARIO[sid]} kW')
    axs[0].set_ylabel('EV $i$')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    return fig


def plot_aggregate_profiles(results, save_path=None):
    """Perfil de potencia agregada por método y escenario, vs capacidad C(t)."""
    T = config.T
    hours = np.arange(T) + 0.5
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 8), sharex=True)
    mk_every = 3

    for ax, sid in zip(axs, config.SCENARIOS):
        r = results[sid]
        C = r['scen']['C']

        ax.fill_between(np.arange(T), 0, C, step='post', color='#f0f0f0', alpha=0.5)
        ax.step(hours, C, where='mid', color='dimgray', ls=':', lw=1.0,
                label='$C(t)$' if ax is axs[0] else None)

        ax.step(hours, r['unc']['p_final'].sum(0), where='mid',
                color=COL_UNC, ls=':', lw=1.2, alpha=0.7,
                label='UNC' if ax is axs[0] else None)

        y_opt = r['orc']['p_final'].sum(0)
        ax.step(hours, y_opt, where='mid',
                color=COL_ORC, ls='-', lw=2.8, alpha=0.45,
                label='OPT' if ax is axs[0] else None)
        ax.plot(hours[::mk_every], y_opt[::mk_every],
                's', color=COL_ORC, ms=5, zorder=5)

        y_gne = r['gne']['p_final'].sum(0)
        ax.step(hours, y_gne, where='mid',
                color=COL_GNE, ls='--', lw=1.6,
                label='PG-GNE offline' if ax is axs[0] else None)
        ax.plot(hours[1::mk_every], y_gne[1::mk_every],
                'o', color=COL_GNE, ms=4.5, zorder=5)

        y_mpc = r['mpi']['p_final'].sum(0)
        ax.step(hours, y_mpc, where='mid',
                color=COL_MPI, ls='-', lw=2.5, alpha=0.45,
                label='MPC (H=6)' if ax is axs[0] else None)
        ax.plot(hours[::mk_every], y_mpc[::mk_every],
                '^', color=COL_MPI, ms=5, zorder=5)

        y_on = r['gne_on']['p_final'].sum(0)
        ax.step(hours, y_on, where='mid',
                color=COL_GNE_ON, ls='--', lw=1.6,
                label='PG-GNE online (H=6)' if ax is axs[0] else None)
        ax.plot(hours[1::mk_every], y_on[1::mk_every],
                'D', color=COL_GNE_ON, ms=4, zorder=5)

        ax.set_ylabel(f'{sid}\n$\\sum_k p_k$ [kW]')

    axs[0].legend(loc='upper left', ncol=3, fontsize=8, framealpha=0.95,
                  handlelength=2.5)
    axs[-1].set_xlabel('hora del día')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    return fig


def plot_kkt_duals(results, save_path=None):
    """Multiplicadores de capacidad: lambda*_OPT vs q*_GNE, por escenario."""
    T = config.T
    fig, axs = plt.subplots(3, 1, figsize=(7, 7), sharex=True)
    for ax, sid in zip(axs, config.SCENARIOS):
        r = results[sid]
        k = r['kkt']
        ax.step(range(T), k['lam_opt'], where='post', color=COL_ORC, lw=1.8,
                label=r'$\lambda^*_{\rm OPT}$' if ax is axs[0] else None)
        ax.step(range(T), k['lam_gne'], where='post', color=COL_GNE, lw=1.4, ls='--',
                label=r'$q^*_{[0:T]}$' if ax is axs[0] else None)
        ax.set_ylabel(f'{sid}\n$\\lambda(t)$')
        ax.set_title(f'gap_J = {k["gap_cost_pct"]:+.3f}%', loc='right',
                     fontsize=9, color='gray')

    axs[0].legend(loc='upper left')
    axs[-1].set_xlabel('hora del día')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    return fig


def plot_convergence(results, save_path=None):
    """Convergencia de la dinámica EDM-PDM: J(tau) vs J_OPT, escala log."""
    fig, axs = plt.subplots(3, 1, figsize=(7, 6), sharex=True)

    for ax, sid in zip(axs, config.SCENARIOS):
        r = results[sid]
        gne = r['gne']
        ct = gne['cost_trajectory']
        ts = np.array([p[0] for p in ct])
        Js = np.array([p[1] for p in ct])
        J_opt = r['m_orc']['cost_total']

        mask = ts > 0
        ts_plot, Js_plot = ts[mask], Js[mask]

        ax.plot(ts_plot, Js_plot, color=COL_GNE, lw=1.8,
                label='$J(\\tau)$ EDM-PDM' if ax is axs[0] else None)
        ax.axhline(J_opt, color=COL_ORC, ls='--', lw=1.2,
                   label='$J_{\\mathrm{OPT}}$' if ax is axs[0] else None)

        if gne['converged'] and gne['T_conv'] > 0:
            ax.axvline(gne['T_conv'], color='gray', ls=':', lw=0.9, alpha=0.7)
            y_lbl = J_opt + (Js_plot[0] - J_opt) * 0.08
            ax.text(gne['T_conv'] * 1.15, y_lbl,
                    f'$T_{{\\mathrm{{conv}}}}={gne["T_conv"]:.1f}$',
                    fontsize=8, color='gray', va='bottom')

        gap_fin = abs(Js[-1] - J_opt) / max(abs(J_opt), 1e-12) * 100
        C = results[sid]['scen']['C'][0]
        ax.set_ylabel(f'{sid}  ($C$={C:.0f} kW)\n$J(\\tau)$ [\\$]', fontsize=9)
        ax.text(0.97, 0.90, f'gap$_{{\\mathrm{{final}}}}$ = {gap_fin:.6f}%',
                transform=ax.transAxes, ha='right', va='top', fontsize=8,
                bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='gray', alpha=0.85))

        ax.set_xscale('log')
        ax.set_xlim(ts_plot[0], ts_plot[-1])

    axs[0].legend(loc='upper right', fontsize=9, framealpha=0.9)
    axs[-1].set_xlabel('tiempo de integración $\\tau$ (escala log)', fontsize=10)
    fig.suptitle('Convergencia de la dinámica EDM-PDM al GNE', fontsize=11)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    return fig


def plot_cost_gap_bars(results, save_path=None):
    """Brecha de costo respecto al óptimo: panel UNC vs panel de métodos coordinados."""
    gap_unc = [100 * (results[sid]['m_unc']['cost_total'] - results[sid]['m_orc']['cost_total'])
               / results[sid]['m_orc']['cost_total'] for sid in config.SCENARIOS]
    max_unc = max(gap_unc)

    methods_coord = [
        ('MPC (H=6)', COL_MPI, 'm_mpi'),
        ('PG-GNE online (H=6)', COL_GNE_ON, 'm_gne_on'),
        ('PG-GNE offline', COL_GNE, 'm_gne'),
    ]

    x = np.arange(len(config.SCENARIOS))

    fig = plt.figure(figsize=(9, 4.2))
    gs = GridSpec(1, 2, width_ratios=[1, 3.2], wspace=0.35, figure=fig)
    ax_unc = fig.add_subplot(gs[0])
    ax_main = fig.add_subplot(gs[1])

    bars_u = ax_unc.bar(x, gap_unc, 0.5, color=COL_UNC, edgecolor='black', lw=0.5)
    for bar, g in zip(bars_u, gap_unc):
        ax_unc.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f'{g:.1f}%', ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax_unc.set_xticks(x)
    ax_unc.set_xticklabels(config.SCENARIOS, fontsize=9)
    ax_unc.set_ylabel('gap vs OPT [%]', fontsize=9.5)
    ax_unc.set_ylim(0, max_unc * 1.18)
    ax_unc.set_title('UNC\n(sin coordinación)', fontsize=9.5, color=COL_UNC, fontweight='bold')

    w = 0.22
    for i, (name, col, mk) in enumerate(methods_coord):
        gaps = [100 * (results[sid][mk]['cost_total'] - results[sid]['m_orc']['cost_total'])
                / results[sid]['m_orc']['cost_total']
                for sid in config.SCENARIOS]
        bars = ax_main.bar(x + (i - 1) * w, gaps, w, label=name,
                            color=col, edgecolor='black', lw=0.5)
        for bar, g in zip(bars, gaps):
            if g > 0.05:
                ax_main.text(bar.get_x() + bar.get_width() / 2,
                             bar.get_height() + 0.06,
                             f'{g:.2f}%', ha='center', va='bottom', fontsize=8)
            else:
                ax_main.text(bar.get_x() + bar.get_width() / 2,
                             0.08, '≈0%', ha='center', va='bottom',
                             fontsize=7.5, color=col, fontweight='bold')

    ax_main.set_xticks(x)
    ax_main.set_xticklabels([f'{s}  ($C$={config.CAP_BY_SCENARIO[s]:.0f} kW)' for s in config.SCENARIOS],
                             fontsize=9)
    ax_main.set_ylabel('gap vs OPT [%]', fontsize=9.5)
    ax_main.set_ylim(0, 6.2)
    ax_main.set_title('Métodos coordinados', fontsize=9.5, fontweight='bold')
    ax_main.legend(loc='upper right', fontsize=8.5, framealpha=0.92)

    fig.suptitle('Brecha de costo respecto al óptimo centralizado', fontsize=11.5,
                 fontweight='bold', y=1.01)
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    return fig


def plot_cost_per_ev(results, save_path=None):
    """Costo individual J_k por EV, ordenado por demanda, para cada método y escenario."""
    N = config.N
    fig, axs = plt.subplots(3, 1, figsize=(7.5, 8), sharex=True)
    methods_plot = [
        ('orc', 'OPT', COL_ORC),
        ('mpi', 'MPC (H=6)', COL_MPI),
        ('gne_on', 'PG-GNE online', COL_GNE_ON),
        ('gne', 'PG-GNE offline', COL_GNE),
    ]

    for ax, sid in zip(axs, config.SCENARIOS):
        r = results[sid]
        scen = r['scen']
        order = np.argsort(scen['E'])
        width = 0.20

        for j, (mk, name, color) in enumerate(methods_plot):
            p = r[mk]['p_final']
            cost_k = (scen['c'][None, :] * p + config.ALPHA * p ** 2).sum(1) * scen['Delta_t']
            offset = (j - 1.5) * width
            ax.bar(np.arange(N) + offset, cost_k[order], width=width,
                   color=color, label=name if ax is axs[0] else None,
                   edgecolor='black', lw=0.3)

        ax.set_ylabel(rf'{sid}' + '\n' + r'$J_k$ [\$]')
        ax.set_xticks(range(N))
        ax.set_xticklabels([f'{scen["E"][i]:.1f}' for i in order], fontsize=8)

    axs[0].legend(loc='upper left', ncol=2, fontsize=9)
    axs[-1].set_xlabel(r'EVs ordenados por demanda $E_k$ [kWh]')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    return fig
