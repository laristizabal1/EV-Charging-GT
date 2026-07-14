# Coordinación distribuida de carga de EVs vía Juegos Poblacionales Generalizados de Nash (PG-GNE)

Implementación de un método distribuido para coordinar la carga de una flota de vehículos eléctricos (EVs) sujetos a una restricción compartida de capacidad de transformador. El problema se formula como un Juego Generalizado de Nash (GNE) de tipo poblacional: cada EV es una población cuya distribución estratégica evoluciona según la dinámica acoplada EDM-PDM (dinámica evolutiva de decisiones + mecanismo de payoff Lagrangiano), sobre el toolbox [`popgames`](https://github.com/Martinez-Piazuelo/popgames).

Se implementan y comparan cinco métodos sobre tres escenarios de congestión (S1, S2, S3):

- **UNC** — sin coordinación (cada EV carga a máxima potencia).
- **OPT** — óptimo centralizado (QP convexo, CasADi + IPOPT).
- **MPC** — control predictivo centralizado con horizonte rodante H=6.
- **PG-GNE offline** — planificación anticipada con información global desde t=0.
- **PG-GNE online** — despacho reactivo con horizonte rodante H=6, sin coordinador central.

## Estructura del repositorio

```
├── src/evpg/            paquete instalable: toda la lógica del sistema
│   ├── config.py         parámetros del sistema, del PG-GNE y del MPC
│   ├── tariff.py          tarifa eléctrica por tiempo de uso (TOU)
│   ├── indexer.py         indexador EV -> vector de decisión global
│   ├── scenarios.py       generación reproducible de escenarios
│   ├── fitness.py         función de fitness y restricción de capacidad
│   ├── payoff.py          mecanismo de payoff Lagrangiano (PDM)
│   ├── pg_gne.py          algoritmo PG-GNE (offline y online)
│   ├── baselines.py       UNC, OPT y MPC
│   ├── metrics.py         métricas de desempeño y verificación KKT
│   ├── report.py          tablas de texto (resumen y KKT)
│   └── plotting.py        figuras (perfiles, KKT, convergencia, brechas, costo por EV)
├── scripts/run_experiments.py   reproduce todos los resultados de punta a punta
├── notebooks/proyecto.ipynb     notebook original, como recorrido narrativo
├── tests/test_invariants.py     invariantes: factibilidad, límites de potencia, indexador
└── results/                     salida de scripts/run_experiments.py (figuras + pickle)
```

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`popgames` no está en PyPI — se instala directamente desde su repositorio ([Martinez-Piazuelo/popgames](https://github.com/Martinez-Piazuelo/popgames)), ya incluido en `requirements.txt`. `OPT` y `MPC` requieren CasADi con el solver IPOPT (incluido en el paquete `casadi` de PyPI).

## Uso

Reproducir todos los resultados (tablas + figuras) para los tres escenarios:

```bash
python scripts/run_experiments.py
```

Esto genera `results/results_final.pkl` y las figuras en `results/figures/`. También se puede usar el paquete directamente:

```python
from evpg import generate_scenario, run_pg_gne, run_opt, compute_metrics

scen = generate_scenario('S1')
res_opt = run_opt(scen)
res_gne = run_pg_gne(scen, J_opt=res_opt['cost_total'])
print(compute_metrics(res_gne['p_final'], scen))
```

## Tests

```bash
pytest
```

Verifican invariantes estructurales (factibilidad de escenarios, límites de potencia, indexador EV↔vector global) — no reemplazan la validación numérica completa, que se obtiene corriendo `scripts/run_experiments.py`.

## Reproducibilidad

Semilla global `SEED=42` con offsets por escenario `{S1: 304, S2: 441, S3: 342}` (ver `src/evpg/config.py`).

## Créditos

Construido sobre [`popgames`](https://github.com/Martinez-Piazuelo/popgames) (J. Martinez-Piazuelo, J. Sandoval, C. Ocampo-Martinez, N. Quijano), toolbox de Python para modelado y control de juegos poblacionales.

Autores: Luis Angel Aristizabal Correa, Juan Jose Rincon Perico — Universidad de los Andes.
