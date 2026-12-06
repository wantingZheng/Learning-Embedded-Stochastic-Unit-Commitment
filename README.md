# Learning-Embedded Stochastic Unit Commitment

Optimization companion to **Learning-Embedded Stochastic Unit Commitment for Spatial Frequency Security With Grid-Forming Reserve Allocation**, manuscript version **2026-12-06**.

This repository contains the seven scheduling methods, the inputs and trained inference bundles they require, and the archived optimization results supporting the **Cost, average reserve capacity, and solve-time columns of Table II**. It is intentionally limited to optimization. Surrogate-training experiments and EMT/time-domain evaluation are not included.

## Seven methods

| CLI ID | Manuscript name | Frequency constraint | Device reserve surrogate | Model type |
|---|---|---|---|---|
| `scuc` | SCUC | None | No | MILP |
| `fr` | FR-SCUC | None | MIMO | MILP |
| `efrc` | EFRC-SCUC | Equivalent-system RoCoF | MIMO | MIQCP |
| `lfrc` | LFRC-SCUC | Instantaneous maximum local RoCoF | MIMO | MILP |
| `mlrc` | MLRC-SCUC | Maximum local 100-ms RoCoF | No | MILP |
| `mlfrc` | MLFRC-SCUC | Maximum local 100-ms RoCoF, compact network | MIMO | MILP |
| `mlfrc1` | MLFRC1-SCUC | Maximum local 100-ms RoCoF, deeper network | MIMO | MILP |

`MLFRC1-SCUC` in the manuscript is the two-hidden-layer, four-neurons-per-layer variant called `MLFRC4-SCUC` / `_4_4` in the original working directory. The mapping is recorded in `provenance/source_map.json`.

Generation cost uses **10-segment convex secant interpolation** in every method. EFRC retains 168 quadratic frequency constraints per typical day, so the complete set of seven models is **not** entirely MILP.

## Quick start: verify the released results

Python 3.13.5 was used for the archived run. A Gurobi license is unnecessary for recomputing the tables from the archived CSV files.

```bash
python -m venv .venv
# Activate .venv using the command appropriate for your shell.
python -m pip install -r requirements.txt
python verify_results.py
python -m unittest discover -s tests -v
```

The verification checks all 42 summaries, 1,008 hourly dispatch rows, 7,056 event-hour proxy rows, and all variable-family totals. It writes recomputed tables to the git-ignored `outputs/` directory and leaves the released archive intact.

## Build or solve the models

Install `gurobipy` and configure your own valid Gurobi license for models of this size. No license file or proprietary solver binary is included.

```bash
# Inspect all 42 user models without calling optimize().
python run_benchmarks.py --mode build

# One scheduling case using its original solver settings.
python run_benchmarks.py --mode solve --methods mlfrc --scenarios S006

# All seven methods and six typical days, using the original settings.
python run_benchmarks.py --mode solve --methods all --scenarios all

# A bounded smoke test; this is not the archived timing protocol.
python run_benchmarks.py --mode solve --methods scuc,mlfrc --scenarios S006 \
  --time-limit 30 --no-rel-heur-time 0
```

New runs go to fresh directories under `outputs/`. Each case saves its summary, hourly dispatch, event-hour output, model structure, solver settings, and log. The model modules do not start optimization or export files on import. The released `results/` directory cannot be selected as a new run's output directory.

The full run is computationally expensive: MLFRC1 reached the **2,000-second limit in all six cases** in the archived experiment. A stopped run retains completed case outputs; this minimal runner does not automatically resume a mixed/incomplete configuration.

## Archived Table II optimization results

| Method | Cost (USD) | Average reserve (MW) | Mean solve time (s) | Final status |
|---|---:|---:|---:|---|
| SCUC | 182361.97 | 185.71 | 0.42 | OPTIMAL, 6 cases |
| FR-SCUC | 186683.05 | 215.60 | 3.18 | OPTIMAL, 6 cases |
| EFRC-SCUC | 222694.14 | 246.75 | 6.74 | OPTIMAL, 6 cases |
| LFRC-SCUC | 188851.01 | 220.63 | 67.35 | OPTIMAL, 6 cases |
| MLRC-SCUC | 185957.97 | 180.00 | 62.22 | OPTIMAL, 6 cases |
| MLFRC-SCUC | 197427.07 | 221.16 | 66.13 | OPTIMAL, 6 cases |
| MLFRC1-SCUC | 197161.23 | 223.12 | 2000.25 | TIME_LIMIT, 6 cases |

Cost is the unweighted mean of `economic_cost - emergency_reserve_cost` over the six independent 24-hour cases; models without the emergency-cost term use zero for that subtraction. Reserve is the mean over 144 hourly records per method. Time is the mean optimizer-call wall time, excluding model construction and export.

`OPTIMAL` means the configured relative gap/tolerances were met. SCUC uses a 0.01% target gap; the other methods use 1%. MLFRC1's maximum final gap was **3.390%**, so its archive contains time-limited incumbents rather than solutions meeting the 1% target. Timings are historical observations, not a guarantee of identical runtime on another machine.

## Contents

```text
frequency_scuc/models/       Seven model definitions; no training/plotting drivers
frequency_scuc/power_response_nn.py
data/inputs/                Only the required input sheets
data/bundles/               Three frequency bundles and one reserve MIMO bundle
data/warm_starts/           Frozen starting schedules used by the archived protocol
results/                   Key CSV results and compact solver evidence
provenance/                Source mapping, model fingerprints and file hashes
tests/                     License-free statistics/inference tests
docs/                      Reproduction scope and model/data notes
```

See [reproduction scope](docs/SCOPE.md), [solver/model notes](docs/MODEL_AND_SOLVER.md), and [data descriptions](docs/DATA.md).

## License

MIT; see [LICENSE](LICENSE). The Gurobi optimizer remains subject to its own license and is not redistributed. Upstream data sources cited by the manuscript are identified in the data notes; no original upstream feed or EMT training corpus is bundled.
