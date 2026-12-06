# Data inventory and aggregation

## Inputs

- `data/inputs/dispatch_input_24h_selected7.xlsx`: the required `selected_24h` sheet only; 144 selected hourly records, six representative days. Despite the legacy filename, there are six typical days. The seven events are a separate dimension.
- `data/inputs/branch_data.xlsx`: the required first network-parameter sheet only.
- `data/bundles/local_instantaneous.json`: LFRC frequency surrogate.
- `data/bundles/local_100ms_compact.json`: MLRC/MLFRC frequency surrogate.
- `data/bundles/local_100ms_deep.json`: MLFRC1 deeper frequency surrogate.
- `data/bundles/reserve_mimo.json`: 25-input, eight-device, q=0.5 reserve surrogate, with MW outputs.
- `data/warm_starts/fr_hourly.csv` and `scuc_hourly.csv`: frozen starting schedules used by the reference protocol. They are solver initializations, not reference outputs to be overwritten by a new run.

Only the required input sheets are retained. Cell values read by pandas were checked to be exactly equal to the original inputs. Author/private-path workbook metadata and unused sheets were removed. Reserve-bundle provenance paths were reduced to basenames; inference weights, normalizers and bounds are unchanged. No PyTorch checkpoint or training data is needed at runtime.

The manuscript cites scaled historical generation/load data from Elexon (reference [28]) as the upstream profile source. This artifact distributes the author's selected/scaled test inputs, not an original upstream feed or a raw-data acquisition pipeline. Upstream attribution and terms are not replaced by the license on the authors' contributions.

## Key results

| File | Rows | Meaning |
|---|---:|---|
| `table_ii_optimization.csv` | 7 | Published optimization columns, plus gap/status metadata |
| `per_scenario_summary.csv` | 42 | Cost components, objective, bound, gap, runtime and model counts |
| `dispatch_hourly.csv` | 1008 | Full operating-point decisions and hourly cost accounting |
| `optimization_risk_proxies.csv` | 7056 | Selected optimizer-derived event/hour quantities; not dynamic Table II risk |
| `model_sizes.csv` | 7 | Before-presolve variable and constraint counts |
| `variable_families.csv` | 35 | Detailed counts by purpose and variable type |
| `solver_settings.csv` | 7 | Targets, stopping status and effective solver parameters |
| `solver_environment.json` | 1 record | Hardware/software details for the historical run |
| `solver_logs/<method>/<scenario>.log` | 42 excerpts | Solver headers and final summaries; iteration traces omitted |

Cost = mean(economic_cost - emergency_reserve_cost), with a zero emergency term for SCUC/MLRC. Reserve = the arithmetic mean of all 144 hourly reserve totals for one method. Time = the arithmetic mean of the six optimizer-call wall times. Each day has 24 hours, so averaging six daily reserve means gives the same result.

`operation_cost_quadratic_recalc` recomputes the original quadratic generation cost at the archived PWL10 schedule. It is distinct from the PWL model cost. Small negative load-shed/curtailment numerical residues are retained as recorded rather than silently clamped; the archive verification follows the exact recorded accounting.

Source-script hashes, normalized solve-function hashes, expected model fingerprints and release-file hashes are in `provenance/`. No personal directory path, solver license, access token or notebook cache belongs in the release payload.
