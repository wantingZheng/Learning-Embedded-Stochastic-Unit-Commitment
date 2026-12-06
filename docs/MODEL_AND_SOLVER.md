# Model and solver notes

## Archived environment and parameters

The reference run used Python 3.13.5, Gurobi 13.0.3, NumPy 2.1.3, pandas 2.2.3 and openpyxl 3.1.5 on Windows 11, an Intel Core i7-10750H CPU (2.60 GHz, 6 physical cores/12 logical threads), and 16 GiB installed RAM. Installed RAM is not a measured peak memory footprint. MATLAB was not used for this optimization run.

`Threads=0` selects threads automatically; the saved logs report 12 threads. Seed was 0. The following defaults are preserved:

| Method | Target relative gap | Time limit per day (s) | NoRelHeurTime (s) |
|---|---:|---:|---:|
| SCUC | 0.0001 (0.01%) | 120 | 0 |
| FR-SCUC | 0.01 (1%) | 500 | 0 |
| EFRC-SCUC | 0.01 (1%) | 500 | 0 |
| LFRC-SCUC | 0.01 (1%) | 1500 | 60 |
| MLRC-SCUC | 0.01 (1%) | 1000 | 60 |
| MLFRC-SCUC | 0.01 (1%) | 2000 | 60 |
| MLFRC1-SCUC | 0.01 (1%) | 2000 | 60 |

The last four methods retain MIPFocus=1, Heuristics=0.2 and StartNodeLimit=5000. EFRC uses NonConvex=2 for its retained quadratic frequency constraints. MLRC's inherited NonConvex=2 setting does not itself make its actual model quadratic; all of its constraints and its objective are linear in this PWL10 release.

Positive NoRelHeurTime and different CPU/thread behavior can change the solver's search trajectory. Frozen SCUC/FR warm starts are provided because initial commitments also affect search and timing. The compact logs retain the original headers, model counts and final solve summary; intermediate iteration lines are omitted.

## Generation cost and counts

For each adjacent pair of breakpoints L,R in [Pmin,Pmax], the model adds

```text
theta[g,t] >= a[g] * (L+R) * P[g,t] - a[g] * L * R * u[g,t]
```

and minimizes theta together with the unchanged linear cost components. This is a convex secant approximation to a*P^2, with zero cost when off. Ten segments add 96 continuous cost variables and 960 linear constraints per daily model, with no new binary selection variables. With the supplied parameters, the same-dispatch, tight-interpolation daily error is bounded by 5.144832 USD. This is not a bound on the operating-cost difference between two independently optimized schedules.

`results/model_sizes.csv` reports user-model counts **before presolve**, including fixed-bound and auxiliary variables. Each method has the same counts across all six days. The frequency network creates all five quantile output heads even when q=0.5 is selected. The reserve MIMO embedding includes 48 fixed-zero hidden activations; they remain in the pre-presolve count.

EFRC is MIQCP because 168 original frequency constraints remain quadratic. The other six methods are MILP. All seven have zero quadratic objective terms after the cost approximation.

## Preserved implementation assumptions

Packaging does not change the optimization function, model bounds, physical constraints or pretrained numerical parameters. It removes legacy notebook/export drivers and retargets data paths. Native build checks compare the packaged models with saved reference counts and fingerprints.

- Network branch data are used for electrical-distance/spatial-support features; this artifact does not add an AC/EMT network simulator.
- Renewable dispatch and reserve retain the author's existing `P=available-curtailment` and `curtailment + r_ren` expressions. The packaged model does not add a separate renewable energy-deliverability constraint that was absent from the reference run.
- VSM availability is fixed in the current implementation. Its interpretation should not be confused with newly optimized binary availability.
- The reserve NN receives the inherited 35-MW disturbance margin once. Some effective disturbances exceed the original 160-MW training-box maximum; the runtime exports extrapolation indicators.
- The RoCoF/CVaR loss is constructed hourly; this implementation does not silently replace it with a single full-horizon CVaR, and it does not add a frequency-nadir constraint.

These assumptions delimit the released research implementation and the meaning of the recorded optimization outputs. They are not corrected or newly validated merely by packaging the code.
