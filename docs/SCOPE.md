# What this artifact supports

## Included and checked

- Seven optimization methods in Section V-D of the 2026-12-06 manuscript.
- Six independent 24-hour typical-day cases: S006, S007, S010, S011, S013 and S016.
- Seven disturbance events inside each daily optimization problem.
- PWL10 generation cost, pretrained ReLU inference/optimization bundles, and the required inputs.
- Table II **Cost, average reserve capacity and solve time**. All 21 displayed optimization values agree with the manuscript after rounding to two decimal places.
- Complete per-case summaries, hourly dispatch, selected optimization risk proxies, variable counts, solver settings and compact log excerpts.

## Not included or not independently reproduced here

- The surrogate training/model-comparison study and Table I.
- EMT/Simulink models, generated training samples, and training notebooks/checkpoints.
- The COI RoCoF Risk and Max. Local RoCoF Risk columns of Table II.
- The dynamic traces and unseen-disturbance evaluation in Figures 6 and 7.
- An exact, bitwise rerun of the historical branch-and-bound trajectory or wall-clock timing.

The manuscript defines the two Table II risk columns using time-domain validation. The archived `optimization_risk_proxies.csv` contains optimizer-derived analytical/NN quantities, not those dynamic measurements. It must not be relabeled as dynamic validation data. In particular, SCUC and FR have zero weight on the modeled risk objective, so their free auxiliary risk/slack values are not a valid risk-comparison statistic.

The manuscript reports MLFRC-SCUC's maximum-local risk as **0.371** in the supplied December 6 version. This repository does not substitute an earlier draft value or claim to reproduce 0.371 without the dynamic evaluation source data.

## Scope of stochastic modeling

The code solves each representative day separately. Event probabilities enter each daily risk objective; they are not weights coupling six days into a common first-stage commitment. Table II's released optimization columns use the six-day unweighted mean. The broader manuscript describes occurrence-weighted dynamic evaluation; that evaluation is outside this optimization-only archive.

The PDF manuscript, unrelated experiments, historical backups and private working-directory files are deliberately excluded. This repository is an optimization companion rather than a claim to reproduce every paper figure and experiment.
