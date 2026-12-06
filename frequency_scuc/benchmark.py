"""Seven-method registry, native-model builds and checkpointed solver runner."""
from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    'scuc': 'SCUC', 'fr': 'FR-SCUC', 'efrc': 'EFRC-SCUC', 'lfrc': 'LFRC-SCUC',
    'mlrc': 'MLRC-SCUC', 'mlfrc': 'MLFRC-SCUC', 'mlfrc1': 'MLFRC1-SCUC',
}


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, 'item'):
        return clean(value.item())
    if isinstance(value, Path):
        try:
            return value.relative_to(ROOT).as_posix()
        except ValueError:
            return value.name
    return value


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def profiles():
    frame = pd.read_excel(ROOT / 'data/inputs/dispatch_input_24h_selected7.xlsx')
    frame['scenario_id'] = frame['scenario_id'].astype(str).str.strip()
    return frame.sort_values(['scenario_id', 'hour']).reset_index(drop=True)


def model_module(method):
    return importlib.import_module('frequency_scuc.models.' + method)


class BuildComplete(Exception):
    """Stop after the exact user model is constructed, before optimize()."""


def run_case(method, scenario, frame, mode, directory, gp, environment, *,
             time_limit=None, mip_gap=None, no_rel_heur_time=None, threads=0, seed=0):
    module = model_module(method)
    original_gp = module.gp
    captured = {}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    class ModelProxy:
        def __init__(self, *args, **kwargs):
            self.model = gp.Model(*args, env=environment, **kwargs)
            captured['model'] = self.model

        def __getattr__(self, name):
            return getattr(self.model, name)

        def optimize(self):
            m = self.model
            m.Params.Threads = threads
            m.Params.Seed = seed
            if no_rel_heur_time is not None:
                m.Params.NoRelHeurTime = no_rel_heur_time
            m.update()
            captured['structure'] = {key: int(getattr(m, key)) for key in (
                'NumVars', 'NumBinVars', 'NumIntVars', 'NumConstrs', 'NumQConstrs',
                'NumQNZs', 'NumGenConstrs', 'NumSOS', 'IsMIP', 'IsQP', 'IsQCP')}
            captured['continuous_variables'] = sum(v.VType == 'C' for v in m.getVars())
            captured['fingerprint'] = f'0x{m.Fingerprint & 0xffffffff:08x}'
            captured['solver_settings'] = {key: getattr(m.Params, key) for key in (
                'TimeLimit', 'MIPGap', 'Threads', 'Seed', 'NoRelHeurTime', 'MIPFocus',
                'Heuristics', 'NonConvex', 'StartNodeLimit')}
            if m.NumQNZs != 0 or m.NumQConstrs != (168 if method == 'efrc' else 0):
                raise RuntimeError('Unexpected model structure; this artifact expects PWL10 generation cost.')
            captured['build_seconds'] = time.perf_counter() - started
            if mode == 'build':
                raise BuildComplete()
            m.Params.LogFile = str(directory / 'gurobi.log')
            m.Params.LogToConsole = 0
            m.Params.OutputFlag = 1
            m.optimize()
            captured['native_runtime_seconds'] = float(m.Runtime)

    class GurobiProxy:
        Model = ModelProxy

        def __getattr__(self, name):
            return getattr(gp, name)

    module.gp = GurobiProxy()
    record = dict(method_id=method, method=METHODS[method], scenario_id=scenario, mode=mode,
                  model_version=module.MODEL_VERSION)
    try:
        case = frame.loc[frame.scenario_id.eq(scenario)].copy()
        with (directory / 'python.log').open('w', encoding='utf-8') as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                summary, hourly, risk, _ = module.solve_dispatch_scenario(
                    scenario, case, module.gen_data, module.renewable_units, module.STORAGE,
                    module.CONTROL, module.FREQUENCY_LIMITS, module.frequency_events,
                    time_limit=module.TIME_LIMIT_PER_SCENARIO if time_limit is None else time_limit,
                    mip_gap=module.MIP_GAP if mip_gap is None else mip_gap, output_flag=0)
        record.update(summary)
        m = captured['model']
        record['sol_count'] = int(m.SolCount)
        record['best_bound'] = float(m.ObjBound) if m.SolCount else None
        if not m.SolCount:
            record['state'] = 'no_incumbent'
        else:
            if hasattr(module, 'add_disturbance_response_shares'):
                risk = module.add_disturbance_response_shares(risk)
            if len(hourly) != 24 or len(risk) != 168:
                raise RuntimeError('Incomplete hourly or event records.')
            emergency = float(summary.get('emergency_reserve_cost', 0.0))
            record.update(state='solved', operation_cost_pwl=float(summary['economic_cost']) - emergency,
                          operation_cost_quadratic_recalc=float(summary['economic_cost_quadratic_recalc']) - emergency,
                          average_reserve_mw=float(hourly.reserve_total_MW.mean()),
                          native_runtime_seconds=captured['native_runtime_seconds'])
            if abs(float(hourly.gen_cost_hour.sum()) - float(summary['gen_cost'])) > 1e-3:
                raise RuntimeError('Hourly generation cost does not reconcile with the model summary.')
            if record.get('mip_start_path'):
                record['mip_start_path'] = clean(Path(record['mip_start_path']))
            hourly.to_csv(directory / 'hourly.csv', index=False, float_format='%.17g')
            risk.to_csv(directory / 'risk.csv', index=False, float_format='%.17g')
    except BuildComplete:
        record['state'] = 'built'
    except Exception:
        record.update(state='error', error=traceback.format_exc())
    finally:
        module.gp = original_gp
        if 'model' in captured:
            captured['model'].dispose()
    for key in ('structure', 'continuous_variables', 'fingerprint', 'solver_settings', 'build_seconds'):
        if key in captured:
            record[key] = captured[key]
    record['case_wall_seconds'] = time.perf_counter() - started
    save(directory / 'summary.json', record)
    return record


def run(args):
    import gurobipy as gp

    ids = list(METHODS) if args.methods == 'all' else args.methods.split(',')
    ids = list(dict.fromkeys(x.strip().lower() for x in ids))
    if any(x not in METHODS for x in ids):
        raise ValueError('Available methods: ' + ', '.join(METHODS))
    frame = profiles()
    available = sorted(frame.scenario_id.unique())
    scenarios = available if args.scenarios == 'all' else list(dict.fromkeys(x.strip() for x in args.scenarios.split(',')))
    if not scenarios or any(x not in available for x in scenarios):
        raise ValueError('Available scenarios: ' + ', '.join(available))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = Path(args.output or ROOT / 'outputs' / f'{args.mode}_{stamp}').resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new/empty output directory; archived results are never overwritten.')
    if output == ROOT / 'results' or ROOT / 'results' in output.parents:
        raise ValueError('The results/ archive is read-only. Write new runs under outputs/.')
    output.mkdir(parents=True, exist_ok=True)
    save(output / 'configuration.json', dict(methods=ids, scenarios=scenarios, mode=args.mode,
        time_limit_override=args.time_limit, gap_override=args.mip_gap,
        no_rel_heur_time_override=args.no_rel_heur_time, threads=args.threads, seed=args.seed,
        python=sys.version, platform=platform.platform(), gurobi=list(gp.gurobi.version())))
    records = []
    with gp.Env(params={'OutputFlag': 0}) as environment:
        for method in ids:
            for scenario in scenarios:
                print(f'{args.mode}: {METHODS[method]} {scenario}', flush=True)
                record = run_case(method, scenario, frame, args.mode, output / method / scenario, gp,
                    environment, time_limit=args.time_limit, mip_gap=args.mip_gap,
                    no_rel_heur_time=args.no_rel_heur_time, threads=args.threads, seed=args.seed)
                records.append(record)
                save(output / 'run_summaries.json', records)
                save(output / 'status.json', dict(completed=len(records), expected=len(ids) * len(scenarios),
                    states={x: sum(r['state'] == x for r in records) for x in sorted({r['state'] for r in records})}))
                print(f"  {record['state']}; {record.get('status', '')}; variables={record.get('structure', {}).get('NumVars')}", flush=True)
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in records]).to_csv(
        output / 'run_summary.csv', index=False, float_format='%.17g')
    print('Saved: ' + str(output), flush=True)
    return 0 if all(r['state'] in ('solved', 'built') for r in records) else 1
