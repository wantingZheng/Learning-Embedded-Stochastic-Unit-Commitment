"""Reproduce the archived optimization comparison without Gurobi or a license."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    'scuc': (182361.97, 185.71, 0.42), 'fr': (186683.05, 215.60, 3.18),
    'efrc': (222694.14, 246.75, 6.74), 'lfrc': (188851.01, 220.63, 67.35),
    'mlrc': (185957.97, 180.00, 62.22), 'mlfrc': (197427.07, 221.16, 66.13),
    'mlfrc1': (197161.23, 223.12, 2000.25),
}


def verify():
    records = pd.read_csv(ROOT / 'results/per_scenario_summary.csv')
    hourly = pd.read_csv(ROOT / 'results/dispatch_hourly.csv')
    proxies = pd.read_csv(ROOT / 'results/optimization_risk_proxies.csv')
    table = pd.read_csv(ROOT / 'results/table_ii_optimization.csv')
    sizes = pd.read_csv(ROOT / 'results/model_sizes.csv')
    families = pd.read_csv(ROOT / 'results/variable_families.csv')
    assert len(records) == 42 and len(hourly) == 1008 and len(proxies) == 7056
    assert not records.duplicated(['method_id', 'scenario_id']).any()
    assert not hourly.duplicated(['method_id', 'scenario_id', 'hour']).any()
    assert not proxies.duplicated(['method_id', 'scenario_id', 'hour', 'event']).any()
    assert set(records.method_id) == set(EXPECTED)
    rows = []
    for method, published in EXPECTED.items():
        selected = records.loc[records.method_id.eq(method)]
        hours = hourly.loc[hourly.method_id.eq(method)]
        assert len(selected) == 6 and len(hours) == 144
        cost = (selected.economic_cost - selected.emergency_reserve_cost).mean()
        reserve = hours.reserve_total_MW.mean()
        seconds = selected.solve_seconds.mean()
        assert tuple(round(x, 2) for x in (cost, reserve, seconds)) == published
        archived = table.loc[table.method_id.eq(method)].iloc[0]
        np.testing.assert_allclose([cost, reserve, seconds],
            [archived.cost_usd, archived.average_reserve_mw, archived.solve_seconds], rtol=1e-12, atol=1e-6)
        for record in selected.itertuples():
            case = hours.loc[hours.scenario_id.eq(record.scenario_id)]
            emergency = case.get('emergency_reserve_cost_hour', pd.Series(0.0, index=case.index)).fillna(0)
            np.testing.assert_allclose((case.economic_cost_hour - emergency).sum(), record.operation_cost_pwl,
                                      rtol=1e-12, atol=1e-5)
        name = selected.method.iloc[0]
        size = sizes.loc[sizes.method.eq(name)].iloc[0]
        assert int(families[name].sum()) == int(size.total)
        assert int(families.loc[families.type.eq('连续'), name].sum()) == int(size.continuous)
        assert int(families.loc[families.type.eq('二进制'), name].sum()) == int(size.binary)
        assert selected.NumQNZs.eq(0).all()
        assert selected.NumQConstrs.eq(168 if method == 'efrc' else 0).all()
        expected_status = 'TIME_LIMIT' if method == 'mlfrc1' else 'OPTIMAL'
        assert selected.status.eq(expected_status).all()
        rows.append(dict(method_id=method, method=name, cost_usd=cost, average_reserve_mw=reserve,
                         solve_seconds=seconds, max_mip_gap=selected.mip_gap.max(),
                         time_limit_cases=int(selected.status.eq('TIME_LIMIT').sum())))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT / 'outputs/verified_tables')
    args = p.parse_args()
    result = verify()
    args.output.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output / 'table_ii_optimization_recomputed.csv', index=False, float_format='%.17g')
    print(result.to_string(index=False))
    print('\nVerified: 42 case summaries, 1008 hourly rows, 7056 proxy rows, and all variable-family totals.')
    print('Dynamic Table II risk columns and Figures 6-7 are outside this archive; see docs/SCOPE.md.')


if __name__ == '__main__':
    main()
