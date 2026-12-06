"""MLFRC1-SCUC benchmark definition.

Derived from MLFRC_scuc_optimization_702_4_4.py; the optimization function is unchanged.
Only imports/data paths and import-time presentation/output side effects were cleaned.
Use run_benchmarks.py instead of executing this module directly.
"""

from pathlib import Path

import json

import math

import os

import re

import shutil

import time

import numpy as np

import pandas as pd

from frequency_scuc.power_response_nn import DEVICE_TO_UNIT, load_power_response_bundle, response_features, evaluate_response_nn, add_response_nn

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ModuleNotFoundError:
    GUROBI_AVAILABLE = False
    gp = None
    GRB = None
    print("当前 Python 环境未安装 gurobipy。请先安装并配置 Gurobi 许可证，例如：py -m pip install gurobipy")

SCRIPT_DIR = Path(__file__).resolve().parents[2]

PROJECT_DIR = SCRIPT_DIR

DATA_PATH = SCRIPT_DIR / "data" / "inputs" / "dispatch_input_24h_selected7.xlsx"

BRANCH_DATA_PATH = SCRIPT_DIR / "data" / "inputs" / "branch_data.xlsx"

RESULT_DIR = SCRIPT_DIR / "outputs"

DT_H = 1.0

GEN_COST_PWL_SEGMENTS = 10

GEN_COST_APPROXIMATION = "convex_secant_PWL10_Pmin_Pmax"

TIME_LIMIT_PER_SCENARIO = float(os.environ.get("MLFRC4_TIME_LIMIT_PER_SCENARIO", 2000))

MIP_GAP = float(os.environ.get("MLFRC4_MIP_GAP", 0.01))

OUTPUT_FLAG = int(os.environ.get("MLFRC4_OUTPUT_FLAG", 1))

PLOT_RESULTS = os.environ.get("SCUC_PLOT_RESULTS", "0").strip().lower() in {"1", "true", "yes", "on"}

BASE_SCENARIOS_ENV = os.environ.get("MLFRC4_BASE_SCENARIOS", "").strip()

RESULT_UPDATE_MODE_ENV = os.environ.get("MLFRC4_RESULT_UPDATE_MODE", "").strip().lower()

QUANTILE_NN_BUNDLE_PATH = SCRIPT_DIR / "data" / "bundles" / "local_100ms_deep.json"

QUANTILE_NN_POINT_QUANTILE = 0.5

QUANTILE_NN_ENFORCE_INPUT_BOUNDS = True

QUANTILE_NN_USE_PROCESSED_OUTPUT = False

MIP_START_SCHEDULE_PATHS = [SCRIPT_DIR / "data" / "warm_starts" / "fr_hourly.csv", SCRIPT_DIR / "data" / "warm_starts" / "scuc_hourly.csv"]

MIP_START_MODE = os.environ.get("MLFRC4_MIP_START_MODE", "binary").strip().lower()

MIP_START_MODE = {
    "0": "none",
    "false": "none",
    "off": "none",
    "no": "none",
    "uc": "binary",
    "commitment": "binary",
    "integer": "binary",
    "binary_only": "binary",
    "all": "full",
}.get(MIP_START_MODE, MIP_START_MODE)

if MIP_START_MODE not in {"none", "binary", "full"}:
    raise ValueError("MLFRC4_MIP_START_MODE must be one of: none, binary, full.")

gen_data = pd.DataFrame(
    {
        "Pmax": [100.0, 150.0, 80.0, 120.0],
        "a": [0.0024, 0.0022, 0.0036, 0.0026],
        "b": [22.0, 22.0, 32.0, 25.0],
        "C_NL": [85.0, 115.0, 70.0, 100.0],
        "C_SU": [2300.0, 3800.0, 1700.0, 3000.0],
        "C_SD": [0.0, 0.0, 0.0, 0.0],
        "C_R": [9.0, 6.0, 11.0, 7.5],
        "Pmin_ratio": [0.20, 0.20, 0.20, 0.20],
        "inertia_s": [3.7, 4.2, 3.5, 3.8],
        "initial_status": [0, 0, 0, 0],
        "initial_pg": [0.0, 0.0, 0.0, 0.0],
    },
    index=["G1", "G2", "G3", "G4"],)

gen_data["Pmin"] = gen_data["Pmax"] * gen_data["Pmin_ratio"]

gen_data["RampUp"] = 0.30 * gen_data["Pmax"]

gen_data["RampDown"] = 0.30 * gen_data["Pmax"]

gen_data["MinUp"] = 4

gen_data["MinDown"] = 4

renewable_units = {
    "wind_onshore": {"column": "wind_onshore_MW", "reserve_cost": 20.0, "inertia_cost": 50, "vsm_base_mw": 100.0, "has_inertia": True},
    "wind_offshore": {"column": "wind_offshore_MW", "reserve_cost": 20.0, "inertia_cost": 50, "vsm_base_mw": 100.0, "has_inertia": True},
    "solar": {"column": "solar_MW", "reserve_cost": 20.0, "has_inertia": False},
}

VM_RENEWABLE_MAP = {
    "1": "wind_onshore",
    "2": "solar",
    "3": "wind_offshore",
}

STORAGE = {
    "P_ch_max": 120.0,
    "P_dis_max": 120.0,
    "R_max": 150.0,
    "E_cap": 300.0,
    "E_min": 60.0,
    "E_max": 270.0,
    "E_initial": 180.0,
    "E_final_min": 160.0,
    "eta_ch": 0.95,
    "eta_dis": 0.95,
    "reserve_cost": 2.0,
    "inertia_cost": 30,
    "degradation_cost": 10.0,
    # Storage VSM also uses the same 100 MW normalization base.
    "vsm_base_mw": 100.0,
    "response_duration_h": 0.25,
}

CONTROL = {
    "lambda_CU": 0.50,
    "lambda_FR": 0.50,
    # H_V = m / 2, so H_V in [1, 6] maps to M coefficient in [2, 12].
    "H_vsm_min": 1.0,
    "H_vsm_max": 6.0,
    "H_to_M_factor": 2.0,
    "M_vsm_min": 2.0,
    "M_vsm_max": 12.0,
    "reserve_capacity_ratio": 0.20,
    "eight_unit_reserve_min_mw": 180.0,
    "sync_reserve_capacity_ratio": 0.20,
    "vm_reserve_capacity_ratio": 0.20,
    "enforce_vm_reserve_min": False,
    "renewable_nonload_min_mw": 30.0,
    "vm_nonload_reserve_min_mw": 30.0,
    "area1_reserve_min_mw": 50.0,
    "S_base": 100.0,
    "virtual_inertia_capacity_mw": 150.0,
    "partition_inertia_min": 3.0,
    "D_total": 500.0,
    "D_unit_raw": 50.0,
    "D_storage_raw": 100.0,
    "response_margin_mw": 35.0,
    "governor_droop": 0.04,
    "droop_response_factor": 25.0,
    "curtailment_penalty": 5.0,
    "load_shed_penalty": 1_000_000.0,
    "c_em": 80.0,
    "emergency_reserve_cost": 80.0,
}

FREQUENCY_LIMITS = {
    "max_RoCoF": 1,
    "frequency_base_hz": 50.0,
    "cvar_beta": 0.90,
    "tail_weight_kappa": 0.1,
    "risk_weight": 3500,
}

frequency_events = pd.DataFrame(
    [
        {"event": "F1_low_inertia_load_80MW", "disturbance_category": "low_inertia_area_load_step", "probability": 0.1417, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 80.0, "gen_loss_mode": "none", "allow_slack": True},
        {"event": "F2_low_inertia_load_120MW", "disturbance_category": "low_inertia_area_load_step", "probability": 0.0992, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 120.0, "gen_loss_mode": "none", "allow_slack": True},
        {"event": "F3_low_inertia_load_160MW", "disturbance_category": "low_inertia_area_load_step", "probability": 0.0425, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 160.0, "gen_loss_mode": "none", "allow_slack": True},
        {"event": "F4_high_inertia_load_80MW", "disturbance_category": "high_inertia_area_load_step", "probability": 0.2833, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 80.0, "gen_loss_mode": "none", "allow_slack": True},
        {"event": "F5_high_inertia_load_120MW", "disturbance_category": "high_inertia_area_load_step", "probability": 0.1983, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 120.0, "gen_loss_mode": "none", "allow_slack": True},
        {"event": "F6_high_inertia_load_160MW", "disturbance_category": "high_inertia_area_load_step", "probability": 0.0850, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 160.0, "gen_loss_mode": "none", "allow_slack": True},
        {"event": "F7_largest_sync_generator_outage", "disturbance_category": "system_largest_generator_outage", "probability": 0.1500, "net_load_delta_ratio": 0.0, "fixed_loss_mw": 0.0, "gen_loss_mode": "largest_online_pg", "allow_slack": True},
    ]
)

frequency_events["probability"] = frequency_events["probability"] / frequency_events["probability"].sum()

frequency_events["disturbance_mw"] = np.where(
    frequency_events["gen_loss_mode"].eq("largest_online_pg"),
    np.nan,
    frequency_events["fixed_loss_mw"],
)

frequency_events["disturbance_definition"] = np.where(
    frequency_events["gen_loss_mode"].eq("largest_online_pg"),
    "max online generator dispatch pg[g,t]",
    frequency_events["fixed_loss_mw"].map(lambda x: f"{x:.0f} MW load step"),
)

POWER_RESPONSE_NN_BUNDLE_PATH = SCRIPT_DIR / "data" / "bundles" / "reserve_mimo.json"

RESPONSE_FORMULA_UNIT_MAP = {
    "G1": "SM1",
    "S1": "VM2",
    "W1": "VM1",
    "W2": "VM3",
    "G2": "SM2",
    "G3": "SM3",
    "G4": "SM4",
    "B1": "VM4",
}

RESPONSE_RATIO_UNITS = ["SM1", "SM2", "SM3", "SM4", "VM1", "VM2", "VM3", "VM4"]

SPATIAL_SUPPORT_LAMBDA = 0.003

RESPONSE_FORMULA_DEVICE_BUS = {
    "G1": 8,
    "S1": 2,
    "W1": 3,
    "W2": 19,
    "G2": 13,
    "G3": 18,
    "G4": 27,
    "B1": 24,
}

RESPONSE_FORMULA_UNIT_BUS = {
    model_unit: RESPONSE_FORMULA_DEVICE_BUS[formula_unit]
    for formula_unit, model_unit in RESPONSE_FORMULA_UNIT_MAP.items()
}

NN_SPATIAL_FEATURE_UNIT_MAP = {
    "SP_G1": "SM1",
    "SP_G2": "SM2",
    "SP_G3": "SM3",
    "SP_G4": "SM4",
    "SP_W1": "VM1",
    "SP_W2": "VM3",
    "SP_S1": "VM2",
    "SP_B1": "VM4",
}

FIXED_FALSE_BUS_BY_TYPE = {
    1: 7,
    2: 7,
    3: 7,
    4: 15,
    5: 15,
    6: 15,
}

def false_type_from_event(event_name):
    match = re.match(r"^F(\d+)", str(event_name))
    if match is None:
        raise ValueError(f"Cannot parse False_type from event name: {event_name}")
    return int(match.group(1))

def gt_fault_from_false_type(false_type):
    return 1.0 if int(false_type) == 7 else 0.0

def fixed_false_bus_from_type(false_type):
    false_type = int(false_type)
    if false_type not in FIXED_FALSE_BUS_BY_TYPE:
        raise ValueError(f"False_type {false_type} does not have a fixed disturbance bus.")
    return FIXED_FALSE_BUS_BY_TYPE[false_type]

def calculate_bus_electrical_distance(branch_file, f_base=50.0):
    branch = pd.read_excel(branch_file)
    required_columns = {"FromBus", "ToBus", "R", "L", "Type"}
    missing_columns = required_columns - set(branch.columns)
    if missing_columns:
        raise ValueError(f"Branch table is missing columns: {sorted(missing_columns)}")

    from_bus = branch["FromBus"].astype(int).to_numpy()
    to_bus = branch["ToBus"].astype(int).to_numpy()
    l_h = branch["L"].astype(float).to_numpy()
    if not np.isfinite(from_bus).all() or not np.isfinite(to_bus).all():
        raise ValueError("FromBus or ToBus contains missing or nonfinite values.")
    if not np.isfinite(l_h).all() or (l_h <= 0.0).any():
        raise ValueError("Branch inductance L must be positive and finite.")

    n_bus = int(max(from_bus.max(), to_bus.max()))
    n_branch = len(branch)
    incidence = np.zeros((n_branch, n_bus), dtype=float)
    branch_index = np.arange(n_branch)
    incidence[branch_index, from_bus - 1] = 1.0
    incidence[branch_index, to_bus - 1] = -1.0

    x_branch = 2.0 * math.pi * float(f_base) * l_h
    b_branch = 1.0 / x_branch
    laplacian = incidence.T @ (b_branch[:, None] * incidence)

    adjacency = [[] for _ in range(n_bus)]
    for f_bus, t_bus in zip(from_bus, to_bus):
        f_idx = int(f_bus) - 1
        t_idx = int(t_bus) - 1
        adjacency[f_idx].append(t_idx)
        adjacency[t_idx].append(f_idx)
    seen = {0}
    stack = [0]
    while stack:
        node = stack.pop()
        for neighbor in adjacency[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    if len(seen) != n_bus:
        disconnected = [bus for bus in range(1, n_bus + 1) if bus - 1 not in seen]
        raise ValueError(f"Network is disconnected. Buses outside bus-1 component: {disconnected}")

    j_mat = np.ones((n_bus, n_bus), dtype=float) / n_bus
    laplacian_dagger = np.linalg.inv(laplacian + j_mat) - j_mat
    laplacian_dagger = (laplacian_dagger + laplacian_dagger.T) / 2.0

    diag_laplacian = np.diag(laplacian_dagger)
    d_bus = diag_laplacian[:, None] + diag_laplacian[None, :] - 2.0 * laplacian_dagger
    d_bus[np.abs(d_bus) < 1e-12] = 0.0
    d_bus[d_bus < 0.0] = 0.0
    d_bus = (d_bus + d_bus.T) / 2.0
    np.fill_diagonal(d_bus, 0.0)
    return d_bus

def build_response_spatial_support_tables(branch_file, lambda_sp=SPATIAL_SUPPORT_LAMBDA):
    d_bus = calculate_bus_electrical_distance(branch_file)
    n_bus = d_bus.shape[0]
    unit_bus = np.array([RESPONSE_FORMULA_UNIT_BUS[unit_id] for unit_id in RESPONSE_RATIO_UNITS], dtype=int)
    invalid_unit_bus = [int(bus) for bus in unit_bus if bus < 1 or bus > n_bus]
    if invalid_unit_bus:
        raise ValueError(f"Response unit bus is outside branch network: {invalid_unit_bus}")

    score_bus_unit = -float(lambda_sp) * d_bus[:, unit_bus - 1]
    score_bus_unit = score_bus_unit - score_bus_unit.max(axis=1, keepdims=True)
    weight_bus_unit = np.exp(score_bus_unit)
    weight_bus_unit = weight_bus_unit / weight_bus_unit.sum(axis=1, keepdims=True)

    support_by_bus = {}
    distance_by_bus = {}
    for bus_idx in range(n_bus):
        bus = bus_idx + 1
        support_by_bus[bus] = {
            unit_id: float(weight_bus_unit[bus_idx, unit_pos])
            for unit_pos, unit_id in enumerate(RESPONSE_RATIO_UNITS)
        }
        distance_by_bus[bus] = {
            unit_id: float(d_bus[bus_idx, RESPONSE_FORMULA_UNIT_BUS[unit_id] - 1])
            for unit_id in RESPONSE_RATIO_UNITS
        }
    return support_by_bus, distance_by_bus

RESPONSE_SPATIAL_SUPPORT_BY_BUS, RESPONSE_ELECTRICAL_DISTANCE_BY_BUS = build_response_spatial_support_tables(
    BRANCH_DATA_PATH,
    SPATIAL_SUPPORT_LAMBDA,
)

def load_quantile_relu_bundle(path=QUANTILE_NN_BUNDLE_PATH):
    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find {path}. Save best_quantile_param and best_quantile_bound "
            "from Linear_analyze_rearsh_test3.ipynb first."
        )
    bundle = json.loads(path.read_text(encoding="utf-8"))
    if "param" not in bundle or "bound" not in bundle:
        raise ValueError("Quantile NN bundle must contain both 'param' and 'bound'.")
    return bundle["param"], bundle["bound"]

def load_mip_start_schedule(scenario_id, paths=MIP_START_SCHEDULE_PATHS):
    for path in paths:
        if not path.exists():
            continue
        try:
            if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
                df = pd.read_excel(path)
            elif path.suffix.lower() == ".csv":
                df = pd.read_csv(path)
            else:
                continue
        except Exception:
            continue
        if "scenario_id" not in df.columns or "hour" not in df.columns:
            continue
        candidate = df.loc[df["scenario_id"].astype(str).eq(str(scenario_id))].copy()
        if len(candidate) == 24:
            return candidate.sort_values("hour").reset_index(drop=True), path
    return None, None

def affine_interval(weights_by_input, bias, lower, upper):
    out_lower = []
    out_upper = []
    for j, b_j in enumerate(bias):
        lo = float(b_j)
        hi = float(b_j)
        for i, weights_i in enumerate(weights_by_input):
            w = float(weights_i[j])
            if w >= 0.0:
                lo += w * lower[i]
                hi += w * upper[i]
            else:
                lo += w * upper[i]
                hi += w * lower[i]
        out_lower.append(lo)
        out_upper.append(hi)
    return out_lower, out_upper

def output_bounds(param, last_hidden_lower, last_hidden_upper):
    y_mean = float(param["y_mean"])
    y_sd = float(param["y_sd"])
    std_lower, std_upper = affine_interval(
        param["wq"],
        param["bq"],
        last_hidden_lower,
        last_hidden_upper,
    )
    return (
        [y_mean + y_sd * v for v in std_lower],
        [y_mean + y_sd * v for v in std_upper],
    )

def relu_interval(z_lower, z_upper):
    return (
        [max(0.0, float(v)) for v in z_lower],
        [max(0.0, float(v)) for v in z_upper],
    )

def recompute_nn_bound_intervals(param, bound):
    input_bounds = bound.get("input_bounds")
    if input_bounds is None:
        return

    raw_lower = [float(v) for v in input_bounds["raw_lower"]]
    raw_upper = [float(v) for v in input_bounds["raw_upper"]]
    x_mean = [float(v) for v in param["x_mean"]]
    x_sd = [float(v) for v in param["x_sd"]]
    x_std_lower = [(raw_lower[i] - x_mean[i]) / x_sd[i] for i in range(len(raw_lower))]
    x_std_upper = [(raw_upper[i] - x_mean[i]) / x_sd[i] for i in range(len(raw_upper))]

    z1_lower, z1_upper = affine_interval(param["w1"], param["b1"], x_std_lower, x_std_upper)
    h1_lower, h1_upper = relu_interval(z1_lower, z1_upper)

    z_lower = [z1_lower]
    z_upper = [z1_upper]
    h_lower = [h1_lower]
    h_upper = [h1_upper]

    if param.get("w2") and param.get("b2"):
        z2_lower, z2_upper = affine_interval(param["w2"], param["b2"], h1_lower, h1_upper)
        h2_lower, h2_upper = relu_interval(z2_lower, z2_upper)
        z_lower.append(z2_lower)
        z_upper.append(z2_upper)
        h_lower.append(h2_lower)
        h_upper.append(h2_upper)
    elif len(bound.get("z_lower", [])) > 1:
        z_lower.append([])
        z_upper.append([])
        h_lower.append([])
        h_upper.append([])

    bound["z_lower"] = z_lower
    bound["z_upper"] = z_upper
    bound["h_lower"] = h_lower
    bound["h_upper"] = h_upper

def update_sync_damping_feature_bounds(param, bound, gen_data, control):
    input_bounds = bound.get("input_bounds")
    if input_bounds is None:
        return

    feature_cols = list(param["feature_cols"])
    raw_lower = [float(v) for v in input_bounds["raw_lower"]]
    raw_upper = [float(v) for v in input_bounds["raw_upper"]]
    col_index = {col: i for i, col in enumerate(feature_cols)}
    if "D_syn" not in col_index and "D_sys" not in col_index:
        return

    s_base = float(control.get("S_base", 100.0))
    d_unit_raw = float(control.get("D_unit_raw", 50.0))
    vsm_capacity_mw = float(control.get("virtual_inertia_capacity_mw", 150.0))
    d_storage_raw = float(control.get("D_storage_raw", control.get("D_unit_raw", 50.0)))

    d_syn_lower = 0.0
    d_syn_upper = 0.0
    for i in range(1, 5):
        u_col = f"u{i}"
        coeff = d_unit_raw * float(gen_data.loc[f"G{i}", "Pmax"]) / s_base
        if u_col in col_index:
            idx = col_index[u_col]
            d_syn_lower += coeff * raw_lower[idx]
            d_syn_upper += coeff * raw_upper[idx]
        else:
            d_syn_upper += coeff

    if "D_syn" in col_index:
        d_syn_idx = col_index["D_syn"]
        raw_lower[d_syn_idx] = d_syn_lower
        raw_upper[d_syn_idx] = d_syn_upper

    if "D_sys" in col_index:
        d_wind_lower = raw_lower[col_index["D_wind"]] if "D_wind" in col_index else 2.0 * d_unit_raw * vsm_capacity_mw / s_base
        d_wind_upper = raw_upper[col_index["D_wind"]] if "D_wind" in col_index else 2.0 * d_unit_raw * vsm_capacity_mw / s_base
        d_ess_lower = raw_lower[col_index["D_ess"]] if "D_ess" in col_index else d_storage_raw * vsm_capacity_mw / s_base
        d_ess_upper = raw_upper[col_index["D_ess"]] if "D_ess" in col_index else d_storage_raw * vsm_capacity_mw / s_base
        d_pv_feature = d_unit_raw * vsm_capacity_mw / s_base
        d_sys_idx = col_index["D_sys"]
        raw_lower[d_sys_idx] = d_syn_lower + d_wind_lower + d_ess_lower + d_pv_feature
        raw_upper[d_sys_idx] = d_syn_upper + d_wind_upper + d_ess_upper + d_pv_feature

    input_bounds["raw_lower"] = raw_lower
    input_bounds["raw_upper"] = raw_upper
    recompute_nn_bound_intervals(param, bound)

def update_spatial_support_feature_bounds(param, bound):
    input_bounds = bound.get("input_bounds")
    if input_bounds is None:
        return

    feature_cols = list(param["feature_cols"])
    col_index = {col: i for i, col in enumerate(feature_cols)}
    spatial_features = [col for col in NN_SPATIAL_FEATURE_UNIT_MAP if col in col_index]
    if not spatial_features:
        return

    raw_lower = [float(v) for v in input_bounds["raw_lower"]]
    raw_upper = [float(v) for v in input_bounds["raw_upper"]]
    candidate_buses = set(FIXED_FALSE_BUS_BY_TYPE.values())
    candidate_buses.update(RESPONSE_FORMULA_DEVICE_BUS[f"G{i}"] for i in range(1, 5))

    for feature_name in spatial_features:
        unit_id = NN_SPATIAL_FEATURE_UNIT_MAP[feature_name]
        values = [
            float(RESPONSE_SPATIAL_SUPPORT_BY_BUS[bus][unit_id])
            for bus in candidate_buses
        ]
        idx = col_index[feature_name]
        raw_lower[idx] = min(raw_lower[idx], min(values))
        raw_upper[idx] = max(raw_upper[idx], max(values))

    input_bounds["raw_lower"] = raw_lower
    input_bounds["raw_upper"] = raw_upper
    if "std_lower" in input_bounds and "std_upper" in input_bounds:
        x_mean = [float(v) for v in param["x_mean"]]
        x_sd = [float(v) for v in param["x_sd"]]
        input_bounds["std_lower"] = [
            (raw_lower[i] - x_mean[i]) / x_sd[i]
            for i in range(len(raw_lower))
        ]
        input_bounds["std_upper"] = [
            (raw_upper[i] - x_mean[i]) / x_sd[i]
            for i in range(len(raw_upper))
        ]
    recompute_nn_bound_intervals(param, bound)

def is_numeric_constant(expr):
    return isinstance(expr, (int, float, np.integer, np.floating))

def clip_value(value, lower=None, upper=None):
    value = float(value)
    if lower is not None:
        value = max(float(lower), value)
    if upper is not None:
        value = min(float(upper), value)
    return value

def add_feature_bound_constr(model, expr, lower, upper, name):
    lower = float(lower)
    upper = float(upper)
    if is_numeric_constant(expr):
        value = float(expr)
        if value < lower - 1e-8 or value > upper + 1e-8:
            raise ValueError(f"NN feature {name}={value} is outside training bounds [{lower}, {upper}].")
        return
    model.addConstr(expr >= lower, name=f"{name}_lb")
    model.addConstr(expr <= upper, name=f"{name}_ub")

def add_relu_big_m(model, z_expr, lower, upper, name, start_value=None):
    lower = float(lower)
    upper = float(upper)
    if upper <= 0.0:
        a = model.addVar(lb=0.0, ub=0.0, name=f"{name}_relu")
        if start_value is not None:
            a.Start = 0.0
        return a
    if lower >= 0.0:
        a = model.addVar(lb=lower, ub=upper, name=f"{name}_relu")
        if start_value is not None:
            a.Start = min(upper, max(lower, float(start_value)))
        model.addConstr(a == z_expr, name=f"{name}_relu_active")
        return a

    a = model.addVar(lb=0.0, ub=max(0.0, upper), name=f"{name}_relu")
    is_active = model.addVar(vtype=GRB.BINARY, name=f"{name}_relu_bin")
    if start_value is not None:
        z_start = float(start_value)
        a.Start = min(max(0.0, upper), max(0.0, z_start))
        is_active.Start = 1.0 if z_start >= 0.0 else 0.0
    model.addConstr(a >= z_expr, name=f"{name}_relu_lb_z")
    model.addConstr(a >= 0.0, name=f"{name}_relu_lb_0")
    model.addConstr(a <= z_expr - lower * (1 - is_active), name=f"{name}_relu_ub_z")
    model.addConstr(a <= upper * is_active, name=f"{name}_relu_ub_0")
    return a

def add_relu_layer(model, inputs, weights_by_input, bias, z_lower, z_upper, name, input_starts=None):
    activations = []
    activation_starts = [] if input_starts is not None else None
    for j, b_j in enumerate(bias):
        z = model.addVar(lb=float(z_lower[j]), ub=float(z_upper[j]), name=f"{name}_z{j}")
        z_start = None
        if input_starts is not None:
            z_start = float(b_j) + sum(float(weights_by_input[i][j]) * float(input_starts[i]) for i in range(len(inputs)))
            z.Start = min(float(z_upper[j]), max(float(z_lower[j]), z_start))
        model.addConstr(
            z == float(b_j) + gp.quicksum(float(weights_by_input[i][j]) * inputs[i] for i in range(len(inputs))),
            name=f"{name}_zdef{j}",
        )
        activations.append(add_relu_big_m(model, z, z_lower[j], z_upper[j], f"{name}_h{j}", z_start))
        if activation_starts is not None:
            activation_starts.append(max(0.0, z_start))
    return activations, activation_starts

def add_min_big_m(model, values, lower, upper, name, value_starts=None):
    global_lower = min(float(v) for v in lower)
    global_upper = min(float(v) for v in upper)
    y_min = model.addVar(lb=global_lower, ub=global_upper, name=f"{name}_min")
    choose = model.addVars(len(values), vtype=GRB.BINARY, name=f"{name}_min_choose")
    if value_starts is not None:
        min_idx = min(range(len(value_starts)), key=lambda i: float(value_starts[i]))
        y_min.Start = min(global_upper, max(global_lower, float(value_starts[min_idx])))
        for i in range(len(value_starts)):
            choose[i].Start = 1.0 if i == min_idx else 0.0
    model.addConstr(gp.quicksum(choose[i] for i in range(len(values))) == 1, name=f"{name}_min_choose_one")
    for i, value in enumerate(values):
        model.addConstr(y_min <= value, name=f"{name}_min_le_{i}")
        big_m = float(upper[i]) - global_lower
        model.addConstr(y_min >= value - big_m * (1 - choose[i]), name=f"{name}_min_ge_{i}")
    return y_min

def add_quantile_relu_nn(
    model,
    param,
    feature_exprs,
    name,
    quantile=QUANTILE_NN_POINT_QUANTILE,
    bound=None,
    processed_output=True,
    enforce_input_bounds=QUANTILE_NN_ENFORCE_INPUT_BOUNDS,
    feature_starts=None,
):
    if bound is None:
        raise ValueError("best_quantile_bound is required for SCUC NN embedding.")

    feature_cols = list(param["feature_cols"])
    quantiles = [float(q) for q in param["quantiles"]]
    q_index = quantiles.index(float(quantile))

    missing = [col for col in feature_cols if col not in feature_exprs]
    if missing:
        raise KeyError(f"Missing feature expressions for NN input columns: {missing}")

    if enforce_input_bounds:
        input_bounds = bound.get("input_bounds")
        if input_bounds is None:
            raise ValueError("best_quantile_bound must contain input_bounds when input bound enforcement is enabled.")
        raw_lower = [float(v) for v in input_bounds["raw_lower"]]
        raw_upper = [float(v) for v in input_bounds["raw_upper"]]
        for i, col in enumerate(feature_cols):
            safe_col = re.sub(r"[^A-Za-z0-9_]", "_", col)
            add_feature_bound_constr(model, feature_exprs[col], raw_lower[i], raw_upper[i], f"{name}_input_{safe_col}")

    x_mean = [float(v) for v in param["x_mean"]]
    x_sd = [float(v) for v in param["x_sd"]]
    x_std = [
        (feature_exprs[col] - x_mean[i]) * (1.0 / x_sd[i])
        for i, col in enumerate(feature_cols)
    ]
    x_std_starts = None
    if feature_starts is not None:
        x_std_starts = [
            (float(feature_starts[col]) - x_mean[i]) * (1.0 / x_sd[i])
            for i, col in enumerate(feature_cols)
        ]

    h1, h1_starts = add_relu_layer(
        model,
        x_std,
        param["w1"],
        param["b1"],
        bound["z_lower"][0],
        bound["z_upper"][0],
        f"{name}_l1",
        x_std_starts,
    )

    if param.get("w2") and param.get("b2"):
        h_last, h_last_starts = add_relu_layer(
            model,
            h1,
            param["w2"],
            param["b2"],
            bound["z_lower"][1],
            bound["z_upper"][1],
            f"{name}_l2",
            h1_starts,
        )
        h_lower = [float(v) for v in bound["h_lower"][1]]
        h_upper = [float(v) for v in bound["h_upper"][1]]
    else:
        h_last = h1
        h_last_starts = h1_starts
        h_lower = [float(v) for v in bound["h_lower"][0]]
        h_upper = [float(v) for v in bound["h_upper"][0]]

    raw_lower, raw_upper = output_bounds(param, h_lower, h_upper)
    raw_outputs = []
    raw_output_starts = [] if h_last_starts is not None else None
    for q_pos, q in enumerate(quantiles):
        raw_q = model.addVar(lb=raw_lower[q_pos], ub=raw_upper[q_pos], name=f"{name}_raw_q{q:g}")
        if h_last_starts is not None:
            raw_start = float(param["y_mean"]) + float(param["y_sd"]) * (
                float(param["bq"][q_pos])
                + sum(float(param["wq"][j][q_pos]) * float(h_last_starts[j]) for j in range(len(h_last_starts)))
            )
            raw_q.Start = min(float(raw_upper[q_pos]), max(float(raw_lower[q_pos]), raw_start))
            raw_output_starts.append(raw_start)
        model.addConstr(
            raw_q
            == float(param["y_mean"])
            + float(param["y_sd"])
            * (
                float(param["bq"][q_pos])
                + gp.quicksum(float(param["wq"][j][q_pos]) * h_last[j] for j in range(len(h_last)))
            ),
            name=f"{name}_raw_q{q:g}_def",
        )
        raw_outputs.append(raw_q)

    raw_head = raw_outputs[q_index]
    if processed_output and bool(param.get("sort_quantiles", True)):
        if q_index != 0:
            raise NotImplementedError("Exact sorted quantile embedding is implemented here for the lowest quantile only.")
        q_before_nonnegative = add_min_big_m(model, raw_outputs, raw_lower, raw_upper, f"{name}_q{quantile:g}", raw_output_starts)
        q_lower = min(raw_lower)
        q_upper = min(raw_upper)
        q_start = min(raw_output_starts) if raw_output_starts is not None else None
    else:
        q_before_nonnegative = raw_head
        q_lower = raw_lower[q_index]
        q_upper = raw_upper[q_index]
        q_start = raw_output_starts[q_index] if raw_output_starts is not None else None

    if bool(param.get("nonnegative_output", True)):
        q_pred = add_relu_big_m(model, q_before_nonnegative, q_lower, q_upper, f"{name}_q{quantile:g}_nonneg", q_start)
    else:
        q_pred = q_before_nonnegative

    return {
        "prediction": q_pred,
        "raw_outputs": raw_outputs,
        "raw_head": raw_head,
        "hidden": h_last,
        "raw_bounds": (raw_lower, raw_upper),
    }

POWER_RESPONSE_NN_PARAM, POWER_RESPONSE_NN_TRAINING_BOUND = load_power_response_bundle(POWER_RESPONSE_NN_BUNDLE_PATH)

QUANTILE_NN_PARAM, QUANTILE_NN_BOUND = load_quantile_relu_bundle()

update_sync_damping_feature_bounds(QUANTILE_NN_PARAM, QUANTILE_NN_BOUND, gen_data, CONTROL)

update_spatial_support_feature_bounds(QUANTILE_NN_PARAM, QUANTILE_NN_BOUND)

MODEL_VERSION = "SCUC_VSM_FREQ_METRIC_V36_MLFRC4_100MS_Q05_MIMO_RESERVE_BIGM_GENCOST_PWL10"

gen_data

def solve_dispatch_scenario(
    scenario_id,
    scenario_profile,
    gen_data,
    renewable_units,
    storage,
    control,
    frequency_limits,
    frequency_events,
    time_limit=120,
    mip_gap=1e-4,
    output_flag=0,
):
    if not GUROBI_AVAILABLE:
        raise RuntimeError("gurobipy/Gurobi is not available in the current kernel.")

    df = scenario_profile.sort_values("hour").reset_index(drop=True)
    if len(df) != 24:
        raise ValueError(f"Scenario {scenario_id} must contain 24 hourly rows, got {len(df)}.")

    T = list(range(len(df)))
    E = list(range(len(df) + 1))
    G = list(gen_data.index)
    R = list(renewable_units.keys())
    # Only wind VSM units have renewable virtual inertia; solar PV has droop/reserve only.
    R_INERTIA = [r for r in R if renewable_units[r].get("has_inertia", False)]
    if "solar" in R_INERTIA:
        raise ValueError("Solar PV must not be included in R_INERTIA because it has no virtual inertia.")
    K = list(frequency_events["event"])

    load = {t: float(df.loc[t, "load_MW"]) for t in T}
    avail = {
        (r, t): float(df.loc[t, renewable_units[r]["column"]])
        for r in R
        for t in T
    }
    event_info = frequency_events.set_index("event").to_dict("index")
    largest_gen_loss_events = [k for k in K if event_info[k]["gen_loss_mode"] == "largest_online_pg"]
    largest_loss_big_m = max(float(gen_data.loc[g, "Pmax"]) for g in G)

    s_base = float(control.get("S_base", 100.0))
    f_base = float(frequency_limits.get("frequency_base_hz", 50.0))
    vsm_capacity_mw = float(control.get("virtual_inertia_capacity_mw", 150.0))
    h_to_m_factor = float(control.get("H_to_M_factor", 2.0))
    partition_inertia_min = float(control.get("partition_inertia_min", 2.0))
    reserve_capacity_ratio = float(control.get("reserve_capacity_ratio", 0.20))
    sync_reserve_capacity_ratio = float(control.get("sync_reserve_capacity_ratio", reserve_capacity_ratio))
    vm_reserve_capacity_ratio = float(control.get("vm_reserve_capacity_ratio", reserve_capacity_ratio))
    vm_nonload_reserve_min = float(control.get("vm_nonload_reserve_min_mw", control.get("renewable_nonload_min_mw", 35.0)))
    vm_required_reserve = max(vm_nonload_reserve_min, vm_reserve_capacity_ratio * vsm_capacity_mw)
    enforce_vm_reserve_min = bool(control.get("enforce_vm_reserve_min", False))
    sync_total_capacity_mw = sum(float(gen_data.loc[g, "Pmax"]) for g in G)
    vm_total_capacity_mw = (len(R) + 1) * vsm_capacity_mw
    eight_unit_total_capacity_mw = sync_total_capacity_mw + vm_total_capacity_mw
    eight_unit_reserve_min_mw = float(control.get("eight_unit_reserve_min_mw", reserve_capacity_ratio * eight_unit_total_capacity_mw))
    # area1_reserve_min = float(control.get("area1_reserve_min_mw", 90.0))
    d_total_value = float(control.get("D_total", 550.0))
    d_unit_raw = float(control.get("D_unit_raw", 50.0))
    d_storage_raw = float(control.get("D_storage_raw", 100.0))
    droop_response_factor = float(control.get("droop_response_factor", 25.0))
    turbine_fast_response_fraction = float(control.get("turbine_fast_response_fraction", 0.30))
    rg_feature_index = list(QUANTILE_NN_PARAM["feature_cols"]).index("Rg")
    nn_rg_per_mw_factor_default = (
        float(QUANTILE_NN_BOUND["input_bounds"]["raw_upper"][rg_feature_index])
        / sync_total_capacity_mw
    )
    nn_rg_per_mw_factor = float(control.get("nn_rg_per_mw_factor", nn_rg_per_mw_factor_default))
    nn_input_bounds = QUANTILE_NN_BOUND.get("input_bounds", {})
    nn_feature_cols = list(QUANTILE_NN_PARAM["feature_cols"])
    nn_raw_lower = {
        col: float(nn_input_bounds.get("raw_lower", [])[idx])
        for idx, col in enumerate(nn_feature_cols)
    } if nn_input_bounds else {}
    nn_raw_upper = {
        col: float(nn_input_bounds.get("raw_upper", [])[idx])
        for idx, col in enumerate(nn_feature_cols)
    } if nn_input_bounds else {}
    max_rocof = float(frequency_limits["max_RoCoF"])
    response_margin_mw = float(control.get("response_margin_mw", 35.0))
    emergency_reserve_unit_cost = float(control.get("c_em", control.get("emergency_reserve_cost", 60.0)))

    partition_unit_ids = ["G1", "G2", "G3", "G4"]
    missing_partition_units = [g for g in partition_unit_ids if g not in G]
    if missing_partition_units:
        raise ValueError(f"Missing generator(s) required by partition inertia constraints: {missing_partition_units}")
    partition_renewable_ids = ["wind_onshore", "wind_offshore"]
    missing_partition_renewables = [r for r in partition_renewable_ids if r not in R_INERTIA]
    if missing_partition_renewables:
        raise ValueError(f"Missing VSM renewable(s) required by partition inertia constraints: {missing_partition_renewables}")

    rocof_slack_scale = max(float(frequency_limits.get("rocof_slack_scale", max_rocof)), 1e-6)

    m = gp.Model(f"SCUC_VSM_{scenario_id}")
    m.Params.TimeLimit = time_limit
    m.Params.MIPGap = mip_gap
    m.Params.OutputFlag = output_flag
    # Reserve constraints use Big-M; generation cost uses a 10-segment linear epigraph.
    m.Params.NonConvex = 0
    m.Params.MIPFocus = 1
    m.Params.Heuristics = 0.2
    m.Params.StartNodeLimit = 5000
    m.Params.NoRelHeurTime = float(os.environ.get("MLFRC4_NOREL_HEUR_TIME", 60.0))

    u = m.addVars(G, T, vtype=GRB.BINARY, name="u")
    y = m.addVars(G, T, vtype=GRB.BINARY, name="startup")
    z = m.addVars(G, T, vtype=GRB.BINARY, name="shutdown")
    pg = m.addVars(G, T, lb=0.0, name="pg")
    rg = m.addVars(G, T, lb=0.0, name="rg")

    curt = m.addVars(R, T, lb=0.0, name="renew_curtail")
    r_ren = m.addVars(R, T, lb=0.0, name="renew_response")
    m_ren = m.addVars(R_INERTIA, T, lb=0.0, ub=control["M_vsm_max"], name="renew_inertia_coeff")

    p_ch = m.addVars(T, lb=0.0, ub=storage["P_ch_max"], name="p_charge")
    p_dis = m.addVars(T, lb=0.0, ub=storage["P_dis_max"], name="p_discharge")
    b_ch = m.addVars(T, vtype=GRB.BINARY, name="is_charging")
    b_dis = m.addVars(T, vtype=GRB.BINARY, name="is_discharging")
    e_b = m.addVars(E, lb=storage["E_min"], ub=storage["E_max"], name="energy")
    r_b = m.addVars(T, lb=0.0, ub=storage["R_max"], name="battery_response")
    m_b = m.addVars(T, lb=control["M_vsm_min"], ub=control["M_vsm_max"], name="battery_inertia_coeff")

    load_shed = m.addVars(T, lb=0.0, name="load_shed")
    event_loss = m.addVars(K, T, lb=0.0, name="event_loss")
    largest_loss_select = m.addVars(largest_gen_loss_events, G, T, vtype=GRB.BINARY, name="largest_loss_select")
    post_loss_online = m.addVars(largest_gen_loss_events, G, T, lb=0.0, ub=1.0, name="post_loss_online")
    eps_M = m.addVars(K, T, lb=0.0, name="slack_rocof")
    risk_index = m.addVars(K, T, lb=0.0, name="risk_index")
    zeta = m.addVars(T, lb=0.0, name="cvar_zeta")
    q_tail = m.addVars(K, T, lb=0.0, name="cvar_excess")
    emergency_reserve_shortfall = m.addVars(RESPONSE_RATIO_UNITS, K, T, lb=0.0, name="emergency_reserve_shortfall")

    start_values = {}

    def set_start(var, value):
        value = float(value)
        var.Start = value
        start_values[id(var)] = value
        return value

    def get_start(var, default=0.0):
        return float(start_values.get(id(var), default))

    mip_start_df, mip_start_path = (None, None) if MIP_START_MODE == "none" else load_mip_start_schedule(scenario_id)
    if mip_start_df is not None:
        print(f"Using {MIP_START_MODE} MIP start for {scenario_id}: {mip_start_path}")
        mip_start_by_hour = {
            int(row["hour"]): row
            for _, row in mip_start_df.iterrows()
        }
        for t in T:
            hour = int(df.loc[t, "hour"])
            if hour not in mip_start_by_hour:
                continue
            row = mip_start_by_hour[hour]
            for g in G:
                u_col = f"{g}_u"
                pg_col = f"{g}_pg_MW"
                rg_col = f"{g}_reserve_MW"
                if u_col in row:
                    set_start(u[g, t], min(1.0, max(0.0, round(float(row[u_col])))))
                if MIP_START_MODE == "full" and pg_col in row:
                    set_start(pg[g, t], min(float(gen_data.loc[g, "Pmax"]), max(0.0, float(row[pg_col]))))
                if MIP_START_MODE == "full" and rg_col in row:
                    set_start(rg[g, t], min(float(gen_data.loc[g, "Pmax"]), max(0.0, float(row[rg_col]))))
                if f"{g}_startup" in row:
                    set_start(y[g, t], min(1.0, max(0.0, round(float(row[f"{g}_startup"])))))
                if f"{g}_shutdown" in row:
                    set_start(z[g, t], min(1.0, max(0.0, round(float(row[f"{g}_shutdown"])))))

            for r in R:
                curt_col = f"{r}_curtail_MW"
                response_col = f"{r}_response_MW"
                if MIP_START_MODE == "full" and curt_col in row:
                    set_start(curt[r, t], min(avail[r, t], max(0.0, float(row[curt_col]))))
                if MIP_START_MODE == "full" and response_col in row:
                    set_start(r_ren[r, t], min(control["lambda_FR"] * vsm_capacity_mw, max(0.0, float(row[response_col]))))
                if MIP_START_MODE == "full" and r in R_INERTIA and f"{r}_M_coeff" in row:
                    set_start(m_ren[r, t], min(control["M_vsm_max"], max(control["M_vsm_min"], float(row[f"{r}_M_coeff"]))))

            if MIP_START_MODE == "full" and "P_VM1_reserve" in nn_raw_lower and "wind_onshore" in R:
                target = nn_raw_lower["P_VM1_reserve"]
                current = get_start(curt["wind_onshore", t]) + get_start(r_ren["wind_onshore", t])
                if current < target:
                    set_start(r_ren["wind_onshore", t], min(control["lambda_FR"] * vsm_capacity_mw, get_start(r_ren["wind_onshore", t]) + target - current))
            if MIP_START_MODE == "full" and "P_VM2_reserve" in nn_raw_lower and "solar" in R:
                target = nn_raw_lower["P_VM2_reserve"]
                current = get_start(curt["solar", t]) + get_start(r_ren["solar", t])
                if current < target:
                    set_start(r_ren["solar", t], min(control["lambda_FR"] * vsm_capacity_mw, get_start(r_ren["solar", t]) + target - current))
            if MIP_START_MODE == "full" and "P_VM3_reserve" in nn_raw_lower and "wind_offshore" in R:
                target = nn_raw_lower["P_VM3_reserve"]
                current = get_start(curt["wind_offshore", t]) + get_start(r_ren["wind_offshore", t])
                if current < target:
                    set_start(r_ren["wind_offshore", t], min(control["lambda_FR"] * vsm_capacity_mw, get_start(r_ren["wind_offshore", t]) + target - current))

            if MIP_START_MODE == "full" and "p_charge_MW" in row:
                set_start(p_ch[t], min(storage["P_ch_max"], max(0.0, float(row["p_charge_MW"]))))
            if MIP_START_MODE == "full" and "p_discharge_MW" in row:
                set_start(p_dis[t], min(storage["P_dis_max"], max(0.0, float(row["p_discharge_MW"]))))
            if MIP_START_MODE == "full":
                set_start(b_ch[t], 1.0 if get_start(p_ch[t]) > 1e-6 else 0.0)
                set_start(b_dis[t], 1.0 if get_start(p_dis[t]) > 1e-6 else 0.0)
            if MIP_START_MODE == "full" and "energy_MWh_start" in row:
                set_start(e_b[t], min(storage["E_max"], max(storage["E_min"], float(row["energy_MWh_start"]))))
            if MIP_START_MODE == "full" and "battery_response_MW" in row:
                r_b_start = float(row["battery_response_MW"])
            else:
                r_b_start = storage["R_max"] * 0.5
            if MIP_START_MODE == "full":
                set_start(r_b[t], min(storage["R_max"], max(0.0, r_b_start)))
            if MIP_START_MODE == "full" and "battery_M_coeff" in row:
                set_start(m_b[t], min(control["M_vsm_max"], max(control["M_vsm_min"], float(row["battery_M_coeff"]))))
            if MIP_START_MODE == "full":
                set_start(load_shed[t], 0.0)
        if MIP_START_MODE == "full" and len(T) in E and "energy_MWh_end" in mip_start_df.columns:
            set_start(e_b[len(T)], min(storage["E_max"], max(storage["E_min"], float(mip_start_df.iloc[-1]["energy_MWh_end"]))))

        for k in largest_gen_loss_events if MIP_START_MODE == "full" else []:
            for t in T:
                best_g = max(
                    G,
                    key=lambda g: get_start(pg[g, t]),
                )
                for g in G:
                    selected = 1.0 if g == best_g else 0.0
                    set_start(largest_loss_select[k, g, t], selected)
                    set_start(post_loss_online[k, g, t], max(0.0, get_start(u[g, t]) - selected))
                set_start(event_loss[k, t], get_start(pg[best_g, t]))

    for g in G:
        pmax = float(gen_data.loc[g, "Pmax"])
        pmin = float(gen_data.loc[g, "Pmin"])
        ru = float(gen_data.loc[g, "RampUp"])
        rd = float(gen_data.loc[g, "RampDown"])
        init_u = int(gen_data.loc[g, "initial_status"])
        init_p = float(gen_data.loc[g, "initial_pg"])
        min_up = int(gen_data.loc[g, "MinUp"])
        min_down = int(gen_data.loc[g, "MinDown"])

        for t in T:
            m.addConstr(pg[g, t] >= pmin * u[g, t], name=f"gen_min_{g}_{t}")
            m.addConstr(pg[g, t] <= pmax * u[g, t], name=f"gen_max_{g}_{t}")
            m.addConstr(pg[g, t] + rg[g, t] <= pmax * u[g, t], name=f"gen_reserve_headroom_{g}_{t}")
            m.addConstr(rg[g, t] >= sync_reserve_capacity_ratio * pmax * u[g, t], name=f"gen_reserve_capacity_ratio_min_{g}_{t}")
            m.addConstr(y[g, t] + z[g, t] <= 1, name=f"startup_shutdown_mutex_{g}_{t}")

            if t == 0:
                m.addConstr(u[g, t] - init_u == y[g, t] - z[g, t], name=f"status_logic_{g}_{t}")
                m.addConstr(pg[g, t] - init_p <= ru * init_u + pmax * y[g, t], name=f"ramp_up_{g}_{t}")
                m.addConstr(init_p - pg[g, t] <= rd * u[g, t] + pmax * z[g, t], name=f"ramp_down_{g}_{t}")
            else:
                m.addConstr(u[g, t] - u[g, t - 1] == y[g, t] - z[g, t], name=f"status_logic_{g}_{t}")
                m.addConstr(pg[g, t] - pg[g, t - 1] <= ru * u[g, t - 1] + pmax * y[g, t], name=f"ramp_up_{g}_{t}")
                m.addConstr(pg[g, t - 1] - pg[g, t] <= rd * u[g, t] + pmax * z[g, t], name=f"ramp_down_{g}_{t}")

            up_window = [tau for tau in T if t <= tau < min(len(T), t + min_up)]
            down_window = [tau for tau in T if t <= tau < min(len(T), t + min_down)]
            m.addConstr(gp.quicksum(u[g, tau] for tau in up_window) >= len(up_window) * y[g, t], name=f"min_up_{g}_{t}")
            m.addConstr(gp.quicksum(1 - u[g, tau] for tau in down_window) >= len(down_window) * z[g, t], name=f"min_down_{g}_{t}")

    for r in R:
        for t in T:
            m.addConstr(curt[r, t] <= control["lambda_CU"] * avail[r, t], name=f"curtail_limit_{r}_{t}")
            m.addConstr(r_ren[r, t] <= control["lambda_FR"] * vsm_capacity_mw, name=f"renew_response_limit_{r}_{t}")
            if enforce_vm_reserve_min:
                m.addConstr(curt[r, t] + r_ren[r, t] >= vm_required_reserve, name=f"renew_nonload_min_{r}_{t}")
            if r in R_INERTIA:
                m.addConstr(m_ren[r, t] >= control["M_vsm_min"], name=f"renew_inertia_min_{r}_{t}")

    m.addConstr(e_b[0] == storage["E_initial"], name="initial_energy")
    for t in T:
        m.addConstr(p_ch[t] <= storage["P_ch_max"] * b_ch[t], name=f"charge_power_{t}")
        m.addConstr(p_dis[t] <= storage["P_dis_max"] * b_dis[t], name=f"discharge_power_{t}")
        m.addConstr(b_ch[t] + b_dis[t] <= 1, name=f"storage_mutex_{t}")
        m.addConstr(
            e_b[t + 1] == e_b[t] + storage["eta_ch"] * p_ch[t] * DT_H - p_dis[t] * DT_H / storage["eta_dis"],
            name=f"energy_balance_{t}",
        )
        m.addConstr(r_b[t] <= storage["P_dis_max"] - p_dis[t] + p_ch[t], name=f"battery_response_headroom_{t}")
        m.addConstr(r_b[t] * storage["response_duration_h"] <= (e_b[t] - storage["E_min"]) * storage["eta_dis"], name=f"battery_response_energy_{t}")
        if enforce_vm_reserve_min:
            m.addConstr(r_b[t] >= vm_required_reserve, name=f"battery_nonload_reserve_min_{t}")
    m.addConstr(e_b[len(T)] >= storage["E_final_min"], name="final_energy_min")

    # for t in T:
    #     area1_reserve = (
    #         curt["wind_onshore", t]
    #         + r_ren["wind_onshore", t]
    #         + curt["solar", t]
    #         + r_ren["solar", t]
    #         + float(gen_data.loc["G1", "Pmax"]) * u["G1", t]
    #         - pg["G1", t]
    #     )
    #     m.addConstr(area1_reserve >= area1_reserve_min, name=f"area1_reserve_min_{t}")

    for t in T:
        h_v1_equiv = (m_ren["wind_onshore", t] / h_to_m_factor) * vsm_capacity_mw / s_base
        h_v2_equiv = (m_ren["wind_offshore", t] / h_to_m_factor) * vsm_capacity_mw / s_base
        h_v3_equiv = (m_b[t] / h_to_m_factor) * vsm_capacity_mw / s_base
        m.addConstr(
            h_v1_equiv + float(gen_data.loc["G1", "inertia_s"]) * u["G1", t] >= partition_inertia_min,
            name=f"partition_inertia_area1_{t}",
        )
        m.addConstr(
            h_v2_equiv
            + float(gen_data.loc["G2", "inertia_s"]) * u["G2", t]
            + float(gen_data.loc["G3", "inertia_s"]) * u["G3", t]
            >= partition_inertia_min,
            name=f"partition_inertia_area2_{t}",
        )
        m.addConstr(
            h_v3_equiv + float(gen_data.loc["G4", "inertia_s"]) * u["G4", t] >= partition_inertia_min,
            name=f"partition_inertia_area3_{t}",
        )

    for t in T:
        renewable_injection = gp.quicksum(avail[r, t] - curt[r, t] for r in R)
        thermal_generation = gp.quicksum(pg[g, t] for g in G)
        m.addConstr(
            thermal_generation + renewable_injection + p_dis[t] - p_ch[t] + load_shed[t] == load[t],
            name=f"power_balance_{t}",
        )

    total_response = {}
    reserve_total = {}
    sync_inertia_coeff = {}
    virtual_inertia_coeff = {}
    total_equiv_inertia_coeff = {}
    rg_coeff = {}
    d_plus_rg_coeff = {}
    total_inertia = {}
    for t in T:
        total_response[t] = gp.quicksum(rg[g, t] for g in G) + gp.quicksum(curt[r, t] + r_ren[r, t] for r in R) + r_b[t]
        thermal_headroom = gp.quicksum(float(gen_data.loc[g, "Pmax"]) * u[g, t] - pg[g, t] for g in G)
        thermal_scheduled_reserve = gp.quicksum(rg[g, t] for g in G)
        renewable_nonload_reserve = gp.quicksum(curt[r, t] + r_ren[r, t] for r in R)
        storage_nonload_reserve = r_b[t]
        reserve_total[t] = thermal_scheduled_reserve + renewable_nonload_reserve + storage_nonload_reserve
        m.addConstr(reserve_total[t] >= eight_unit_reserve_min_mw, name=f"eight_unit_total_reserve_min_{t}")

        sync_inertia_coeff[t] = gp.quicksum(
            float(gen_data.loc[g, "inertia_s"]) * float(gen_data.loc[g, "Pmax"]) * u[g, t] / s_base
            for g in G
        )
        virtual_inertia_coeff[t] = gp.quicksum(
            (m_ren[r, t] / h_to_m_factor) * vsm_capacity_mw / s_base
            for r in R_INERTIA
        ) + (m_b[t] / h_to_m_factor) * vsm_capacity_mw / s_base
        total_equiv_inertia_coeff[t] = sync_inertia_coeff[t] + virtual_inertia_coeff[t]
        total_inertia[t] = total_equiv_inertia_coeff[t] * s_base

        rg_coeff[t] = gp.quicksum(
            nn_rg_per_mw_factor * float(gen_data.loc[g, "Pmax"]) * u[g, t]
            for g in G
        )
        d_plus_rg_coeff[t] = d_total_value + rg_coeff[t]

    sm_unit_map = {g: f"SM{i}" for i, g in enumerate(G, start=1)}
    sm_model_unit_to_gen = {unit_id: g for g, unit_id in sm_unit_map.items()}
    vm_unit_map = {unit: f"VM{idx}" for idx, unit in VM_RENEWABLE_MAP.items()}
    vm_unit_map["battery"] = "VM4"
    vm_model_unit_to_source = {unit_id: unit for unit, unit_id in vm_unit_map.items()}
    vm_capacity = {unit: vsm_capacity_mw for unit in R}
    vm_capacity["battery"] = vsm_capacity_mw

    emergency_reserve_available = {}
    emergency_response_need = {}
    nn_power_response_raw = {}
    nn_local_rocof = {}

    def event_sync_status_expr(k, g, t):
        if event_info[k]["gen_loss_mode"] == "largest_online_pg":
            return post_loss_online[k, g, t]
        return u[g, t]

    def response_unit_online_expr(unit_id, k, t):
        if unit_id in sm_model_unit_to_gen:
            return event_sync_status_expr(k, sm_model_unit_to_gen[unit_id], t)
        return 1.0

    def response_unit_m_coeff_expr(unit_id, k, t):
        if unit_id in sm_model_unit_to_gen:
            g = sm_model_unit_to_gen[unit_id]
            return (
                h_to_m_factor
                * float(gen_data.loc[g, "inertia_s"])
                * float(gen_data.loc[g, "Pmax"])
                * event_sync_status_expr(k, g, t)
                / s_base
            )
        source = vm_model_unit_to_source[unit_id]
        if source == "battery":
            return m_b[t] * vm_capacity[source] / s_base
        if source in R_INERTIA:
            return m_ren[source, t] * vm_capacity[source] / s_base
        return 0.0

    def response_unit_d_coeff_expr(unit_id, k, t):
        if unit_id in sm_model_unit_to_gen:
            g = sm_model_unit_to_gen[unit_id]
            return d_unit_raw * float(gen_data.loc[g, "Pmax"]) * event_sync_status_expr(k, g, t) / s_base
        source = vm_model_unit_to_source[unit_id]
        if source == "battery":
            return d_storage_raw * vm_capacity[source] / s_base
        return d_unit_raw * vm_capacity[source] / s_base

    def response_unit_reserve_expr(unit_id, t):
        if unit_id in sm_model_unit_to_gen:
            return rg[sm_model_unit_to_gen[unit_id], t]
        source = vm_model_unit_to_source[unit_id]
        if source == "battery":
            return r_b[t]
        return curt[source, t] + r_ren[source, t]

    def response_unit_spatial_support_expr(unit_id, k, t):
        false_type = false_type_from_event(k)
        if false_type == 7:
            return gp.quicksum(
                float(RESPONSE_SPATIAL_SUPPORT_BY_BUS[RESPONSE_FORMULA_UNIT_BUS[sm_unit_map[g]]][unit_id])
                * largest_loss_select[k, g, t]
                for g in G
            )
        false_bus = fixed_false_bus_from_type(false_type)
        return float(RESPONSE_SPATIAL_SUPPORT_BY_BUS[false_bus][unit_id])

    def power_response_inputs(k, t, disturbance_mw):
        # Preserve the existing margin once, as an effective MW disturbance.
        return response_features(
            disturbance_mw + response_margin_mw,
            {unit: response_unit_spatial_support_expr(unit, k, t) for unit in RESPONSE_RATIO_UNITS},
            {unit: response_unit_m_coeff_expr(unit, k, t) for unit in RESPONSE_RATIO_UNITS},
            {unit: response_unit_d_coeff_expr(unit, k, t) for unit in RESPONSE_RATIO_UNITS},
            s_base=s_base, h_to_m_factor=h_to_m_factor,
        )

    def power_response_input_bounds(k, t):
        # Big-M must cover the actual dispatch domain, not just training extrema.
        info = event_info[k]
        trip = info["gen_loss_mode"] == "largest_online_pg"
        buses = ([RESPONSE_FORMULA_UNIT_BUS[sm_unit_map[g]] for g in G] if trip
                 else [fixed_false_bus_from_type(false_type_from_event(k))])
        loss_bounds = (0.0, largest_loss_big_m) if trip else (float(info["fixed_loss_mw"]),) * 2
        base = float(info["net_load_delta_ratio"]) * load[t] + response_margin_mw
        bounds = {"False_value": (base + loss_bounds[0], base + loss_bounds[1])}
        for device, unit in DEVICE_TO_UNIT.items():
            spatial = [RESPONSE_SPATIAL_SUPPORT_BY_BUS[bus][unit] for bus in buses]
            bounds["Spirito_" + device] = (min(spatial), max(spatial))
            if unit in sm_model_unit_to_gen:
                g = sm_model_unit_to_gen[unit]
                capacity = float(gen_data.loc[g, "Pmax"])
                bounds["M_" + device] = (0.0, float(gen_data.loc[g, "inertia_s"]) * capacity)
                bounds["D_" + device] = (0.0, d_unit_raw * capacity)
            else:
                source = vm_model_unit_to_source[unit]
                has_inertia = source == "battery" or source in R_INERTIA
                bounds["M_" + device] = ((float(control["M_vsm_min"]) * vm_capacity[source] / h_to_m_factor,
                                           float(control["M_vsm_max"]) * vm_capacity[source] / h_to_m_factor)
                                          if has_inertia else (0.0, 0.0))
                d_value = (d_storage_raw if source == "battery" else d_unit_raw) * vm_capacity[source]
                bounds["D_" + device] = (d_value, d_value)
        return bounds

    def nn_spatial_support_expr(feature_name, k, t):
        unit_id = NN_SPATIAL_FEATURE_UNIT_MAP[feature_name]
        return response_unit_spatial_support_expr(unit_id, k, t)

    def nn_spatial_support_start(feature_name, k, t):
        unit_id = NN_SPATIAL_FEATURE_UNIT_MAP[feature_name]
        false_type = false_type_from_event(k)
        if false_type == 7:
            return sum(
                float(RESPONSE_SPATIAL_SUPPORT_BY_BUS[RESPONSE_FORMULA_UNIT_BUS[sm_unit_map[g]]][unit_id])
                * get_start(largest_loss_select[k, g, t])
                for g in G
            )
        false_bus = fixed_false_bus_from_type(false_type)
        return float(RESPONSE_SPATIAL_SUPPORT_BY_BUS[false_bus][unit_id])

    def nn_frequency_feature_exprs(k, t, disturbance_mw):
        # New_LocalRoCoF bundle inputs start with disturbance-to-device spatial support features.
        sync_status = {
            f"G{i}": u[f"G{i}", t]
            for i in range(1, 5)
        }
        m_syn_expr = gp.quicksum(
            h_to_m_factor
            * float(gen_data.loc[f"G{i}", "inertia_s"])
            * float(gen_data.loc[f"G{i}", "Pmax"])
            * sync_status[f"G{i}"]
            / s_base
            for i in range(1, 5)
        )
        m_wind_expr = (
            m_ren["wind_onshore", t] * vsm_capacity_mw / s_base
            + m_ren["wind_offshore", t] * vsm_capacity_mw / s_base
        )
        m_ess_expr = m_b[t] * vsm_capacity_mw / s_base
        rg_expr = gp.quicksum(
            nn_rg_per_mw_factor
            * float(gen_data.loc[f"G{i}", "Pmax"])
            * sync_status[f"G{i}"]
            for i in range(1, 5)
        )

        # These damping features follow the NN training/input formulas:
        # synchronous units use D_unit_raw scaled by each unit's Pmax/S_base.
        d_syn_feature = gp.quicksum(
            d_unit_raw
            * float(gen_data.loc[f"G{i}", "Pmax"])
            * sync_status[f"G{i}"]
            / s_base
            for i in range(1, 5)
        )
        d_wind_feature = 2.0 * d_unit_raw * vsm_capacity_mw / s_base
        d_ess_feature = d_storage_raw * vsm_capacity_mw / s_base
        d_pv_feature = d_unit_raw * vsm_capacity_mw / s_base
        d_sys_feature = d_syn_feature + d_wind_feature + d_ess_feature + d_pv_feature

        return {
            **{
                feature_name: nn_spatial_support_expr(feature_name, k, t)
                for feature_name in NN_SPATIAL_FEATURE_UNIT_MAP
            },
            "False_value": disturbance_mw,
            "P_SM1": pg["G1", t],
            "P_SM2": pg["G2", t],
            "P_SM3": pg["G3", t],
            "P_SM4": pg["G4", t],
            "P_VM1_reserve": curt["wind_onshore", t] + r_ren["wind_onshore", t],
            "P_VM2_reserve": curt["solar", t] + r_ren["solar", t],
            "P_VM3_reserve": curt["wind_offshore", t] + r_ren["wind_offshore", t],
            "H_V1": m_ren["wind_onshore", t] / h_to_m_factor,
            "H_V2": m_ren["wind_offshore", t] / h_to_m_factor,
            "H_V3": m_b[t] / h_to_m_factor,
            "M_syn": m_syn_expr,
            "M_sys": m_syn_expr + m_wind_expr + m_ess_expr,
            "D_sys": d_sys_feature,
            "Rg": rg_expr,
            "Fg": turbine_fast_response_fraction * rg_expr,
        }

    def nn_frequency_feature_starts(k, t):
        if mip_start_df is None or MIP_START_MODE != "full":
            return None
        if event_info[k]["gen_loss_mode"] == "largest_online_pg":
            false_value = max(get_start(pg[g, t]) for g in G)
        else:
            false_value = float(event_info[k]["fixed_loss_mw"])

        u_start = {
            f"G{i}": get_start(u[f"G{i}", t])
            for i in range(1, 5)
        }
        p_sm = {
            f"G{i}": clip_value(
                get_start(pg[f"G{i}", t]),
                nn_raw_lower.get(f"P_SM{i}"),
                nn_raw_upper.get(f"P_SM{i}"),
            )
            for i in range(1, 5)
        }
        p_vm1 = clip_value(
            get_start(curt["wind_onshore", t]) + get_start(r_ren["wind_onshore", t]),
            nn_raw_lower.get("P_VM1_reserve"),
            nn_raw_upper.get("P_VM1_reserve"),
        )
        p_vm2 = clip_value(
            get_start(curt["solar", t]) + get_start(r_ren["solar", t]),
            nn_raw_lower.get("P_VM2_reserve"),
            nn_raw_upper.get("P_VM2_reserve"),
        )
        p_vm3 = clip_value(
            get_start(curt["wind_offshore", t]) + get_start(r_ren["wind_offshore", t]),
            nn_raw_lower.get("P_VM3_reserve"),
            nn_raw_upper.get("P_VM3_reserve"),
        )
        h_v1 = clip_value(get_start(m_ren["wind_onshore", t], control["M_vsm_min"]) / h_to_m_factor, nn_raw_lower.get("H_V1"), nn_raw_upper.get("H_V1"))
        h_v2 = clip_value(get_start(m_ren["wind_offshore", t], control["M_vsm_min"]) / h_to_m_factor, nn_raw_lower.get("H_V2"), nn_raw_upper.get("H_V2"))
        h_v3 = clip_value(get_start(m_b[t], control["M_vsm_min"]) / h_to_m_factor, nn_raw_lower.get("H_V3"), nn_raw_upper.get("H_V3"))
        m_syn = sum(
            h_to_m_factor
            * float(gen_data.loc[f"G{i}", "inertia_s"])
            * float(gen_data.loc[f"G{i}", "Pmax"])
            * u_start[f"G{i}"]
            / s_base
            for i in range(1, 5)
        )
        m_wind = (h_v1 + h_v2) * h_to_m_factor * vsm_capacity_mw / s_base
        m_ess = h_v3 * h_to_m_factor * vsm_capacity_mw / s_base
        d_syn_feature = sum(
            d_unit_raw * float(gen_data.loc[f"G{i}", "Pmax"]) * u_start[f"G{i}"] / s_base
            for i in range(1, 5)
        )
        d_wind_feature = 2.0 * d_unit_raw * vsm_capacity_mw / s_base
        d_ess_feature = d_storage_raw * vsm_capacity_mw / s_base
        d_pv_feature = d_unit_raw * vsm_capacity_mw / s_base
        rg_start = sum(
            nn_rg_per_mw_factor * float(gen_data.loc[f"G{i}", "Pmax"]) * u_start[f"G{i}"]
            for i in range(1, 5)
        )
        return {
            **{
                feature_name: clip_value(
                    nn_spatial_support_start(feature_name, k, t),
                    nn_raw_lower.get(feature_name),
                    nn_raw_upper.get(feature_name),
                )
                for feature_name in NN_SPATIAL_FEATURE_UNIT_MAP
            },
            "False_value": clip_value(false_value, nn_raw_lower.get("False_value"), nn_raw_upper.get("False_value")),
            "P_SM1": p_sm["G1"],
            "P_SM2": p_sm["G2"],
            "P_SM3": p_sm["G3"],
            "P_SM4": p_sm["G4"],
            "P_VM1_reserve": p_vm1,
            "P_VM2_reserve": p_vm2,
            "P_VM3_reserve": p_vm3,
            "H_V1": h_v1,
            "H_V2": h_v2,
            "H_V3": h_v3,
            "M_syn": clip_value(m_syn, nn_raw_lower.get("M_syn"), nn_raw_upper.get("M_syn")),
            "M_sys": clip_value(m_syn + m_wind + m_ess, nn_raw_lower.get("M_sys"), nn_raw_upper.get("M_sys")),
            "D_sys": clip_value(
                d_syn_feature + d_wind_feature + d_ess_feature + d_pv_feature,
                nn_raw_lower.get("D_sys"),
                nn_raw_upper.get("D_sys"),
            ),
            "Rg": clip_value(rg_start, nn_raw_lower.get("Rg"), nn_raw_upper.get("Rg")),
            "Fg": clip_value(turbine_fast_response_fraction * rg_start, nn_raw_lower.get("Fg"), nn_raw_upper.get("Fg")),
        }

    def solution_value(expr):
        if isinstance(expr, (int, float, np.integer, np.floating)):
            return float(expr)
        if hasattr(expr, "getValue"):
            return float(expr.getValue())
        if hasattr(expr, "X"):
            return float(expr.X)
        return float(expr)

    def event_sync_status(k, g, t):
        if event_info[k]["gen_loss_mode"] == "largest_online_pg":
            return u[g, t].X * (1.0 - largest_loss_select[k, g, t].X)
        return u[g, t].X

    def build_event_ratio_values(k, t):
        m_values = {}
        d_values = {}
        online_values = {}
        outage_unit = ""

        for g in G:
            unit_id = sm_unit_map[g]
            status = event_sync_status(k, g, t)
            if event_info[k]["gen_loss_mode"] == "largest_online_pg" and largest_loss_select[k, g, t].X > 0.5:
                outage_unit = unit_id
            online_values[unit_id] = status
            m_values[unit_id] = h_to_m_factor * float(gen_data.loc[g, "inertia_s"]) * float(gen_data.loc[g, "Pmax"]) * status / s_base
            d_values[unit_id] = d_unit_raw * float(gen_data.loc[g, "Pmax"]) * status / s_base

        for r in R:
            unit_id = vm_unit_map[r]
            online_values[unit_id] = 1.0
            m_values[unit_id] = (m_ren[r, t].X * vm_capacity[r] / s_base) if r in R_INERTIA else 0.0
            d_values[unit_id] = d_unit_raw * vm_capacity[r] / s_base

        online_values["VM4"] = 1.0
        m_values["VM4"] = m_b[t].X * vm_capacity["battery"] / s_base
        d_values["VM4"] = d_storage_raw * vm_capacity["battery"] / s_base

        total_m = sum(m_values.values())
        total_d = sum(d_values.values())
        false_type = false_type_from_event(k)
        if false_type == 7:
            false_bus = RESPONSE_FORMULA_UNIT_BUS[outage_unit] if outage_unit else np.nan
        else:
            false_bus = fixed_false_bus_from_type(false_type)
        gt_fault = gt_fault_from_false_type(false_type)
        values = {
            "outage_unit_for_event": outage_unit,
            "False_bus_for_event": false_bus,
            "GT_fault": gt_fault,
            "M_total_for_ratio": total_m,
            "D_total_for_ratio": total_d,
        }
        for unit_id in ["SM1", "SM2", "SM3", "SM4", "VM1", "VM2", "VM3", "VM4"]:
            values[f"{unit_id}_online_for_event"] = online_values.get(unit_id, 0.0)
            values[f"{unit_id}_M_coeff_event"] = m_values.get(unit_id, 0.0)
            values[f"{unit_id}_D_coeff_event"] = d_values.get(unit_id, 0.0)
            values[f"{unit_id}_M_ratio"] = m_values.get(unit_id, 0.0) / total_m if total_m > 1e-9 else 0.0
            values[f"{unit_id}_D_ratio"] = d_values.get(unit_id, 0.0) / total_d if total_d > 1e-9 else 0.0
            if np.isfinite(false_bus):
                false_bus_int = int(round(false_bus))
                values[f"{unit_id}_Spatial_support"] = RESPONSE_SPATIAL_SUPPORT_BY_BUS[false_bus_int][unit_id]
                values[f"{unit_id}_electrical_distance"] = RESPONSE_ELECTRICAL_DISTANCE_BY_BUS[false_bus_int][unit_id]
            else:
                values[f"{unit_id}_Spatial_support"] = np.nan
                values[f"{unit_id}_electrical_distance"] = np.nan
        return values

    for k in K:
        info = event_info[k]
        for t in T:
            if info["gen_loss_mode"] == "largest_online_pg":
                m.addConstr(gp.quicksum(largest_loss_select[k, g, t] for g in G) == 1, name=f"largest_loss_select_one_{k}_{t}")
                for g in G:
                    m.addConstr(post_loss_online[k, g, t] <= u[g, t], name=f"post_loss_online_status_ub_{k}_{g}_{t}")
                    m.addConstr(post_loss_online[k, g, t] <= 1 - largest_loss_select[k, g, t], name=f"post_loss_online_select_ub_{k}_{g}_{t}")
                    m.addConstr(post_loss_online[k, g, t] >= u[g, t] - largest_loss_select[k, g, t], name=f"post_loss_online_lb_{k}_{g}_{t}")
                    m.addConstr(event_loss[k, t] >= pg[g, t], name=f"largest_loss_lb_{k}_{g}_{t}")
                    m.addConstr(
                        event_loss[k, t] <= pg[g, t] + largest_loss_big_m * (1 - largest_loss_select[k, g, t]),
                        name=f"largest_loss_ub_{k}_{g}_{t}",
                    )
            else:
                m.addConstr(event_loss[k, t] == float(info["fixed_loss_mw"]), name=f"fixed_loss_{k}_{t}")

            disturbance_mw = float(info["net_load_delta_ratio"]) * load[t] + event_loss[k, t]
            frequency_numerator = f_base * disturbance_mw / s_base

            # m.addConstr(reserve_total[t] >= disturbance_mw, name=f"reserve_capacity_security_{k}_{t}")
            nn_feature_exprs = nn_frequency_feature_exprs(k, t, disturbance_mw)
            nn_feature_start_values = nn_frequency_feature_starts(k, t)
            nn_result = add_quantile_relu_nn(
                m,
                QUANTILE_NN_PARAM,
                nn_feature_exprs,
                name=f"local_rocof_qnn_{k}_{t}",
                quantile=QUANTILE_NN_POINT_QUANTILE,
                bound=QUANTILE_NN_BOUND,
                processed_output=QUANTILE_NN_USE_PROCESSED_OUTPUT,
                feature_starts=nn_feature_start_values,
            )
            nn_local_rocof[k, t] = nn_result["prediction"]
            if nn_feature_start_values is not None:
                eps_start = set_start(eps_M[k, t], max(0.0, 2.0 * max_rocof))
                set_start(risk_index[k, t], eps_start / rocof_slack_scale)
                set_start(q_tail[k, t], 0.0)
            m.addConstr(
                nn_local_rocof[k, t] <= max_rocof + eps_M[k, t],
                name=f"local_rocof_qnn_security_{k}_{t}",
            )
            m.addConstr(
                risk_index[k, t] == eps_M[k, t] / rocof_slack_scale,
                name=f"risk_index_def_{k}_{t}",
            )
            m.addConstr(q_tail[k, t] >= risk_index[k, t] - zeta[t], name=f"cvar_tail_{k}_{t}")

            power_result = add_response_nn(
                m, POWER_RESPONSE_NN_PARAM, power_response_inputs(k, t, disturbance_mw),
                power_response_input_bounds(k, t),
                {unit: response_unit_online_expr(unit, k, t) for unit in RESPONSE_RATIO_UNITS},
                name=f"power_response_nn_{k}_{t}",
            )
            for unit_id in RESPONSE_RATIO_UNITS:
                reserve_expr = response_unit_reserve_expr(unit_id, t)
                response_need_expr = power_result["available_mw"][unit_id]
                nn_power_response_raw[unit_id, k, t] = power_result["raw_mw"][unit_id]
                emergency_reserve_available[unit_id, k, t] = reserve_expr
                emergency_response_need[unit_id, k, t] = response_need_expr
                # NN output is MW, with nonnegative and availability gates.
                m.addConstr(
                    emergency_reserve_shortfall[unit_id, k, t] >= response_need_expr - reserve_expr,
                    name=f"emergency_reserve_shortfall_def_{unit_id}_{k}_{t}",
                )

    # Approximate only a_g * P_g,t^2; all other costs and physical constraints stay unchanged.
    # Convex secant interpolation on [Pmin, Pmax], with zero cost when the unit is off.
    q_cost = m.addVars(G, T, lb=0.0, name="gen_quadratic_cost_pwl")
    for _g in G:
        _a = float(gen_data.loc[_g, "a"])
        _pmin = float(gen_data.loc[_g, "Pmin"])
        _pmax = float(gen_data.loc[_g, "Pmax"])
        if _a < 0.0 or not 0.0 <= _pmin < _pmax:
            raise ValueError("PWL generation costs require a >= 0 and 0 <= Pmin < Pmax.")
        _knots = np.linspace(_pmin, _pmax, GEN_COST_PWL_SEGMENTS + 1)
        for _t in T:
            for _segment in range(GEN_COST_PWL_SEGMENTS):
                _left = float(_knots[_segment])
                _right = float(_knots[_segment + 1])
                m.addConstr(
                    q_cost[_g, _t] >= _a * (_left + _right) * pg[_g, _t]
                    - _a * _left * _right * u[_g, _t],
                    name=f"gen_cost_pwl_{_g}_{_t}_{_segment}",
                )
    gen_cost_pwl_function_error_bound = len(T) * DT_H * sum(
        float(gen_data.loc[_g, "a"])
        * (float(gen_data.loc[_g, "Pmax"]) - float(gen_data.loc[_g, "Pmin"])) ** 2
        / (4.0 * GEN_COST_PWL_SEGMENTS ** 2)
        for _g in G
    )

    gen_cost = gp.quicksum(
        (q_cost[g, t] + float(gen_data.loc[g, "b"]) * pg[g, t]) * DT_H
        + float(gen_data.loc[g, "C_NL"]) * u[g, t] * DT_H
        + float(gen_data.loc[g, "C_SU"]) * y[g, t]
        + float(gen_data.loc[g, "C_SD"]) * z[g, t]
        + float(gen_data.loc[g, "C_R"]) * rg[g, t] * DT_H
        for g in G
        for t in T
    )
    renewable_frequency_response_cost = gp.quicksum(
        renewable_units[r]["reserve_cost"] * r_ren[r, t] * DT_H
        for r in R
        for t in T
    ) + gp.quicksum(
        renewable_units[r]["inertia_cost"] * m_ren[r, t] * DT_H
        for r in R_INERTIA
        for t in T
    )
    renewable_curtailment_cost = gp.quicksum(
        control["curtailment_penalty"] * curt[r, t] * DT_H
        for r in R
        for t in T
    )
    renewable_control_cost = renewable_frequency_response_cost + renewable_curtailment_cost
    storage_cost = gp.quicksum(
        storage["reserve_cost"] * r_b[t] * DT_H
        + storage["inertia_cost"] * m_b[t] * DT_H
        + storage["degradation_cost"] * (p_ch[t] + p_dis[t]) * DT_H
        for t in T
    )
    reliability_cost = control["load_shed_penalty"] * gp.quicksum(load_shed[t] * DT_H for t in T)
    emergency_reserve_cost = emergency_reserve_unit_cost * gp.quicksum(
        float(event_info[k]["probability"]) * emergency_reserve_shortfall[unit_id, k, t] * DT_H
        for k in K
        for t in T
        for unit_id in RESPONSE_RATIO_UNITS
    )

    economic_cost = gen_cost + renewable_control_cost + storage_cost + reliability_cost + emergency_reserve_cost

    beta = frequency_limits["cvar_beta"]
    expected_risk = gp.quicksum(
        float(event_info[k]["probability"]) * risk_index[k, t]
        for k in K
        for t in T
    )
    tail_risk = gp.quicksum(
        zeta[t] + (1.0 / (1.0 - beta)) * gp.quicksum(float(event_info[k]["probability"]) * q_tail[k, t] for k in K)
        for t in T
    )
    risk_objective = expected_risk + frequency_limits["tail_weight_kappa"] * tail_risk
    # risk_objective = expected_risk

    m.setObjective(economic_cost + frequency_limits["risk_weight"] * risk_objective, GRB.MINIMIZE)

    start = time.time()
    m.optimize()
    solve_seconds = time.time() - start

    status_name = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
    }.get(m.Status, str(m.Status))

    summary = {
        "gen_cost_approximation": GEN_COST_APPROXIMATION,
        "gen_cost_segments": GEN_COST_PWL_SEGMENTS,
        "gen_cost_pwl_function_error_bound": gen_cost_pwl_function_error_bound,
        "model_version": globals().get("MODEL_VERSION", "UNKNOWN"),
        "scenario_id": scenario_id,
        "status": status_name,
        "status_code": m.Status,
        "solve_seconds": solve_seconds,
        "optimization_seconds": solve_seconds,
        "optimization_minutes": solve_seconds / 60.0,
        "mip_start_mode": MIP_START_MODE,
        "mip_start_path": str(mip_start_path) if mip_start_path is not None else "",
        "objective": np.nan,
        "economic_cost": np.nan,
        "gen_cost": np.nan,
        "gen_cost_quadratic_recalc": np.nan,
        "gen_cost_pwl_error": np.nan,
        "economic_cost_quadratic_recalc": np.nan,
        "objective_quadratic_recalc": np.nan,
        "renewable_frequency_response_cost": np.nan,
        "renewable_curtailment_cost": np.nan,
        "renewable_control_cost": np.nan,
        "storage_cost": np.nan,
        "reliability_cost": np.nan,
        "emergency_reserve_cost": np.nan,
        "expected_emergency_reserve_shortfall_mwh": np.nan,
        "max_emergency_reserve_shortfall_MW": np.nan,
        "risk_objective": np.nan,
        "mip_gap": np.nan,
        "sol_count": 0,
        "best_bound": np.nan,
        "load_shed_mwh": np.nan,
        "renewable_curtail_mwh": np.nan,
        "wind_onshore_available_mwh": np.nan,
        "wind_onshore_curtail_mwh": np.nan,
        "wind_onshore_curtailment_ratio": np.nan,
        "solar_available_mwh": np.nan,
        "solar_curtail_mwh": np.nan,
        "solar_curtailment_ratio": np.nan,
        "wind_offshore_available_mwh": np.nan,
        "wind_offshore_curtail_mwh": np.nan,
        "wind_offshore_curtailment_ratio": np.nan,
        "min_partition_inertia_area1": np.nan,
        "min_partition_inertia_area2": np.nan,
        "min_partition_inertia_area3": np.nan,
        "min_P_VM1_N_L_reserve_MW": np.nan,
        "min_P_VM2_N_L_reserve_MW": np.nan,
        "min_P_VM3_N_L_reserve_MW": np.nan,
        "min_P_VM4_N_L_reserve_MW": np.nan,
        "eight_unit_total_capacity_MW": eight_unit_total_capacity_mw,
        "eight_unit_reserve_min_MW": eight_unit_reserve_min_mw,
        "min_eight_unit_reserve_total_MW": np.nan,
        "min_available_reserve_total_MW": np.nan,
        "min_area1_reserve_MW": np.nan,
    }

    summary["sol_count"] = int(m.SolCount)
    summary["best_bound"] = getattr(m, "ObjBound", np.nan)

    if m.SolCount == 0:
        return summary, pd.DataFrame(), pd.DataFrame(), m

    schedule_rows = []
    for t in T:
        partition_inertia_area1 = (
            (m_ren["wind_onshore", t].X / h_to_m_factor) * vsm_capacity_mw / s_base
            + float(gen_data.loc["G1", "inertia_s"]) * u["G1", t].X
        )
        partition_inertia_area2 = (
            (m_ren["wind_offshore", t].X / h_to_m_factor) * vsm_capacity_mw / s_base
            + float(gen_data.loc["G2", "inertia_s"]) * u["G2", t].X
            + float(gen_data.loc["G3", "inertia_s"]) * u["G3", t].X
        )
        partition_inertia_area3 = (
            (m_b[t].X / h_to_m_factor) * vsm_capacity_mw / s_base
            + float(gen_data.loc["G4", "inertia_s"]) * u["G4", t].X
        )

        p_vm1_nonload_reserve = curt["wind_onshore", t].X + r_ren["wind_onshore", t].X
        p_vm2_nonload_reserve = curt["solar", t].X + r_ren["solar", t].X
        p_vm3_nonload_reserve = curt["wind_offshore", t].X + r_ren["wind_offshore", t].X
        p_vm4_nonload_reserve = r_b[t].X
        battery_reserve_headroom = min(storage["R_max"], storage["P_dis_max"] - p_dis[t].X + p_ch[t].X)
        thermal_headroom_value = sum(float(gen_data.loc[g, "Pmax"]) * u[g, t].X - pg[g, t].X for g in G)
        available_reserve_total_value = (
            thermal_headroom_value
            + p_vm1_nonload_reserve
            + p_vm2_nonload_reserve
            + p_vm3_nonload_reserve
            + battery_reserve_headroom
        )
        area1_reserve_value = (
            p_vm1_nonload_reserve
            + p_vm2_nonload_reserve
            + float(gen_data.loc["G1", "Pmax"]) * u["G1", t].X
            - pg["G1", t].X
        )
        gen_cost_hour = sum(
            (q_cost[g, t].X + float(gen_data.loc[g, "b"]) * pg[g, t].X) * DT_H
            + float(gen_data.loc[g, "C_NL"]) * u[g, t].X * DT_H
            + float(gen_data.loc[g, "C_SU"]) * y[g, t].X
            + float(gen_data.loc[g, "C_SD"]) * z[g, t].X
            + float(gen_data.loc[g, "C_R"]) * rg[g, t].X * DT_H
            for g in G
        )
        gen_cost_quadratic_recalc_hour = sum(
            (float(gen_data.loc[g, "a"]) * pg[g, t].X * pg[g, t].X + float(gen_data.loc[g, "b"]) * pg[g, t].X) * DT_H
            + float(gen_data.loc[g, "C_NL"]) * u[g, t].X * DT_H
            + float(gen_data.loc[g, "C_SU"]) * y[g, t].X
            + float(gen_data.loc[g, "C_SD"]) * z[g, t].X
            + float(gen_data.loc[g, "C_R"]) * rg[g, t].X * DT_H
            for g in G
        )
        renewable_reserve_cost_hour = sum(renewable_units[r]["reserve_cost"] * r_ren[r, t].X * DT_H for r in R)
        renewable_inertia_cost_hour = sum(renewable_units[r]["inertia_cost"] * m_ren[r, t].X * DT_H for r in R_INERTIA)
        renewable_curtailment_cost_hour = sum(control["curtailment_penalty"] * curt[r, t].X * DT_H for r in R)
        storage_reserve_cost_hour = storage["reserve_cost"] * r_b[t].X * DT_H
        storage_inertia_cost_hour = storage["inertia_cost"] * m_b[t].X * DT_H
        storage_degradation_cost_hour = storage["degradation_cost"] * (p_ch[t].X + p_dis[t].X) * DT_H
        load_shed_cost_hour = control["load_shed_penalty"] * load_shed[t].X * DT_H
        expected_emergency_shortfall_hour = sum(
            float(event_info[k]["probability"]) * emergency_reserve_shortfall[unit_id, k, t].X
            for k in K
            for unit_id in RESPONSE_RATIO_UNITS
        )
        emergency_reserve_cost_hour = emergency_reserve_unit_cost * expected_emergency_shortfall_hour * DT_H

        row = {
            "model_version": globals().get("MODEL_VERSION", "UNKNOWN"),
            "scenario_id": scenario_id,
            "hour": int(df.loc[t, "hour"]),
            "wind_onshore_MW": avail[("wind_onshore", t)],
            "wind_offshore_MW": avail[("wind_offshore", t)],
            "solar_MW": avail[("solar", t)],
            "load_MW": load[t],
            "p_charge_MW": p_ch[t].X,
            "p_discharge_MW": p_dis[t].X,
            "energy_MWh_start": e_b[t].X,
            "energy_MWh_end": e_b[t + 1].X,
            "battery_response_MW": r_b[t].X,
            "battery_M_coeff": m_b[t].X,
            "load_shed_MW": load_shed[t].X,
            "total_response_MW": total_response[t].getValue(),
            "reserve_total_MW": reserve_total[t].getValue(),
            "available_reserve_total_MW": available_reserve_total_value,
            "eight_unit_total_capacity_MW": eight_unit_total_capacity_mw,
            "eight_unit_reserve_min_MW": eight_unit_reserve_min_mw,
            "gen_cost_hour": gen_cost_hour,
            "gen_cost_quadratic_recalc_hour": gen_cost_quadratic_recalc_hour,
            "gen_cost_pwl_error_hour": gen_cost_hour - gen_cost_quadratic_recalc_hour,
            "renewable_reserve_cost_hour": renewable_reserve_cost_hour,
            "renewable_inertia_cost_hour": renewable_inertia_cost_hour,
            "renewable_frequency_response_cost_hour": renewable_reserve_cost_hour + renewable_inertia_cost_hour,
            "renewable_curtailment_cost_hour": renewable_curtailment_cost_hour,
            "renewable_control_cost_hour": renewable_reserve_cost_hour + renewable_inertia_cost_hour + renewable_curtailment_cost_hour,
            "storage_reserve_cost_hour": storage_reserve_cost_hour,
            "storage_inertia_cost_hour": storage_inertia_cost_hour,
            "storage_degradation_cost_hour": storage_degradation_cost_hour,
            "storage_cost_hour": storage_reserve_cost_hour + storage_inertia_cost_hour + storage_degradation_cost_hour,
            "load_shed_cost_hour": load_shed_cost_hour,
            "expected_emergency_reserve_shortfall_MW": expected_emergency_shortfall_hour,
            "emergency_reserve_cost_hour": emergency_reserve_cost_hour,
            "economic_cost_hour": (
                gen_cost_hour
                + renewable_reserve_cost_hour
                + renewable_inertia_cost_hour
                + renewable_curtailment_cost_hour
                + storage_reserve_cost_hour
                + storage_inertia_cost_hour
                + storage_degradation_cost_hour
                + load_shed_cost_hour
                + emergency_reserve_cost_hour
            ),
            "sync_inertia_coeff": sync_inertia_coeff[t].getValue(),
            "virtual_inertia_coeff": virtual_inertia_coeff[t].getValue(),
            "total_equiv_inertia_coeff": total_equiv_inertia_coeff[t].getValue(),
            "Rg_coeff": rg_coeff[t].getValue(),
            "D_total_coeff": d_total_value,
            "D_plus_Rg_coeff": d_plus_rg_coeff[t].getValue(),
            "total_inertia_MWs": total_inertia[t].getValue(),
            "P_VM1_N_L_reserve": p_vm1_nonload_reserve,
            "P_VM2_N_L_reserve": p_vm2_nonload_reserve,
            "P_VM3_N_L_reserve": p_vm3_nonload_reserve,
            "P_VM4_N_L_reserve": p_vm4_nonload_reserve,
            "battery_reserve_headroom_MW": battery_reserve_headroom,
            "area1_reserve_MW": area1_reserve_value,
            "partition_inertia_area1": partition_inertia_area1,
            "partition_inertia_area2": partition_inertia_area2,
            "partition_inertia_area3": partition_inertia_area3,
        }
        for g in G:
            row[f"{g}_u"] = u[g, t].X
            row[f"{g}_pg_MW"] = pg[g, t].X
            row[f"{g}_reserve_MW"] = rg[g, t].X
            row[f"{g}_startup"] = y[g, t].X
            row[f"{g}_shutdown"] = z[g, t].X
        for r in R:
            available_mw = avail[r, t]
            curtail_mw = curt[r, t].X
            row[f"{r}_available_MW"] = avail[r, t]
            row[f"{r}_curtail_MW"] = curtail_mw
            row[f"{r}_curtailment_ratio"] = curtail_mw / available_mw if available_mw > 1e-9 else 0.0
            row[f"{r}_dispatch_MW"] = available_mw - curtail_mw
            row[f"{r}_response_MW"] = r_ren[r, t].X
            row[f"{r}_M_coeff"] = m_ren[r, t].X if r in R_INERTIA else 0.0
            row[f"{r}_vm_nonload_reserve_MW"] = curtail_mw + r_ren[r, t].X
        schedule_rows.append(row)
    schedule_df = pd.DataFrame(schedule_rows)

    risk_rows = []
    max_rocof_seen = 0.0
    max_analytic_rocof_seen = 0.0
    max_reserve_deficit_seen = 0.0
    for k in K:
        for t in T:
            ratio_values = build_event_ratio_values(k, t)
            disturbance_mw_value = float(event_info[k]["net_load_delta_ratio"]) * load[t] + event_loss[k, t].X
            disturbance_pu_value = disturbance_mw_value / s_base
            frequency_numerator_value = f_base * disturbance_pu_value
            inertia_value = total_equiv_inertia_coeff[t].getValue()
            d_plus_rg_value = d_plus_rg_coeff[t].getValue()
            reserve_value = reserve_total[t].getValue()
            analytic_rocof_value = frequency_numerator_value / inertia_value if inertia_value > 1e-9 else np.inf
            nn_rocof_value = nn_local_rocof[k, t].X
            rocof_value = nn_rocof_value
            reserve_deficit = max(0.0, disturbance_mw_value - reserve_value)
            rocof_excess = max(0.0, rocof_value - max_rocof)
            emergency_shortfall_by_unit = {
                unit_id: emergency_reserve_shortfall[unit_id, k, t].X
                for unit_id in RESPONSE_RATIO_UNITS
            }
            emergency_need_by_unit = {
                unit_id: max(0.0, solution_value(emergency_response_need[unit_id, k, t]))
                for unit_id in RESPONSE_RATIO_UNITS
            }
            emergency_available_by_unit = {
                unit_id: solution_value(emergency_reserve_available[unit_id, k, t])
                for unit_id in RESPONSE_RATIO_UNITS
            }
            emergency_shortfall_total = sum(emergency_shortfall_by_unit.values())
            emergency_reserve_cost_event_hour = (
                emergency_reserve_unit_cost
                * float(event_info[k]["probability"])
                * emergency_shortfall_total
                * DT_H
            )

            max_rocof_seen = max(max_rocof_seen, rocof_value)
            max_analytic_rocof_seen = max(max_analytic_rocof_seen, analytic_rocof_value)
            max_reserve_deficit_seen = max(max_reserve_deficit_seen, reserve_deficit)

            risk_rows.append(
                {
                    "model_version": globals().get("MODEL_VERSION", "UNKNOWN"),
                    "scenario_id": scenario_id,
                    "event": k,
                    "hour": int(df.loc[t, "hour"]),
                    "probability": float(event_info[k]["probability"]),
                    "event_loss_MW": event_loss[k, t].X,
                    "disturbance_MW": disturbance_mw_value,
                    "disturbance_pu": disturbance_pu_value,
                    "reserve_total_MW": reserve_value,
                    "reserve_deficit_MW": reserve_deficit,
                    "emergency_reserve_shortfall_total_MW": emergency_shortfall_total,
                    "emergency_reserve_cost_event_hour": emergency_reserve_cost_event_hour,
                    "frequency_numerator": frequency_numerator_value,
                    "total_equiv_inertia_coeff": inertia_value,
                    "sync_inertia_coeff": sync_inertia_coeff[t].getValue(),
                    "virtual_inertia_coeff": virtual_inertia_coeff[t].getValue(),
                    "Rg_coeff": rg_coeff[t].getValue(),
                    "D_total_coeff": d_total_value,
                    "D_plus_Rg_coeff": d_plus_rg_value,
                    **ratio_values,
                    "response_margin_MW": response_margin_mw,
                    **{
                        f"{unit_id}_power_response_raw_MW": nn_power_response_raw[unit_id, k, t].X
                        for unit_id in RESPONSE_RATIO_UNITS
                    },
                    "rocof_Hz_per_s": rocof_value,
                    "nn_local_rocof_q05_Hz_per_s": nn_rocof_value,
                    "analytic_rocof_Hz_per_s": analytic_rocof_value,
                    "rocof_limit_Hz_per_s": max_rocof,
                    "rocof_excess_Hz_per_s": rocof_excess,
                    "slack_rocof_nn": eps_M[k, t].X,
                    "slack_rocof_inertia": eps_M[k, t].X,
                    "risk_index": risk_index[k, t].X,
                    "cvar_zeta": zeta[t].X,
                    "cvar_excess": q_tail[k, t].X,
                    **{
                        f"{unit_id}_emergency_reserve_need_MW": emergency_need_by_unit[unit_id]
                        for unit_id in RESPONSE_RATIO_UNITS
                    },
                    **{
                        f"{unit_id}_emergency_reserve_available_MW": emergency_available_by_unit[unit_id]
                        for unit_id in RESPONSE_RATIO_UNITS
                    },
                    **{
                        f"{unit_id}_emergency_reserve_shortfall_MW": emergency_shortfall_by_unit[unit_id]
                        for unit_id in RESPONSE_RATIO_UNITS
                    },
                }
            )
    risk_df = pd.DataFrame(risk_rows)

    renewable_available_mwh = {r: sum(avail[r, t] * DT_H for t in T) for r in R}
    renewable_curtail_mwh_by_unit = {r: sum(curt[r, t].X * DT_H for t in T) for r in R}
    renewable_curtailment_ratio_by_unit = {
        r: renewable_curtail_mwh_by_unit[r] / renewable_available_mwh[r] if renewable_available_mwh[r] > 1e-9 else 0.0
        for r in R
    }

    summary.update(
        {
            "objective": m.ObjVal,
            "economic_cost": economic_cost.getValue(),
            "gen_cost": gen_cost.getValue(),
            "gen_cost_quadratic_recalc": float(schedule_df["gen_cost_quadratic_recalc_hour"].sum()),
            "gen_cost_pwl_error": gen_cost.getValue() - float(schedule_df["gen_cost_quadratic_recalc_hour"].sum()),
            "economic_cost_quadratic_recalc": economic_cost.getValue() - gen_cost.getValue() + float(schedule_df["gen_cost_quadratic_recalc_hour"].sum()),
            "objective_quadratic_recalc": m.ObjVal - gen_cost.getValue() + float(schedule_df["gen_cost_quadratic_recalc_hour"].sum()),
            "renewable_frequency_response_cost": renewable_frequency_response_cost.getValue(),
            "renewable_curtailment_cost": renewable_curtailment_cost.getValue(),
            "renewable_control_cost": renewable_control_cost.getValue(),
            "storage_cost": storage_cost.getValue(),
            "reliability_cost": reliability_cost.getValue(),
            "emergency_reserve_cost": emergency_reserve_cost.getValue(),
            "expected_emergency_reserve_shortfall_mwh": sum(
                float(event_info[k]["probability"]) * emergency_reserve_shortfall[unit_id, k, t].X * DT_H
                for k in K
                for t in T
                for unit_id in RESPONSE_RATIO_UNITS
            ),
            "max_emergency_reserve_shortfall_MW": max(
                emergency_reserve_shortfall[unit_id, k, t].X
                for k in K
                for t in T
                for unit_id in RESPONSE_RATIO_UNITS
            ),
            "risk_objective": risk_objective.getValue(),
            "mip_gap": getattr(m, "MIPGap", np.nan),
            "load_shed_mwh": sum(load_shed[t].X * DT_H for t in T),
            "renewable_curtail_mwh": sum(renewable_curtail_mwh_by_unit.values()),
            **{f"{r}_available_mwh": renewable_available_mwh[r] for r in R},
            **{f"{r}_curtail_mwh": renewable_curtail_mwh_by_unit[r] for r in R},
            **{f"{r}_curtailment_ratio": renewable_curtailment_ratio_by_unit[r] for r in R},
            "min_partition_inertia_area1": schedule_df["partition_inertia_area1"].min(),
            "min_partition_inertia_area2": schedule_df["partition_inertia_area2"].min(),
            "min_partition_inertia_area3": schedule_df["partition_inertia_area3"].min(),
            "min_P_VM1_N_L_reserve_MW": schedule_df["P_VM1_N_L_reserve"].min(),
            "min_P_VM2_N_L_reserve_MW": schedule_df["P_VM2_N_L_reserve"].min(),
            "min_P_VM3_N_L_reserve_MW": schedule_df["P_VM3_N_L_reserve"].min(),
            "min_P_VM4_N_L_reserve_MW": schedule_df["P_VM4_N_L_reserve"].min(),
            "eight_unit_total_capacity_MW": eight_unit_total_capacity_mw,
            "eight_unit_reserve_min_MW": eight_unit_reserve_min_mw,
            "min_eight_unit_reserve_total_MW": schedule_df["reserve_total_MW"].min(),
            "min_available_reserve_total_MW": schedule_df["available_reserve_total_MW"].min(),
            "min_area1_reserve_MW": schedule_df["area1_reserve_MW"].min(),
            "max_rocof_Hz_per_s": max_rocof_seen,
            "max_nn_local_rocof_q05_Hz_per_s": max_rocof_seen,
            "max_analytic_rocof_Hz_per_s": max_analytic_rocof_seen,
            "max_reserve_deficit_MW": max_reserve_deficit_seen,
        }
    )

    return summary, schedule_df, risk_df, m

def add_disturbance_response_shares(risk_df, param=POWER_RESPONSE_NN_PARAM):
    """Re-evaluate the same NN and verify optimization/reporting agreement."""
    if risk_df.empty:
        return risk_df
    out = risk_df.copy()
    out["False_type"] = out["event"].astype(str).str.extract(r"^F(\d+)")[0].astype(int)
    out["False_value_raw_MW"] = out["disturbance_MW"].astype(float)
    if "response_margin_MW" not in out:
        out["response_margin_MW"] = float(CONTROL.get("response_margin_mw", 35.0))
    out["response_base_MW"] = out["False_value_raw_MW"] + out["response_margin_MW"]
    out["False_value"] = out["response_base_MW"]
    features = response_features(
        out["False_value"].to_numpy(float),
        {unit: out[f"{unit}_Spatial_support"].to_numpy(float) for unit in RESPONSE_RATIO_UNITS},
        {unit: out[f"{unit}_M_coeff_event"].to_numpy(float) for unit in RESPONSE_RATIO_UNITS},
        {unit: out[f"{unit}_D_coeff_event"].to_numpy(float) for unit in RESPONSE_RATIO_UNITS},
        s_base=float(CONTROL["S_base"]), h_to_m_factor=float(CONTROL["H_to_M_factor"]),
    )
    prediction = evaluate_response_nn(features, param)
    training = POWER_RESPONSE_NN_TRAINING_BOUND["input_bounds"]
    x = np.column_stack([features[col] for col in param["feature_cols"]])
    outside = (x < np.asarray(training["raw_lower"]) - 1e-8) | (x > np.asarray(training["raw_upper"]) + 1e-8)
    out["power_response_nn_outside_training_box"] = outside.any(axis=1)
    out["power_response_nn_outside_features"] = [
        ",".join(np.asarray(param["feature_cols"])[mask]) for mask in outside
    ]
    response_cols = []
    for j, target in enumerate(param["target_cols"]):
        unit = DEVICE_TO_UNIT[target.removeprefix("MaxPower_")]
        raw_col = f"{unit}_power_response_raw_MW"
        if raw_col in out and not np.allclose(out[raw_col], prediction[:, j], atol=1e-4, rtol=1e-6):
            raise RuntimeError(f"MIMO solver/inference mismatch for {unit}.")
        out[raw_col] = prediction[:, j]
        mask = (out[f"{unit}_online_for_event"].to_numpy(float) > 0.5).astype(float)
        available = np.maximum(0.0, prediction[:, j]) * mask
        need_col = f"{unit}_emergency_reserve_need_MW"
        if need_col in out and not np.allclose(out[need_col], available, atol=1e-4, rtol=1e-6):
            raise RuntimeError(f"MIMO availability-gate mismatch for {unit}.")
        out[f"{unit}_response_online_mask"] = mask
        out[f"{unit}_power_response_MW"] = available
        out[f"{unit}_power_response_share"] = np.divide(
            available, out["response_base_MW"].to_numpy(float),
            out=np.zeros_like(available), where=out["response_base_MW"].to_numpy(float) > 1e-9,
        )
        response_cols.append(f"{unit}_power_response_MW")
    # Device maxima occur at different times, so their sum need not equal Delta P.
    out["power_response_total_MW"] = out[response_cols].sum(axis=1)
    return out
