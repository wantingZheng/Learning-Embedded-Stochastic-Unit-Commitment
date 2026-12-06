"""SCUC benchmark definition.

Derived from scuc_optimization_629.py; the optimization function is unchanged.
Only imports/data paths and import-time presentation/output side effects were cleaned.
Use run_benchmarks.py instead of executing this module directly.
"""

from pathlib import Path

import math

import os

import re

import time

import numpy as np

import pandas as pd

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

RESULT_DIR = SCRIPT_DIR / "outputs"

DT_H = 1.0

GEN_COST_PWL_SEGMENTS = 10

GEN_COST_APPROXIMATION = "convex_secant_PWL10_Pmin_Pmax"

TIME_LIMIT_PER_SCENARIO = 120

MIP_GAP = 1e-4

OUTPUT_FLAG = 1

PLOT_RESULTS = os.environ.get("SCUC_PLOT_RESULTS", "0").strip().lower() in {"1", "true", "yes", "on"}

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
    "wind_onshore": {"column": "wind_onshore_MW", "reserve_cost": 20.0, "inertia_cost": 40, "vsm_base_mw": 100.0, "has_inertia": True},
    "wind_offshore": {"column": "wind_offshore_MW", "reserve_cost": 20.0, "inertia_cost": 40, "vsm_base_mw": 100.0, "has_inertia": True},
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
    "inertia_cost": 25,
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
    "sync_reserve_capacity_ratio": 0.20,
    "vm_reserve_capacity_ratio": 0.20,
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
}

FREQUENCY_LIMITS = {
    "max_RoCoF": 1,
    "frequency_base_hz": 50.0,
    "cvar_beta": 0.90,
    "tail_weight_kappa": 2.0,
    "risk_weight": 0,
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

MODEL_VERSION = "SCUC_VSM_FREQ_METRIC_V28_RAW_RESPONSE_SHARE_GENCOST_PWL10"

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
    sync_total_capacity_mw = sum(float(gen_data.loc[g, "Pmax"]) for g in G)
    vm_total_capacity_mw = (len(R) + 1) * vsm_capacity_mw
    eight_unit_total_capacity_mw = sync_total_capacity_mw + vm_total_capacity_mw
    eight_unit_reserve_min_mw = 180
    # area1_reserve_min = float(control.get("area1_reserve_min_mw", 90.0))
    d_total_value = float(control.get("D_total", 550.0))
    d_unit_raw = float(control.get("D_unit_raw", 50.0))
    d_storage_raw = float(control.get("D_storage_raw", 100.0))
    droop_response_factor = float(control.get("droop_response_factor", 25.0))
    max_rocof = float(frequency_limits["max_RoCoF"])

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
    eps_M = m.addVars(K, T, lb=0.0, name="slack_rocof")
    risk_index = m.addVars(K, T, lb=0.0, name="risk_index")
    zeta = m.addVars(T, lb=0.0, name="cvar_zeta")
    q_tail = m.addVars(K, T, lb=0.0, name="cvar_excess")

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
            droop_response_factor * float(gen_data.loc[g, "Pmax"]) * u[g, t] / s_base
            for g in G
        )
        d_plus_rg_coeff[t] = d_total_value + rg_coeff[t]

    sm_unit_map = {g: f"SM{i}" for i, g in enumerate(G, start=1)}
    vm_unit_map = {unit: f"VM{idx}" for idx, unit in VM_RENEWABLE_MAP.items()}
    vm_unit_map["battery"] = "VM4"
    vm_capacity = {unit: vsm_capacity_mw for unit in R}
    vm_capacity["battery"] = vsm_capacity_mw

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
        values = {"outage_unit_for_event": outage_unit, "M_total_for_ratio": total_m, "D_total_for_ratio": total_d}
        for unit_id in ["SM1", "SM2", "SM3", "SM4", "VM1", "VM2", "VM3", "VM4"]:
            values[f"{unit_id}_online_for_event"] = online_values.get(unit_id, 0.0)
            values[f"{unit_id}_M_coeff_event"] = m_values.get(unit_id, 0.0)
            values[f"{unit_id}_D_coeff_event"] = d_values.get(unit_id, 0.0)
            values[f"{unit_id}_M_ratio"] = m_values.get(unit_id, 0.0) / total_m if total_m > 1e-9 else 0.0
            values[f"{unit_id}_D_ratio"] = d_values.get(unit_id, 0.0) / total_d if total_d > 1e-9 else 0.0
        return values

    for k in K:
        info = event_info[k]
        for t in T:
            if info["gen_loss_mode"] == "largest_online_pg":
                m.addConstr(gp.quicksum(largest_loss_select[k, g, t] for g in G) == 1, name=f"largest_loss_select_one_{k}_{t}")
                for g in G:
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
            m.addConstr(
                frequency_numerator <= max_rocof * total_equiv_inertia_coeff[t] + eps_M[k, t],
                name=f"rocof_metric_security_{k}_{t}")
            m.addConstr(
                risk_index[k, t] == eps_M[k, t] / rocof_slack_scale,
                name=f"risk_index_def_{k}_{t}",
            )
            m.addConstr(q_tail[k, t] >= risk_index[k, t] - zeta[t], name=f"cvar_tail_{k}_{t}")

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

    economic_cost = gen_cost + renewable_control_cost + storage_cost + reliability_cost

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
        "risk_objective": np.nan,
        "mip_gap": np.nan,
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
            "economic_cost_hour": (
                gen_cost_hour
                + renewable_reserve_cost_hour
                + renewable_inertia_cost_hour
                + renewable_curtailment_cost_hour
                + storage_reserve_cost_hour
                + storage_inertia_cost_hour
                + storage_degradation_cost_hour
                + load_shed_cost_hour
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
            rocof_value = frequency_numerator_value / inertia_value if inertia_value > 1e-9 else np.inf
            reserve_deficit = max(0.0, disturbance_mw_value - reserve_value)
            rocof_excess = max(0.0, rocof_value - max_rocof)

            max_rocof_seen = max(max_rocof_seen, rocof_value)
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
                    "frequency_numerator": frequency_numerator_value,
                    "total_equiv_inertia_coeff": inertia_value,
                    "sync_inertia_coeff": sync_inertia_coeff[t].getValue(),
                    "virtual_inertia_coeff": virtual_inertia_coeff[t].getValue(),
                    "Rg_coeff": rg_coeff[t].getValue(),
                    "D_total_coeff": d_total_value,
                    "D_plus_Rg_coeff": d_plus_rg_value,
                    **ratio_values,
                    "rocof_Hz_per_s": rocof_value,
                    "rocof_limit_Hz_per_s": max_rocof,
                    "rocof_excess_Hz_per_s": rocof_excess,
                    "slack_rocof_inertia": eps_M[k, t].X,
                    "risk_index": risk_index[k, t].X,
                    "cvar_zeta": zeta[t].X,
                    "cvar_excess": q_tail[k, t].X,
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
            "max_reserve_deficit_MW": max_reserve_deficit_seen,
        }
    )

    return summary, schedule_df, risk_df, m
