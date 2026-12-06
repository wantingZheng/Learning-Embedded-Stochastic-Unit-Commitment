"""Lightweight, Torch-free inference and exact ReLU MILP for SCUC reserves.

The training workbook uses M_n * S_n and K_n * S_n, not per-unit
coefficients or system shares. M_n here is H (the dispatch m variable is 2H).
The eight network heads are devices, and their outputs are already MW.
"""
from pathlib import Path
import json

import numpy as np


DEVICE_TO_UNIT = {
    "G1": "SM1", "S1": "VM2", "W1": "VM1", "W2": "VM3",
    "G2": "SM2", "G3": "SM3", "G4": "SM4", "B1": "VM4",
}
TARGET_COLS = tuple("MaxPower_" + device for device in DEVICE_TO_UNIT)
FEATURE_COLS = ("False_value", *["Spirito_" + d for d in DEVICE_TO_UNIT],
                *["M_" + d for d in DEVICE_TO_UNIT],
                *["D_" + d for d in DEVICE_TO_UNIT])


def load_power_response_bundle(path):
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    param, bound = bundle["param"], bundle["bound"]
    if (list(param["feature_cols"]) != list(FEATURE_COLS)
            or list(param["target_cols"]) != list(TARGET_COLS)
            or param["quantiles"] != [0.5] or param.get("units") != "MW"):
        raise ValueError("Expected the 25-input, eight-device q=0.5 MW bundle.")
    width = len(FEATURE_COLS)
    for layer in param["layers"]:
        w, b = np.asarray(layer["weight"], float), np.asarray(layer["bias"], float)
        if w.shape != (width, len(b)) or not np.isfinite(w).all() or not np.isfinite(b).all():
            raise ValueError("Invalid MIMO hidden-layer weights.")
        width = len(b)
    shapes = {"x_mean": (25,), "x_sd": (25,), "y_mean": (8,),
              "y_sd": (8,), "wq": (width, 8), "bq": (8,)}
    for key, shape in shapes.items():
        a = np.asarray(param[key], float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid MIMO parameter: {key}.")
    if np.any(np.asarray(param["x_sd"]) <= 0) or np.any(np.asarray(param["y_sd"]) <= 0):
        raise ValueError("MIMO normalization scales must be positive.")
    return param, bound


def response_features(disturbance_mw, spatial, m_coeff, d_coeff, *, s_base, h_to_m_factor):
    """Convert existing dispatch coefficients to the original workbook units.

    Existing M coefficients are 2*H*S/S_base; training M is H*S.
    Existing D coefficients are K*S/S_base; training D is K*S.
    Accept floats or affine Gurobi expressions, without input clipping.
    """
    if float(s_base) <= 0 or float(h_to_m_factor) <= 0:
        raise ValueError("Coefficient conversion factors must be positive.")
    values = {"False_value": disturbance_mw}
    for device, unit in DEVICE_TO_UNIT.items():
        values["Spirito_" + device] = spatial[unit]
        values["M_" + device] = m_coeff[unit] * (float(s_base) / float(h_to_m_factor))
        values["D_" + device] = d_coeff[unit] * float(s_base)
    return {col: values[col] for col in FEATURE_COLS}


def evaluate_response_nn(features, param):
    """Raw eight-device MW predictions; no target-based correction or clipping."""
    x = np.stack([np.asarray(features[col], float) for col in param["feature_cols"]], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("MIMO inputs must be finite.")
    h = (x - np.asarray(param["x_mean"])) / np.asarray(param["x_sd"])
    for layer in param["layers"]:
        h = np.maximum(0.0, h @ np.asarray(layer["weight"]) + layer["bias"])
    y = (h @ np.asarray(param["wq"]) + param["bq"]) * param["y_sd"] + param["y_mean"]
    if not np.isfinite(y).all():
        raise ValueError("MIMO predictions must be finite.")
    return y


def recompute_response_bounds(param, raw_bounds):
    """IBP on the actual affine scheduling domain, never training extrema."""
    cols = list(param["feature_cols"])
    if set(raw_bounds) != set(cols):
        raise ValueError("Dispatch bounds must cover exactly the MIMO input columns.")
    box = np.asarray([raw_bounds[col] for col in cols], float)
    if box.shape != (len(cols), 2) or not np.isfinite(box).all() or np.any(box[:, 0] > box[:, 1]):
        raise ValueError("Finite, ordered scheduling bounds are required.")
    lower = (box[:, 0] - param["x_mean"]) / param["x_sd"]
    upper = (box[:, 1] - param["x_mean"]) / param["x_sd"]
    result = {"input_bounds": {"feature_cols": cols, "raw_lower": box[:, 0].tolist(),
                               "raw_upper": box[:, 1].tolist()},
              "z_lower": [], "z_upper": [], "output_lower_mw": [], "output_upper_mw": [],
              "bound_source": "explicit_scuc_affine_input_box"}

    def affine(w, b, lo, hi):
        positive, negative = np.maximum(w, 0), np.minimum(w, 0)
        low, high = lo @ positive + hi @ negative + b, hi @ positive + lo @ negative + b
        pad = 1e-10 * (1.0 + np.maximum(abs(low), abs(high)))
        return low - pad, high + pad

    for layer in param["layers"]:
        lo, hi = affine(np.asarray(layer["weight"]), np.asarray(layer["bias"]), lower, upper)
        result["z_lower"].append(lo.tolist())
        result["z_upper"].append(hi.tolist())
        lower, upper = np.maximum(0, lo), np.maximum(0, hi)
    w = np.asarray(param["wq"]) * param["y_sd"]
    b = np.asarray(param["bq"]) * param["y_sd"] + param["y_mean"]
    lo, hi = affine(w, b, lower, upper)
    result["output_lower_mw"], result["output_upper_mw"] = lo.tolist(), hi.tolist()
    return result


def add_response_nn(model, param, features, raw_bounds, online, *, name, feature_starts=None):
    """Exact Big-M ReLUs plus max(0, prediction) and availability gating.

    Returns raw MW and available nonnegative MW. Each gate is bounded using
    interval propagation, rather than a universal arbitrary Big-M value.
    """
    import gurobipy as gp
    from gurobipy import GRB

    bounds = recompute_response_bounds(param, raw_bounds)
    binaries = []

    def relu(expr, lo, hi, label):
        h = model.addVar(lb=max(0.0, lo), ub=max(0.0, hi), name=label)
        if hi <= 0:
            return h
        if lo >= 0:
            model.addConstr(h == expr, name=label + "_active")
            return h
        active = model.addVar(vtype=GRB.BINARY, name=label + "_binary")
        binaries.append(active)
        model.addConstr(h >= expr, name=label + "_lower")
        model.addConstr(h <= expr - lo * (1 - active), name=label + "_upper_z")
        model.addConstr(h <= hi * active, name=label + "_upper_zero")
        return h

    cols = list(param["feature_cols"])
    values = []
    for i, col in enumerate(cols):
        value = features[col]
        lo, hi = raw_bounds[col]
        if isinstance(value, (int, float, np.number)):
            if not lo - 1e-8 <= float(value) <= hi + 1e-8:
                raise ValueError(f"MIMO feature {col} falls outside the scheduling bounds.")
        elif isinstance(value, (gp.Var, gp.LinExpr)):
            model.addConstr(value >= lo, name=f"{name}_input_{i}_lower")
            model.addConstr(value <= hi, name=f"{name}_input_{i}_upper")
        else:
            raise TypeError(f"MIMO input {col} must be constant or affine.")
        values.append((value - float(param["x_mean"][i])) / float(param["x_sd"][i]))
    for ell, layer in enumerate(param["layers"]):
        w, b = np.asarray(layer["weight"]), np.asarray(layer["bias"])
        values = [relu(float(b[j]) + gp.quicksum(float(w[i, j]) * v for i, v in enumerate(values)),
                       bounds["z_lower"][ell][j], bounds["z_upper"][ell][j], f"{name}_h{ell}_{j}")
                  for j in range(len(b))]
    raw, available = {}, {}
    w = np.asarray(param["wq"]) * param["y_sd"]
    b = np.asarray(param["bq"]) * param["y_sd"] + param["y_mean"]
    starts = evaluate_response_nn(feature_starts, param) if feature_starts is not None else None
    for j, target in enumerate(param["target_cols"]):
        unit = DEVICE_TO_UNIT[target.removeprefix("MaxPower_")]
        lo, hi = bounds["output_lower_mw"][j], bounds["output_upper_mw"][j]
        out = model.addVar(lb=lo, ub=hi, name=f"{name}_{unit}_raw_MW")
        model.addConstr(out == float(b[j]) + gp.quicksum(float(w[i, j]) * h for i, h in enumerate(values)),
                        name=f"{name}_{unit}_output")
        positive = relu(out, lo, hi, f"{name}_{unit}_nonnegative_MW")
        status = online[unit]
        if isinstance(status, (int, float, np.number)):
            if float(status) not in (0.0, 1.0):
                raise ValueError("Device availability must be binary.")
            used = positive if float(status) == 1.0 else model.addVar(lb=0, ub=0, name=f"{name}_{unit}_offline")
        else:
            upper = max(0.0, hi)
            used = model.addVar(lb=0.0, ub=upper, name=f"{name}_{unit}_available_MW")
            model.addConstr(used <= positive, name=f"{name}_{unit}_gate_prediction")
            model.addConstr(used <= upper * status, name=f"{name}_{unit}_gate_online")
            model.addConstr(used >= positive - upper * (1 - status), name=f"{name}_{unit}_gate_lower")
        if starts is not None:
            out.Start = float(starts[j])
            positive.Start = max(0.0, float(starts[j]))
        raw[unit], available[unit] = out, used
    return {"raw_mw": raw, "available_mw": available, "bounds": bounds, "binaries": binaries}
