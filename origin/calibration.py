"""Calibration of agent confidence, fitted on dev seeds only.

S6 (ORIGIN ECE <= 0.30) failed with raw heuristic confidence.  Any fix must be
fitted on data the final evaluation does not use; this module fits on dev seeds
[100,101] and reports the resulting ECE on the held-out seeds unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .utils import expected_calibration_error, save_json


def isotonic_fit(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators; returns (knots_x, fitted_y) non-decreasing."""
    order = np.argsort(x)
    x = np.asarray(x, dtype=float)[order]
    y = np.asarray(y, dtype=float)[order]
    means: list[float] = []
    weights: list[float] = []
    max_x: list[float] = []
    for xi, yi in zip(x, y):
        means.append(float(yi))
        weights.append(1.0)
        max_x.append(float(xi))
        while len(means) >= 2 and means[-2] > means[-1]:
            m2, w2 = means.pop(), weights.pop()
            m1, w1 = means.pop(), weights.pop()
            _ = max_x.pop()
            means.append((m1 * w1 + m2 * w2) / (w1 + w2))
            weights.append(w1 + w2)
            max_x.append(float(xi))
    return np.asarray(max_x), np.asarray(means)


def isotonic_apply(knots_x: np.ndarray, fitted: np.ndarray, x: np.ndarray) -> np.ndarray:
    if len(knots_x) == 0:
        return np.asarray(x, dtype=float)
    idx = np.searchsorted(knots_x, x, side="left")
    idx = np.clip(idx, 0, len(fitted) - 1)
    return fitted[idx]


def platt_fit(conf: np.ndarray, outcome: np.ndarray) -> tuple[float, float]:
    x = np.asarray(conf, dtype=float)
    y = np.asarray(outcome, dtype=float)
    def nll(theta: np.ndarray) -> float:
        a, b = theta
        z = a * x + b
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    res = minimize(nll, np.array([1.0, 0.0]), method="Nelder-Mead")
    return float(res.x[0]), float(res.x[1])


def platt_apply(a: float, b: float, conf: np.ndarray) -> np.ndarray:
    z = a * np.asarray(conf, dtype=float) + b
    return 1.0 / (1.0 + np.exp(-z))


def _rows(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_calibration(dev_raw: str | Path, held_raw: str | Path,
                         out_path: str | Path | None = None) -> dict[str, Any]:
    dev = _rows(dev_raw)
    held = [r for r in _rows(held_raw) if r.get("condition") == "origin"]
    worlds = sorted({r["world"] for r in held})
    report: dict[str, Any] = {"method": "per-world Platt scaling fitted on dev rows, evaluated on held-out ORIGIN rows",
                             "fit_seeds": "dev [100,101]",
                             "eval_seeds": "held-out [200..204]",
                             "worlds": {}}
    all_raw, all_cal, all_out = [], [], []
    for world in worlds:
        dev_w = [r for r in dev if r["world"] == world]
        held_w = [r for r in held if r["world"] == world]
        if not dev_w or not held_w:
            continue
        a, b = platt_fit(np.array([r["confidence"] for r in dev_w]),
                        np.array([1.0 if r["success"] else 0.0 for r in dev_w]))
        raw = np.array([r["confidence"] for r in held_w])
        out = np.array([1.0 if r["success"] else 0.0 for r in held_w])
        cal = platt_apply(a, b, raw)
        report["worlds"][world] = {
            "platt_a": a, "platt_b": b,
            "raw_ece": expected_calibration_error(raw.tolist(), out.astype(int).tolist()),
            "calibrated_ece": expected_calibration_error(cal.tolist(), out.astype(int).tolist()),
            "mean_raw_confidence": float(raw.mean()),
            "mean_calibrated_confidence": float(cal.mean()),
            "accuracy": float(out.mean()),
            "n": len(held_w),
        }
        all_raw.extend(raw.tolist()); all_cal.extend(cal.tolist()); all_out.extend(out.astype(int).tolist())
    report["pooled"] = {
        "raw_ece": expected_calibration_error(all_raw, all_out),
        "calibrated_ece": expected_calibration_error(all_cal, all_out),
        "accuracy": float(np.mean(all_out)) if all_out else 0.0,
        "n": len(all_out),
    }
    # global isotonic as a non-parametric alternative, fitted on all dev rows
    if dev:
        dx = np.array([r["confidence"] for r in dev])
        dy = np.array([1.0 if r["success"] else 0.0 for r in dev])
        kx, ky = isotonic_fit(dx, dy)
        iso = isotonic_apply(kx, ky, np.array(all_raw))
        report["pooled_isotonic"] = {
            "ece": expected_calibration_error(iso.tolist(), all_out),
            "knots": [float(v) for v in kx], "values": [float(v) for v in ky],
        }
    if out_path:
        save_json(out_path, report)
    return report
