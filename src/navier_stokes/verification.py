"""Multi-stage numerical verification for promising finite-grid candidates.

These checks are falsification and robustness diagnostics for selected computations.
They do not establish continuum convergence, global regularity, blow-up, or a Clay proof.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np

from .solver import SpectralNavierStokes3D, taylor_green_vortex


def _integrate_taylor_green(
    n: int, nu: float, dt: float, final_time: float
) -> tuple[np.ndarray, dict]:
    steps_float = final_time / dt
    steps = round(steps_float)
    if not math.isclose(steps * dt, final_time, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    solver = SpectralNavierStokes3D(n=n, viscosity=nu)
    solver.set_velocity(taylor_green_vortex(n))
    initial = solver.diagnostics(0.0)
    energy_values = [initial.kinetic_energy]
    divergence_values = [initial.divergence_rms]
    dissipation_residuals = []
    finite = True
    for step in range(1, steps + 1):
        solver.step(dt)
        state = solver.velocity_hat
        finite = finite and bool(np.all(np.isfinite(state)))
        diag = solver.diagnostics(step * dt, dt)
        energy_values.append(diag.kinetic_energy)
        divergence_values.append(diag.divergence_rms)
        dissipation_residuals.append(
            abs(diag.viscous_dissipation - 2.0 * nu * diag.enstrophy)
            / max(diag.viscous_dissipation, 1e-30)
        )
        if not finite:
            break
    metrics = {
        "steps_completed": len(energy_values) - 1,
        "steps_requested": steps,
        "all_states_finite": finite and len(energy_values) == steps + 1,
        "maximum_divergence_rms": max(divergence_values),
        "maximum_energy_increase": max(
            (right - left for left, right in pairwise(energy_values)),
            default=0.0,
        ),
        "maximum_dissipation_identity_residual": max(dissipation_residuals, default=0.0),
        "initial_energy": energy_values[0],
        "final_energy": energy_values[-1],
        "maximum_vorticity": solver.diagnostics(
            len(energy_values) * dt - dt
        ).max_vorticity,
    }
    return solver.velocity(), metrics


def _relative_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-30))


def _add_check(checks: list[dict], name: str, passed: bool, value, threshold: str, operation: str) -> None:
    checks.append({
        "name": name,
        "status": "PASS" if passed else "FAIL",
        "value": value,
        "threshold": threshold,
        "operation": operation,
    })


def verify_candidate(
    *,
    n: int,
    viscosity: float,
    dt: float,
    final_time: float,
    initial_report: dict,
    output_dir: str | Path,
) -> dict:
    """Run a deeper finite numerical test battery after a candidate passes screening."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    operations = [
        "1. Confirm the first-stage audit passed before spending verification compute.",
        "2. Repeat the same initial-value problem from a fresh solver instance.",
        "3. Compare dt, dt/2 and dt/4 at the same final time.",
        "4. Inspect every stored time step for finite Fourier coefficients.",
        "5. Track discrete incompressibility throughout the trajectory.",
        "6. Track kinetic energy at every step for the unforced viscous case.",
        "7. Check the periodic divergence-free dissipation identity at every step.",
    ]

    audit_passed = initial_report.get("summary", {}).get("numerical_status") == "PASS"
    _add_check(
        checks, "Initial audit gate", audit_passed,
        initial_report.get("summary", {}).get("numerical_status", "UNKNOWN"),
        "initial audit numerical_status == PASS",
        "Reject the candidate immediately if any screening check failed.",
    )
    if not audit_passed:
        result = {
            "generated_utc": datetime.now(UTC).isoformat(),
            "status": "REJECTED",
            "summary": {"checks_passed": 0, "checks_total": 1, "checks_failed": 1},
            "checks": checks,
            "operations": operations,
            "limitations": ["Candidate did not pass screening; deeper tests were not run."],
        }
        _write_report(out, result)
        return result

    first, first_metrics = _integrate_taylor_green(n, viscosity, dt, final_time)
    repeated, repeat_metrics = _integrate_taylor_green(n, viscosity, dt, final_time)
    repeat_error = _relative_difference(first, repeated)
    repeat_hash_a = hashlib.sha256(np.ascontiguousarray(first).view(np.uint8)).hexdigest()
    repeat_hash_b = hashlib.sha256(np.ascontiguousarray(repeated).view(np.uint8)).hexdigest()
    repeat_ok = repeat_hash_a == repeat_hash_b and repeat_error <= 1e-14
    _add_check(
        checks, "Fresh-run reproducibility", repeat_ok,
        {"relative_l2_difference": repeat_error,
         "first_sha256": repeat_hash_a, "repeat_sha256": repeat_hash_b},
        "identical state hash and relative L2 difference <= 1e-14",
        "Run twice from independent fresh solver objects and compare final arrays and hashes.",
    )

    coarse, coarse_metrics = _integrate_taylor_green(n, viscosity, dt, final_time)
    medium, medium_metrics = _integrate_taylor_green(n, viscosity, dt / 2.0, final_time)
    fine, fine_metrics = _integrate_taylor_green(n, viscosity, dt / 4.0, final_time)
    e_coarse = _relative_difference(coarse, medium)
    e_fine = _relative_difference(medium, fine)
    floor = 1e-13
    if max(e_coarse, e_fine) <= floor:
        ratio = None
        temporal_ok = True
        temporal_status = "BELOW_RESOLUTION_FLOOR"
    else:
        ratio = e_coarse / max(e_fine, 1e-30)
        temporal_ok = math.isfinite(ratio) and 4.0 <= ratio <= 64.0 and e_fine <= e_coarse
        temporal_status = "RATIO_CHECKED"
    _add_check(
        checks, "Three-level temporal refinement", temporal_ok,
        {"dt": dt, "dt_half": dt / 2.0, "dt_quarter": dt / 4.0,
         "coarse_to_medium_relative_difference": e_coarse,
         "medium_to_fine_relative_difference": e_fine,
         "observed_difference_ratio": ratio, "diagnostic": temporal_status},
        "finer difference <= coarser; ratio in [4,64] unless both <= 1e-13",
        "Compare three time-step resolutions at fixed spatial grid and final time.",
    )

    finite_ok = all(
        metrics["all_states_finite"]
        for metrics in (first_metrics, repeat_metrics, coarse_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks, "Finite state at every time step", finite_ok,
        {"base": first_metrics["all_states_finite"],
         "repeat": repeat_metrics["all_states_finite"],
         "dt": coarse_metrics["all_states_finite"],
         "dt_half": medium_metrics["all_states_finite"],
         "dt_quarter": fine_metrics["all_states_finite"]},
        "all Fourier states finite; every requested step completed",
        "Inspect every computed Fourier state in all repeated and refined trajectories.",
    )

    max_divergence = max(
        metrics["maximum_divergence_rms"]
        for metrics in (first_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks, "Incompressibility throughout trajectories", max_divergence < 1e-9,
        max_divergence, "maximum divergence RMS < 1e-9",
        "Record divergence RMS after every step in dt, dt/2 and dt/4 trajectories.",
    )

    max_energy_increase = max(
        metrics["maximum_energy_increase"]
        for metrics in (first_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks, "Unforced kinetic-energy monotonicity", max_energy_increase <= 1e-11,
        max_energy_increase, "maximum one-step energy increase <= 1e-11",
        "Track the kinetic energy at every time step; this is a finite-run diagnostic.",
    )

    max_identity_residual = max(
        metrics["maximum_dissipation_identity_residual"]
        for metrics in (first_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks, "Viscous dissipation identity throughout", max_identity_residual < 1e-8,
        max_identity_residual, "maximum relative residual < 1e-8",
        "Check viscous dissipation = 2*nu*enstrophy at every recorded step.",
    )

    passed = sum(item["status"] == "PASS" for item in checks)
    failed = len(checks) - passed
    result = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "configuration": {"n": n, "viscosity": viscosity, "dt": dt, "final_time": final_time},
        "summary": {"checks_passed": passed, "checks_total": len(checks), "checks_failed": failed},
        "status": "NUMERICALLY_REPRODUCIBLE" if failed == 0 else "INCONCLUSIVE_OR_REJECTED",
        "checks": checks,
        "operations": operations,
        "trajectory_metrics": {
            "dt": first_metrics,
            "repeat": repeat_metrics,
            "dt_half": medium_metrics,
            "dt_quarter": fine_metrics,
        },
        "limitations": [
            "All trajectories use the same solver implementation; this is not independent code validation.",
            "Temporal refinement covers one initial condition, one viscosity, one finite grid, and one finite time interval.",
            "No rigorous continuum error bounds or theorem over all admissible initial data are produced.",
            "Passing this battery is a promising numerical lead only, never an automatic Millennium Problem solution.",
        ],
    }
    _write_report(out, result)
    return result


def _write_report(out: Path, result: dict) -> None:
    json_path = out / "verification_report.json"
    md_path = out / "verification_report.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Candidate verification report", "",
        f"- Status: **{result.get('status', 'UNKNOWN')}**",
        f"- Generated UTC: {result.get('generated_utc', 'unknown')}",
    ]
    if "configuration" in result:
        lines.append(f"- Configuration: `{json.dumps(result['configuration'], ensure_ascii=False)}`")
    checks_passed = result.get("summary", {}).get("checks_passed", 0)
    checks_total = result.get("summary", {}).get("checks_total", 0)
    lines += [
        "",
        "## General result",
        "",
        f"- Checks passed: {checks_passed}/{checks_total}",
        "",
        "| Check | Status | Value | Threshold |",
        "|---|---|---|---|",
    ]
    for check in result.get("checks", []):
        lines.append(
            "| " + check["name"] + " | " + check["status"] + " | "
            + json.dumps(check["value"], ensure_ascii=False) + " | " + check["threshold"] + " |"
        )
        lines.append("")
        lines.append("**Operation:** " + check.get("operation", "Not recorded."))
    lines += ["", "## Operations performed", ""]
    lines.extend("- " + item for item in result.get("operations", []))
    if result.get("trajectory_metrics"):
        lines += ["", "## Trajectory diagnostics", "",
                  "```json",
                  json.dumps(result["trajectory_metrics"], indent=2, ensure_ascii=False),
                  "```"]
    lines += ["", "## Limitations", ""]
    lines.extend("- " + item for item in result.get("limitations", []))
    lines += ["", "This report is numerical evidence only. It is not a mathematical proof.", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
