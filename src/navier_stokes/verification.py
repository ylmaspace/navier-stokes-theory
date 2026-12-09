"""Second-stage numerical verification for promising finite-grid candidates.

This module deliberately distinguishes repeatability and numerical robustness from
an independent mathematical proof. It uses the current solver and a known analytic
shear-flow reference; it does not certify continuum Navier-Stokes statements.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .solver import SpectralNavierStokes3D, taylor_green_vortex


def _integrate_taylor_green(n: int, nu: float, dt: float, final_time: float) -> np.ndarray:
    steps_float = final_time / dt
    steps = round(steps_float)
    if not math.isclose(steps * dt, final_time, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    solver = SpectralNavierStokes3D(n=n, viscosity=nu)
    solver.set_velocity(taylor_green_vortex(n))
    for _ in range(steps):
        solver.step(dt)
        if not np.all(np.isfinite(solver.velocity_hat)):
            raise FloatingPointError("non-finite Fourier state during verification")
    return solver.velocity()


def _relative_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-30))


def verify_candidate(
    *,
    n: int,
    viscosity: float,
    dt: float,
    final_time: float,
    initial_report: dict,
    output_dir: str | Path,
) -> dict:
    """Repeat and time-refine a candidate that passed its first numerical audit."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    audit_passed = initial_report.get("summary", {}).get("numerical_status") == "PASS"
    checks.append({
        "name": "Initial audit gate",
        "status": "PASS" if audit_passed else "FAIL",
        "value": initial_report.get("summary", {}).get("numerical_status", "UNKNOWN"),
        "threshold": "initial audit numerical_status == PASS",
    })
    if not audit_passed:
        result = {
            "status": "REJECTED",
            "checks": checks,
            "limitations": ["Candidate did not pass the initial audit; deeper verification was not run."],
        }
        _write_report(out, result)
        return result

    # Repeat the same deterministic initial-value problem from a fresh solver.
    first = _integrate_taylor_green(n, viscosity, dt, final_time)
    repeated = _integrate_taylor_green(n, viscosity, dt, final_time)
    repeat_error = _relative_difference(first, repeated)
    repeat_hash_a = hashlib.sha256(np.ascontiguousarray(first).view(np.uint8)).hexdigest()
    repeat_hash_b = hashlib.sha256(np.ascontiguousarray(repeated).view(np.uint8)).hexdigest()
    repeat_ok = repeat_hash_a == repeat_hash_b and repeat_error <= 1e-14
    checks.append({
        "name": "Fresh-run reproducibility",
        "status": "PASS" if repeat_ok else "FAIL",
        "value": {"relative_l2_difference": repeat_error,
                  "first_sha256": repeat_hash_a, "repeat_sha256": repeat_hash_b},
        "threshold": "identical state hash and relative L2 difference <= 1e-14",
    })

    # Compare three time-step levels for the actual candidate and same final time.
    coarse = _integrate_taylor_green(n, viscosity, dt, final_time)
    medium = _integrate_taylor_green(n, viscosity, dt / 2.0, final_time)
    fine = _integrate_taylor_green(n, viscosity, dt / 4.0, final_time)
    e_coarse = _relative_difference(coarse, medium)
    e_fine = _relative_difference(medium, fine)
    floor = 1e-13
    if max(e_coarse, e_fine) <= floor:
        ratio = None
        temporal_ok = True
        temporal_status = "BELOW_RESOLUTION_FLOOR"
    else:
        ratio = e_coarse / max(e_fine, 1e-30)
        # A broad band accommodates pre-asymptotic effects while rejecting
        # obvious loss of temporal convergence. This is a diagnostic, not a proof.
        temporal_ok = math.isfinite(ratio) and 4.0 <= ratio <= 64.0 and e_fine <= e_coarse
        temporal_status = "RATIO_CHECKED"
    checks.append({
        "name": "Candidate-specific temporal refinement",
        "status": "PASS" if temporal_ok else "FAIL",
        "value": {"dt": dt, "dt_half": dt / 2.0, "dt_quarter": dt / 4.0,
                  "coarse_to_medium_relative_difference": e_coarse,
                  "medium_to_fine_relative_difference": e_fine,
                  "observed_difference_ratio": ratio,
                  "diagnostic": temporal_status},
        "threshold": "finer difference <= coarser; ratio in [4,64] unless both are <= 1e-13",
    })

    passed = sum(item["status"] == "PASS" for item in checks)
    result = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "configuration": {"n": n, "viscosity": viscosity, "dt": dt, "final_time": final_time},
        "summary": {"checks_passed": passed, "checks_total": len(checks),
                    "checks_failed": len(checks) - passed},
        "status": "NUMERICALLY_REPRODUCIBLE" if passed == len(checks) else "INCONCLUSIVE_OR_REJECTED",
        "checks": checks,
        "limitations": [
            "Repeatability uses the same solver implementation and is not independent code validation.",
            "Temporal refinement samples one initial condition, one viscosity, one finite grid, and one finite time interval.",
            "No rigorous continuum error bounds or proof of any Clay alternative are produced.",
            "The existing audit's analytic shear-flow regression is a reference-solution check, not an independent 3D solver.",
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
    ]
    if "configuration" in result:
        lines.append(f"- Configuration: `{json.dumps(result['configuration'], ensure_ascii=False)}`")
    lines += ["", "| Check | Status | Value | Threshold |", "|---|---|---|---|"]
    for check in result.get("checks", []):
        lines.append("| " + check["name"] + " | " + check["status"] + " | "
                     + json.dumps(check["value"], ensure_ascii=False) + " | "
                     + check["threshold"] + " |")
    lines += ["", "## Limitations", ""]
    lines.extend("- " + item for item in result.get("limitations", []))
    lines += ["", "This report is numerical evidence only. It is not a mathematical proof.", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
