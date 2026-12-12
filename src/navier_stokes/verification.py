"""Multi-stage numerical verification using independent discretization paths.

All tests are finite numerical diagnostics. They can expose implementation errors
but cannot prove continuum convergence, global regularity, blow-up, or a Clay theorem.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np

from .finite_difference import PeriodicFiniteDifference3D
from .research_diagnostics import enstrophy_budget, trapezoid_integral
from .solver import SpectralNavierStokes3D, taylor_green_vortex


def _integrate_taylor_green(
    n: int, nu: float, dt: float, final_time: float
) -> tuple[np.ndarray, dict]:
    steps = round(final_time / dt)
    if not math.isclose(steps * dt, final_time, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    solver = SpectralNavierStokes3D(n=n, viscosity=nu)
    solver.set_velocity(taylor_green_vortex(n))
    first = solver.diagnostics(0.0, dt)
    times = [0.0]
    energy_values = [first.kinetic_energy]
    enstrophy_values = [first.enstrophy]
    stretching_values = [first.vorticity_stretching]
    enstrophy_dissipation_values = [first.enstrophy_dissipation]
    vorticity_max_values = [first.max_vorticity]
    divergence_values = [first.divergence_rms]
    dissipation_residuals = []
    finite = True
    for step in range(1, steps + 1):
        solver.step(dt)
        state = solver.velocity_hat
        finite = finite and bool(state is not None and np.all(np.isfinite(state)))
        diag = solver.diagnostics(step * dt, dt)
        times.append(step * dt)
        energy_values.append(diag.kinetic_energy)
        enstrophy_values.append(diag.enstrophy)
        stretching_values.append(diag.vorticity_stretching)
        enstrophy_dissipation_values.append(diag.enstrophy_dissipation)
        vorticity_max_values.append(diag.max_vorticity)
        divergence_values.append(diag.divergence_rms)
        dissipation_residuals.append(
            abs(diag.viscous_dissipation - 2.0 * nu * diag.enstrophy)
            / max(diag.viscous_dissipation, 1e-30)
        )
        if not finite:
            break

    complete = len(times) == steps + 1
    if complete:
        bkm_sampled_integral = trapezoid_integral(times, vorticity_max_values)
        enstrophy_budget_result = enstrophy_budget(
            times,
            enstrophy_values,
            stretching_values,
            enstrophy_dissipation_values,
        )
    else:
        bkm_sampled_integral = None
        enstrophy_budget_result = None

    metrics = {
        "steps_completed": len(energy_values) - 1,
        "steps_requested": steps,
        "all_states_finite": finite and complete,
        "maximum_divergence_rms": max(divergence_values),
        "maximum_energy_increase": max(
            (right - left for left, right in pairwise(energy_values)), default=0.0
        ),
        "maximum_dissipation_identity_residual": max(dissipation_residuals, default=0.0),
        "initial_energy": energy_values[0],
        "final_energy": energy_values[-1],
        "maximum_vorticity": max(vorticity_max_values),
        "sampled_bkm_vorticity_sup_time_integral": bkm_sampled_integral,
        "enstrophy_budget": enstrophy_budget_result,
    }
    return solver.velocity(), metrics


def _integrate_independent_shear(
    n: int, nu: float, dt: float, final_time: float
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run the independent finite-difference solver on a semi-discrete exact mode."""
    steps = round(final_time / dt)
    if not math.isclose(steps * dt, final_time, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    h = 2.0 * math.pi / n
    coordinate = np.arange(n, dtype=np.float64) * h
    _, y, _ = np.meshgrid(coordinate, coordinate, coordinate, indexing="ij")
    initial = np.stack((np.sin(y), np.zeros_like(y), np.zeros_like(y)))
    solver = PeriodicFiniteDifference3D(n=n, viscosity=nu)
    solver.set_velocity(initial)
    max_divergence = solver.diagnostics()["divergence_rms"]
    all_finite = True
    for _ in range(steps):
        solver.step(dt)
        diagnostics = solver.diagnostics()
        max_divergence = max(max_divergence, float(diagnostics["divergence_rms"]))
        all_finite = all_finite and bool(diagnostics["finite"])
    numerical = solver.velocity()
    # Exact solution of the semi-discrete centered-difference heat equation.
    eigenvalue = 2.0 * (math.cos(h) - 1.0) / (h * h)
    expected = math.exp(nu * eigenvalue * final_time) * initial
    metrics = {
        "all_states_finite": all_finite,
        "maximum_divergence_rms": max_divergence,
        "semi_discrete_eigenvalue": eigenvalue,
        "relative_l2_error": float(
            np.linalg.norm(numerical - expected) / max(np.linalg.norm(expected), 1e-30)
        ),
    }
    return numerical, expected, metrics


def _integrate_independent_taylor_green(
    n: int, nu: float, dt: float, final_time: float
) -> tuple[np.ndarray, dict]:
    steps = round(final_time / dt)
    if not math.isclose(steps * dt, final_time, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    solver = PeriodicFiniteDifference3D(n=n, viscosity=nu)
    solver.set_velocity(taylor_green_vortex(n))
    maximum_divergence = float(solver.diagnostics()["divergence_rms"])
    all_finite = True
    for _ in range(steps):
        solver.step(dt)
        diagnostics = solver.diagnostics()
        maximum_divergence = max(maximum_divergence, float(diagnostics["divergence_rms"]))
        all_finite = all_finite and bool(diagnostics["finite"])
    return solver.velocity(), {
        "all_states_finite": all_finite,
        "maximum_divergence_rms": maximum_divergence,
    }


def _relative_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.linalg.norm(left - right) / max(np.linalg.norm(right), 1e-30))


def _add_check(
    checks: list[dict], name: str, passed: bool | str, value, threshold: str, operation: str
) -> None:
    status = ("PASS" if passed else "FAIL") if isinstance(passed, bool) else passed
    if status not in {"PASS", "FAIL", "INCONCLUSIVE"}:
        raise ValueError(f"invalid check status: {status}")
    checks.append({"name": name, "status": status, "value": value,
                   "threshold": threshold, "operation": operation})


def verify_candidate(
    *,
    n: int,
    viscosity: float,
    dt: float,
    final_time: float,
    initial_report: dict,
    output_dir: str | Path,
) -> dict:
    """Run a deeper finite test battery, including an independent finite-difference solver."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    operations = [
        "1. Confirmar que la auditoría espectral preliminar se ha superado.",
        "2. Repetir el problema espectral desde instancias nuevas del método numérico.",
        "3. Comparar las soluciones espectrales con dt, dt/2 y dt/4.",
        "4. Comprobar que los coeficientes de Fourier son finitos en cada paso temporal.",
        "5. Registrar la incompresibilidad, la energía cinética y la disipación viscosa.",
        "6. Ejecutar un método independiente de diferencias finitas de segundo orden con Heun RK2.",
        "7. Contrastar el método independiente con el modo de cizalladura semidiscreto de solución exacta.",
        "8. Ejecutar los datos de Taylor–Green con el método independiente y registrar divergencia y finitud.",
        "9. Comparar los campos finales de velocidad de ambos métodos numéricos independientes.",
        "10. Guardar la identidad de los métodos, la configuración, las métricas y los criterios en JSON y Markdown.",
    ]

    audit_passed = initial_report.get("summary", {}).get("numerical_status") == "PASS"
    _add_check(
        checks,
        "Filtro de auditoría inicial",
        audit_passed,
        initial_report.get("summary", {}).get("numerical_status", "UNKNOWN"),
        "el estado de la auditoría inicial debe ser SUPERADA",
        "Descartar inmediatamente la investigación si falla alguna comprobación preliminar.",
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
        checks,
        "Reproducibilidad del método espectral en ejecuciones nuevas",
        repeat_ok,
        {
            "relative_l2_difference": repeat_error,
            "first_sha256": repeat_hash_a,
            "repeat_sha256": repeat_hash_b,
        },
        "identical state hash and relative L2 difference <= 1e-14",
        "Run twice from independent fresh Fourier solver objects and compare final arrays and hashes.",
    )

    coarse, coarse_metrics = _integrate_taylor_green(n, viscosity, dt, final_time)
    medium, medium_metrics = _integrate_taylor_green(n, viscosity, dt / 2.0, final_time)
    fine, fine_metrics = _integrate_taylor_green(n, viscosity, dt / 4.0, final_time)
    e_coarse = _relative_difference(coarse, medium)
    e_fine = _relative_difference(medium, fine)
    floor = 100.0 * np.finfo(np.float64).eps
    ratio = None
    observed_order = None
    if not math.isfinite(e_coarse) or not math.isfinite(e_fine):
        temporal_status, temporal_diagnostic = "FAIL", "NON_FINITE_REFINEMENT_ERROR"
    elif e_coarse <= floor or e_fine <= floor:
        temporal_status, temporal_diagnostic = "INCONCLUSIVE", "BELOW_RESOLUTION_FLOOR"
    elif e_fine <= 0.0:
        temporal_status, temporal_diagnostic = "INCONCLUSIVE", "FINE_ERROR_UNRESOLVED"
    else:
        ratio = e_coarse / e_fine
        observed_order = math.log(ratio, 2.0) if ratio > 0.0 else None
        temporal_status = ("PASS" if e_fine < e_coarse and observed_order is not None
                           and 3.25 <= observed_order <= 4.75 else "FAIL")
        temporal_diagnostic = "OBSERVED_ORDER_CHECKED"
    _add_check(
        checks, "Refinamiento temporal espectral de tres niveles", temporal_status,
        {"dt": dt, "dt_half": dt / 2.0, "dt_quarter": dt / 4.0,
         "coarse_to_medium_relative_difference": e_coarse,
         "medium_to_fine_relative_difference": e_fine, "observed_difference_ratio": ratio,
         "observed_order": observed_order, "resolution_floor": floor,
         "diagnostic": temporal_diagnostic},
        "RK4 observed order in [3.25,4.75], both errors above floor and decreasing",
        "Compare three temporal resolutions at fixed spatial grid; below-floor results are inconclusive.",
    )

    trajectories = (first_metrics, repeat_metrics, coarse_metrics, medium_metrics, fine_metrics)
    finite_ok = all(metrics["all_states_finite"] for metrics in trajectories)
    _add_check(
        checks,
        "Estado espectral finito en cada paso temporal",
        finite_ok,
        {
            key: metrics["all_states_finite"]
            for key, metrics in zip(("base", "repeat", "dt", "dt_half", "dt_quarter"), trajectories)
        },
        "todos los estados de Fourier son finitos y se han completado todos los pasos",
        "Inspect every computed Fourier state in all repeated and refined trajectories.",
    )

    max_divergence = max(
        metrics["maximum_divergence_rms"]
        for metrics in (first_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks,
        "Incompresibilidad espectral durante las trayectorias",
        max_divergence < 1e-9,
        max_divergence,
        "divergencia RMS máxima < 1e-9",
        "Record divergence RMS after every step in dt, dt/2 and dt/4 trajectories.",
    )

    max_energy_increase = max(
        metrics["maximum_energy_increase"]
        for metrics in (first_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks,
        "Monotonía de energía cinética espectral sin forzamiento",
        max_energy_increase <= 1e-11,
        max_energy_increase,
        "aumento máximo de energía en un paso <= 1e-11",
        "Track kinetic energy at every time step; this is a finite-run diagnostic.",
    )

    max_identity_residual = max(
        metrics["maximum_dissipation_identity_residual"]
        for metrics in (first_metrics, medium_metrics, fine_metrics)
    )
    _add_check(
        checks,
        "Identidad de disipación viscosa espectral",
        max_identity_residual < 1e-8,
        max_identity_residual,
        "residuo relativo máximo < 1e-8",
        "Check viscous dissipation = 2*nu*enstrophy at every recorded step.",
    )

    fd_shear, fd_shear_exact, fd_shear_metrics = _integrate_independent_shear(
        n, viscosity, dt, final_time
    )
    fd_shear_error = fd_shear_metrics["relative_l2_error"]
    _add_check(
        checks,
        "Método independiente de diferencias finitas: modo de cizalladura semidiscreto exacto",
        bool(fd_shear_metrics["all_states_finite"])
        and fd_shear_metrics["maximum_divergence_rms"] < 1e-10
        and fd_shear_error < 1e-7,
        fd_shear_metrics,
        "finite; divergence RMS < 1e-10; relative error < 1e-7",
        "Use centered finite differences + Heun RK2 and compare with the exact solution "
        "of the corresponding semi-discrete discrete-Laplacian eigenmode.",
    )

    fd_tg, fd_tg_metrics = _integrate_independent_taylor_green(n, viscosity, dt, final_time)
    _add_check(
        checks,
        "Método independiente de diferencias finitas: trayectoria de Taylor–Green",
        bool(fd_tg_metrics["all_states_finite"]) and fd_tg_metrics["maximum_divergence_rms"] < 1e-9,
        fd_tg_metrics,
        "finite at every step; maximum divergence RMS < 1e-9",
        "Run the same Taylor-Green initial data using a separate centered-difference "
        "spatial operator, discrete pressure projection, and Heun RK2 time integrator.",
    )

    solver_difference = _relative_difference(first, fd_tg)
    _add_check(
        checks,
        "Concordancia entre los métodos espectral y de diferencias finitas",
        math.isfinite(solver_difference) and solver_difference < 1e-3,
        solver_difference,
        "diferencia L2 relativa < 1e-3 en esta prueba de malla finita",
        "Compare the final velocity fields from two different spatial discretizations "
        "and time integrators, using identical initial data, viscosity, time step, and final time.",
    )

    passed = sum(item["status"] == "PASS" for item in checks)
    failed = sum(item["status"] == "FAIL" for item in checks)
    inconclusive = sum(item["status"] == "INCONCLUSIVE" for item in checks)
    final_status = "REJECTED" if failed else (
        "INCONCLUSIVE" if inconclusive else "NUMERICALLY_CONVERGENT"
    )
    result = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "configuration": {"n": n, "viscosity": viscosity, "dt": dt, "final_time": final_time},
        "solver_independence": {
            "primary": "Fourier pseudoespectral + proyección de Leray + RK4",
            "reference": "Diferencias finitas centradas + proyección discreta de presión + Heun RK2",
            "shared_physics": "Mismo modelo periódico, incompresible y sin forzamiento, con los mismos datos iniciales",
        },
        "summary": {"checks_passed": passed, "checks_failed": failed,
                    "checks_inconclusive": inconclusive, "checks_total": len(checks)},
        "status": final_status,
        "scientific_scope": (
            "NUMERICALLY_CONVERGENT describes this finite benchmark's temporal order test only; "
            "it is not spatial convergence, a continuum error bound, or a theorem."
        ),
        "checks": checks,
        "operations": operations,
        "trajectory_metrics": {
            "spectral_dt": first_metrics,
            "spectral_repeat": repeat_metrics,
            "spectral_dt_half": medium_metrics,
            "spectral_dt_quarter": fine_metrics,
            "finite_difference_shear": fd_shear_metrics,
            "finite_difference_taylor_green": fd_tg_metrics,
            "finite_difference_shear_final_relative_error": _relative_difference(
                fd_shear, fd_shear_exact
            ),
            "spectral_vs_finite_difference_taylor_green_relative_difference": (
                _relative_difference(first, fd_tg)
            ),
        },
        "bkm_time_refinement_diagnostic": {
            "dt": coarse_metrics["sampled_bkm_vorticity_sup_time_integral"],
            "dt_half": medium_metrics["sampled_bkm_vorticity_sup_time_integral"],
            "dt_quarter": fine_metrics["sampled_bkm_vorticity_sup_time_integral"],
            "relative_change_dt_to_half": (
                abs(
                    coarse_metrics["sampled_bkm_vorticity_sup_time_integral"]
                    - medium_metrics["sampled_bkm_vorticity_sup_time_integral"]
                )
                / max(
                    abs(medium_metrics["sampled_bkm_vorticity_sup_time_integral"]),
                    1e-30,
                )
                if coarse_metrics["sampled_bkm_vorticity_sup_time_integral"] is not None
                and medium_metrics["sampled_bkm_vorticity_sup_time_integral"] is not None
                else None
            ),
            "relative_change_half_to_quarter": (
                abs(
                    medium_metrics["sampled_bkm_vorticity_sup_time_integral"]
                    - fine_metrics["sampled_bkm_vorticity_sup_time_integral"]
                )
                / max(
                    abs(fine_metrics["sampled_bkm_vorticity_sup_time_integral"]),
                    1e-30,
                )
                if medium_metrics["sampled_bkm_vorticity_sup_time_integral"] is not None
                and fine_metrics["sampled_bkm_vorticity_sup_time_integral"] is not None
                else None
            ),
            "enstrophy_budgets": {
                "dt": coarse_metrics["enstrophy_budget"],
                "dt_half": medium_metrics["enstrophy_budget"],
                "dt_quarter": fine_metrics["enstrophy_budget"],
            },
            "status": "FINITE_GRID_SAMPLED_DIAGNOSTIC_ONLY",
            "limitation": (
                "Temporal refinement of sampled values does not certify the continuum "
                "BKM integral or any global regularity statement."
            ),
        },
        "limitations": [
            "The reference solver is an independent discretization and integrator, but is not independently certified CFD software.",
            "The finite-difference cross-check is performed on selected finite-grid trajectories and benchmark data only.",
            "Temporal and spatial refinement do not supply rigorous continuum error bounds.",
            "The sampled time integral of the finite-grid maximum vorticity is not a continuum BKM bound.",
            "No theorem over all admissible initial data or forcing is produced.",
            "Passing this battery is a numerical research lead only, never an automatic Millennium Problem solution.",
        ],
    }
    _write_report(out, result)
    return result


def _write_report(out: Path, result: dict) -> None:
    json_path = out / "verification_report.json"
    md_path = out / "verification_report.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Informe de verificación de la investigación",
        "",
        f"- Estado: **{result.get('status', 'DESCONOCIDO')}**",
        f"- Fecha de generación (UTC): {result.get('generated_utc', 'desconocida')}",
    ]
    if "configuration" in result:
        lines.append(
            f"- Configuración: `{json.dumps(result['configuration'], ensure_ascii=False)}`"
        )
    if result.get("solver_independence"):
        lines += [
            "",
            "## Independencia de los métodos numéricos",
            "",
            json.dumps(result["solver_independence"], ensure_ascii=False),
            "",
        ]
    checks_passed = result.get("summary", {}).get("checks_passed", 0)
    checks_total = result.get("summary", {}).get("checks_total", 0)
    lines += [
        "",
        "## Resultado general",
        "",
        f"- Comprobaciones superadas: {checks_passed}/{checks_total}",
        f"- Comprobaciones inconclusas: {result.get('summary', {}).get('checks_inconclusive', 0)}",
        "",
        "| Comprobación | Resultado | Valor | Criterio |",
        "|---|---|---|---|",
    ]
    for check in result.get("checks", []):
        lines.append(
            "| "
            + check["name"]
            + " | "
            + {"PASS": "SUPERADA", "FAIL": "FALLIDA", "INCONCLUSIVE": "INCONCLUSA"}[check["status"]]
            + " | "
            + json.dumps(check["value"], ensure_ascii=False)
            + " | "
            + check["threshold"]
            + " |"
        )
        lines.append("")
        lines.append("**Operación realizada:** " + check.get("operation", "No registrada."))
    lines += ["", "## Comprobaciones realizadas", ""]
    lines.extend("- " + item for item in result.get("operations", []))
    if result.get("trajectory_metrics"):
        lines += [
            "",
            "## Diagnósticos de las trayectorias",
            "",
            "```json",
            json.dumps(result["trajectory_metrics"], indent=2, ensure_ascii=False),
            "```",
        ]
    lines += ["", "## Limitaciones", ""]
    lines.extend("- " + item for item in result.get("limitations", []))
    lines += [
        "",
        "Este informe contiene únicamente evidencia numérica. No es una demostración matemática.",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
