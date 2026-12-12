"""Numerical audit report; it cannot certify a continuum theorem or prize eligibility."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np

from .initial_conditions import make_initial_condition
from .research_diagnostics import enstrophy_budget, trapezoid_integral
from .scientific_filters import (
    cfl_bound,
    divergence_bound,
    finite_values,
    spatial_convergence,
)
from .solver import SpectralNavierStokes3D


def _rectangular_dealiasing_tail_fraction(field: np.ndarray) -> float:
    """Measure energy outside the solver's actual componentwise 2/3 mask."""
    values = np.asarray(field, dtype=np.float64)
    if values.ndim != 4 or values.shape[0] != 3 or len(set(values.shape[1:])) != 1:
        raise ValueError("velocity field must have shape (3, N, N, N)")
    if not np.all(np.isfinite(values)):
        raise ValueError("velocity field must be finite")
    n = values.shape[1]
    modes = np.fft.fftfreq(n) * n
    mx, my, mz = np.meshgrid(modes, modes, modes, indexing="ij")
    retained = (
        (np.abs(mx) <= n // 3)
        & (np.abs(my) <= n // 3)
        & (np.abs(mz) <= n // 3)
    )
    energy = np.sum(np.abs(np.fft.fftn(values, axes=(1, 2, 3))) ** 2, axis=0)
    total = float(np.sum(energy))
    return 0.0 if total == 0.0 else float(np.sum(energy[~retained]) / total)


def _check(name, passed, value, threshold, meaning):
    status = ("PASS" if passed else "FAIL") if isinstance(passed, bool) else passed
    if status not in {"PASS", "FAIL", "INCONCLUSIVE"}:
        raise ValueError(f"invalid audit status: {status}")
    return {
        "name": name,
        "status": status,
        "value": value,
        "threshold": threshold,
        "meaning": meaning,
    }


def _shear_error(n, nu, dt, final_time):
    solver = SpectralNavierStokes3D(n, nu)
    x = np.arange(n, dtype=float) * (2.0 * math.pi / n)
    _, y, _ = np.meshgrid(x, x, x, indexing="ij")
    initial = np.stack((np.sin(y), np.zeros_like(y), np.zeros_like(y)))
    solver.set_velocity(initial)
    steps = round(final_time / dt)
    if not math.isclose(steps * dt, final_time, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    for _ in range(steps):
        solver.step(dt)
    exact = math.exp(-nu * final_time) * initial
    return float(np.linalg.norm(solver.velocity() - exact) / np.linalg.norm(exact))


def _initial_field(name: str, n: int, seed: int):
    if name not in {"taylor-green", "abc-beltrami", "random-solenoidal"}:
        raise ValueError("unsupported initial condition")
    return make_initial_condition(name, n=n, seed=seed)


def _run_flow(n, nu, dt, final_time, initial_condition="taylor-green", seed=0):
    solver = SpectralNavierStokes3D(n, nu)
    solver.set_velocity(_initial_field(initial_condition, n, seed))
    times = [0.0]
    diagnostics = [solver.diagnostics(0.0, dt)]
    finite = bool(np.all(np.isfinite(solver.velocity_hat)))
    for step in range(1, round(final_time / dt) + 1):
        solver.step(dt)
        state_finite = bool(
            solver.velocity_hat is not None and np.all(np.isfinite(solver.velocity_hat))
        )
        finite = finite and state_finite
        if not state_finite:
            break
        time_value = step * dt
        times.append(time_value)
        diagnostics.append(solver.diagnostics(time_value, dt))

    energy_values = [item.kinetic_energy for item in diagnostics]
    enstrophy_values = [item.enstrophy for item in diagnostics]
    stretching_values = [item.vorticity_stretching for item in diagnostics]
    enstrophy_dissipation_values = [item.enstrophy_dissipation for item in diagnostics]
    vorticity_max_values = [item.max_vorticity for item in diagnostics]
    dissipation_values = [item.viscous_dissipation for item in diagnostics]
    divergence_values = [item.divergence_rms for item in diagnostics]
    cfl_values = [item.cfl for item in diagnostics]

    completed = len(diagnostics) - 1
    requested = round(final_time / dt)
    complete = completed == requested
    if complete:
        integrated_kinetic_dissipation = trapezoid_integral(times, dissipation_values)
        enstrophy_report = enstrophy_budget(
            times, enstrophy_values, stretching_values, enstrophy_dissipation_values
        )
        bkm_integral = trapezoid_integral(times, vorticity_max_values)
    else:
        integrated_kinetic_dissipation = None
        enstrophy_report = None
        bkm_integral = None

    initial = diagnostics[0]
    final = diagnostics[-1]
    if complete:
        energy_residual = (
            (initial.kinetic_energy - final.kinetic_energy) - integrated_kinetic_dissipation
        )
        energy_scale = max(
            abs(initial.kinetic_energy - final.kinetic_energy),
            abs(integrated_kinetic_dissipation),
            1e-30,
        )
        energy_relative_residual = abs(energy_residual) / energy_scale
    else:
        energy_relative_residual = None

    maximum_energy_increase = max(
        (right - left for left, right in zip(energy_values, energy_values[1:])),
        default=0.0,
    )
    trajectory = {
        "steps_completed": completed,
        "steps_requested": requested,
        "trajectory_complete": complete,
        "all_states_finite": finite and complete,
        "maximum_divergence_rms": max(divergence_values),
        "maximum_cfl": max(cfl_values),
        "maximum_energy_increase": maximum_energy_increase,
        "integrated_kinetic_dissipation": integrated_kinetic_dissipation,
        "kinetic_energy_balance_relative_residual": energy_relative_residual,
        "enstrophy_budget": enstrophy_report,
        "bkm_vorticity_sup_time_integral_sampled": bkm_integral,
        "maximum_vorticity": max(vorticity_max_values),
        "times": times,
        "kinetic_energy_history": energy_values,
        "enstrophy_history": enstrophy_values,
        "vorticity_stretching_history": stretching_values,
        "enstrophy_dissipation_history": enstrophy_dissipation_values,
        "max_vorticity_history": vorticity_max_values,
        "final_spectral_energy_bands": solver.spectral_energy_bands(),
    }
    return solver.velocity(), initial, final, energy_relative_residual, trajectory


def _git_revision() -> str:
    revision = os.environ.get("GITHUB_SHA")
    if revision:
        return revision
    root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
            text=True, check=False, timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "UNKNOWN"
    return result.stdout.strip() if result.returncode == 0 else "UNKNOWN"



def run_audit(n=8, viscosity=0.01, dt=0.0005, final_time=0.01, output_dir="reports", initial_condition="taylor-green", seed=0):
    if n < 8 or n % 2:
        raise ValueError("n must be even and >= 8")
    if not all(math.isfinite(float(x)) and float(x) > 0 for x in (viscosity, dt, final_time)):
        raise ValueError("viscosity, dt, and final_time must be finite and positive")
    if not math.isclose(round(final_time / dt) * dt, final_time, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    if initial_condition not in {"taylor-green", "abc-beltrami", "random-solenoidal"}:
        raise ValueError("unsupported initial_condition")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    checks = []
    field, initial, final, budget, trajectory = _run_flow(
        n, viscosity, dt, final_time, initial_condition, seed
    )
    checks.append(
        _check(
            "Incompresibilidad discreta",
            final.divergence_rms < 1e-10,
            final.divergence_rms,
            "< 1e-10",
            "Divergence RMS for this finite-grid run.",
        )
    )
    checks.append(
        _check(
            "Campo de velocidad finito",
            bool(np.all(np.isfinite(field))),
            bool(np.all(np.isfinite(field))),
            "all finite",
            "Detects NaN and infinity.",
        )
    )
    checks.append(
        _check(
            "La energía no aumenta sin forzamiento",
            final.kinetic_energy <= initial.kinetic_energy + 1e-12,
            final.kinetic_energy - initial.kinetic_energy,
            "delta E <= 1e-12",
            "Necessary energy-behaviour check for this test case.",
        )
    )
    identity = abs(final.viscous_dissipation - 2 * viscosity * final.enstrophy) / max(
        final.viscous_dissipation, 1e-30
    )
    checks.append(
        _check(
            "Identidad entre vorticidad y gradiente",
            identity < 1e-9,
            identity,
            "relative residual < 1e-9",
            "Periodic divergence-free identity: mean|grad u|^2 = mean|curl u|^2.",
        )
    )
    checks.append(
        _check(
            "Balance energético integrado",
            budget < 5e-3,
            budget,
            "relative trapezoidal residual < 5e-3",
            "Compares kinetic-energy loss with integrated viscous dissipation.",
        )
    )
    finite_check = finite_values(field)
    checks.append(
        _check(
            "Finitud de todos los estados temporales",
            trajectory["all_states_finite"] and finite_check.status == "PASS",
            trajectory["all_states_finite"],
            "all Fourier states finite at every step",
            "Inspect every stored time-step state and the final velocity field.",
        )
    )
    divergence_check = divergence_bound(
        [trajectory["maximum_divergence_rms"]], tolerance=1e-10
    )
    checks.append(
        _check(
            "Divergencia máxima de la trayectoria",
            divergence_check.status,
            divergence_check.value,
            divergence_check.criterion,
            "Track the maximum divergence over the complete run.",
        )
    )
    cfl_check = cfl_bound([trajectory["maximum_cfl"]], maximum=1.0)
    checks.append(
        _check(
            "CFL máximo de la trayectoria",
            cfl_check.status,
            cfl_check.value,
            cfl_check.criterion,
            "Finite-run CFL screening threshold; not a rigorous stability bound.",
        )
    )
    enstrophy_budget_result = trajectory["enstrophy_budget"]
    checks.append(
        _check(
            "Balance integral de enstrofía: estiramiento menos disipación",
            (
                "INCONCLUSIVE"
                if enstrophy_budget_result is None
                else (
                    "PASS"
                    if enstrophy_budget_result["relative_residual"] <= 5e-3
                    else "FAIL"
                )
            ),
            enstrophy_budget_result,
            "relative sampled budget residual <= 5e-3",
            "Checks delta Z = integral(omega.S.omega) - integral(nu*|grad omega|^2); sampled finite-grid identity only.",
        )
    )
    checks.append(
        _check(
            "Monotonía energética en todos los pasos",
            trajectory["maximum_energy_increase"] <= 1e-11,
            trajectory["maximum_energy_increase"],
            "maximum one-step energy increase <= 1e-11",
            "Track every time-step energy increment for this unforced periodic benchmark.",
        )
    )
    dealiasing_tail = _rectangular_dealiasing_tail_fraction(field)
    checks.append(
        _check(
            "Energía fuera de la máscara rectangular 2/3",
            dealiasing_tail <= 1e-12,
            dealiasing_tail,
            "energy fraction outside the componentwise 2/3 mask <= 1e-12",
            "Checks the exact rectangular truncation mask used by this solver, not a radial cutoff.",
        )
    )

    coarse = _shear_error(16, 1.0, 0.05, 0.2)
    fine = _shear_error(16, 1.0, 0.025, 0.2)
    ratio = coarse / max(fine, 1e-30)
    checks.append(
        _check(
            "Refinamiento temporal de cuarto orden RK4",
            12 <= ratio <= 20,
            ratio,
            "error ratio in [12,20], expected near 16",
            "Exact decaying shear-flow regression with dt halved.",
        )
    )
    checks.append(
        _check(
            "Concordancia con la solución exacta de cizalladura",
            fine < 1e-8,
            fine,
            "relative L2 error < 1e-8",
            "Compared with u=(exp(-nu*t) sin(y),0,0).",
        )
    )

    resolutions = (n, 2 * n, 4 * n)
    grid_differences = []
    spatial_assessment = None
    if initial_condition == "random-solenoidal":
        # Separate seeded random realizations at different N are not nested projections.
        spatial_assessment = {
            "name": "spatial_convergence",
            "status": "INCONCLUSIVE",
            "value": None,
            "criterion": "a common nested initial datum is required",
        }
        checks.append(
            _check(
                "Refinamiento espacial con dato inicial común",
                "INCONCLUSIVE",
                None,
                "same continuum initial datum on nested grids",
                "Random realizations at different N are not pointwise samples of one common field.",
            )
        )
    else:
        fields = {}
        for resolution in resolutions:
            fields[resolution] = _run_flow(
                resolution, viscosity, dt, final_time, initial_condition, seed
            )[0]
        for low, high in pairwise(resolutions):
            restricted = fields[high][:, ::2, ::2, ::2]
            error = float(
                np.linalg.norm(fields[low] - restricted)
                / max(np.linalg.norm(restricted), 1e-30)
            )
            grid_differences.append(
                {"resolutions": [low, high], "relative_l2_difference": error}
            )
        grid_ok = all(item["relative_l2_difference"] < 1e-3 for item in grid_differences)
        checks.append(
            _check(
                "Consistencia entre mallas anidadas (exploratoria)",
                grid_ok,
                grid_differences,
                "each relative L2 difference < 1e-3",
                "One short-time nested-grid comparison; not a convergence theorem.",
            )
        )
        spatial_assessment = spatial_convergence(
            [item["relative_l2_difference"] for item in grid_differences],
            refinement=2.0,
            minimum_order=0.0,
        )

    spatial_status = (
        spatial_assessment.status
        if hasattr(spatial_assessment, "status")
        else spatial_assessment["status"]
    )
    spatial_value = (
        spatial_assessment.value
        if hasattr(spatial_assessment, "value")
        else spatial_assessment["value"]
    )
    spatial_criterion = (
        spatial_assessment.criterion
        if hasattr(spatial_assessment, "criterion")
        else spatial_assessment["criterion"]
    )
    checks.append(
        _check(
            "Indicador de orden espacial en tres resoluciones",
            spatial_status,
            spatial_value,
            spatial_criterion,
            "Estimate an inter-grid difference order on N, 2N and 4N; not a continuum error bound.",
        )
    )

    passed = sum(c["status"] == "PASS" for c in checks)
    failed = sum(c["status"] == "FAIL" for c in checks)
    inconclusive = sum(c["status"] == "INCONCLUSIVE" for c in checks)
    report = {
        "title": "Navier-Stokes Lab Navier–Stokes Lab — Auditoría numérica",
        "generated_utc": datetime.now(UTC).isoformat(),
        "version": "0.4.0",
        "report_schema_version": 2,
        "research_question": "How do vortex stretching and viscous diffusion compete in an unforced periodic 3D flow?",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "code_revision": _git_revision(),
        "platform": platform.platform(),
        "configuration": {
            "initial_condition": initial_condition,
            "random_seed": seed if initial_condition == "random-solenoidal" else None,
            "domain": "[0,2*pi)^3",
            "external_forcing": "f = 0 (exactly no external forcing term)",
            "n": n,
            "viscosity": viscosity,
            "dt": dt,
            "final_time": final_time,
            "spatial_method": "Fourier pseudo-spectral, rectangular 2/3 truncation",
            "time_integrator": "classical RK4",
        },
        "summary": {
            "checks_passed": passed,
            "checks_failed": failed,
            "checks_total": len(checks),
            "checks_inconclusive": inconclusive,
            "numerical_status": (
                "FAIL" if failed else ("INCONCLUSIVE" if inconclusive else "PASS")
            ),
            "millennium_prize_readiness": "NOT_ESTABLISHED",
        },
        "checks": checks,
        "grid_comparison": grid_differences,
        "mathematical_diagnostics": {
            "enstrophy_identity": "(1/2) d_t <|omega|^2> = <omega . S omega> - nu <|grad omega|^2>",
            "enstrophy_budget": trajectory["enstrophy_budget"],
            "bkm_criterion": {
                "continuum_statement": "For a sufficiently regular 3D solution, finite integral of ||omega(t)||_infinity on a finite interval is a continuation criterion.",
                "sampled_finite_grid_integral": trajectory["bkm_vorticity_sup_time_integral_sampled"],
                "status": "DIAGNOSTIC_ONLY_NOT_A_CONTINUUM_CERTIFICATE",
                "limitation": "Finite spatial grids and sampled times cannot certify the continuum L-infinity time integral."
            },
            "spectral_energy_bands": trajectory["final_spectral_energy_bands"],
            "proof_status": "NOT_PROVEN",
            "regularity_hypothesis_status": "NOT_DECIDED"
        },
        "trajectory_diagnostics": trajectory,
        "spatial_refinement_assessment": spatial_assessment.to_dict() if hasattr(spatial_assessment, "to_dict") else spatial_assessment,
        "Clay_alternatives": {
            "A_R3_unforced_global_smoothness": "NOT_PROVEN",
            "B_periodic_unforced_global_smoothness": "NOT_PROVEN",
            "C_R3_forced_breakdown": "NOT_IMPLEMENTED_OR_PROVEN",
            "D_periodic_forced_breakdown": "NOT_IMPLEMENTED_OR_PROVEN",
            "reason": "Finite Fourier truncations over finite time do not prove a continuum theorem. "
            "The code does not quantify over all admissible data and has no rigorous error bounds.",
        },
        "prize_conditions": {
            "qualifying_publication": "NO EVALUADO POR EL PROGRAMA",
            "two_year_waiting_period": "NO EVALUADO POR EL PROGRAMA",
            "general_mathematical_acceptance": "NO EVALUADO POR EL PROGRAMA",
            "direct_submission": "EL CMI NO ACEPTA PRESENTACIONES DIRECTAS",
            "note": "Clay requires publication in a qualifying outlet, at least two years, and "
            "general acceptance before consideration.",
        },
        "interpretation": "Passing these selected numerical checks is not proof of global existence, "
        "uniqueness, smoothness, blow-up, or prize eligibility.",
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "audit_report.json"
    md_path = out / "audit_report.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# " + report["title"],
        "",
        "- Fecha de generación (UTC): " + report["generated_utc"],
        "- Resultado numérico: "
        + {"PASS": "SUPERADA", "FAIL": "FALLIDA", "INCONCLUSIVE": "INCONCLUSA"}[
            report["summary"]["numerical_status"]
        ]
        + " ("
        + str(passed)
        + "/"
        + str(len(checks))
        + " comprobaciones superadas)",
        "- Estado de resolución del problema del milenio: NO ESTABLECIDO",
        "",
        "| Comprobación | Resultado | Valor | Criterio |",
        "|---|---|---|---|",
    ]
    for item in checks:
        lines.append(
            "| "
            + item["name"]
            + " | "
            + {"PASS": "SUPERADA", "FAIL": "FALLIDA", "INCONCLUSIVE": "INCONCLUSA"}[item["status"]]
            + " | "
            + json.dumps(item["value"], ensure_ascii=False)
            + " | "
            + item["threshold"]
            + " |"
        )
    lines += [
        "",
        "## Pregunta científica: flujo periódico no forzado",
        "",
        f"- Dato inicial: {initial_condition}",
        "- Fuerza externa: exactamente nula (f = 0).",
        "- Dominio: toro tridimensional periódico.",
        "- Viscosidad: estrictamente positiva.",
        "",
        "### Balance de enstrofía",
        "",
        "1/2 d_t <|omega|^2> = <omega.S.omega> - nu <|grad omega|^2>",
        "",
        "La producción por estiramiento y la disipación viscosa se registran por paso y se integran mediante trapecios. El residuo solo evalúa el presupuesto muestreado de esta malla.",
        "",
        "### Criterio de BKM: indicador numérico",
        "",
        f"- Integral temporal muestreada de la vorticidad máxima: {trajectory['bkm_vorticity_sup_time_integral_sampled']}",
        "- Estado: DIAGNOSTIC_ONLY_NOT_A_CONTINUUM_CERTIFICATE.",
        "- Una integral discreta finita no demuestra que la integral de la solución continua sea finita.",
        "",
        "### Energía espectral por bandas",
        "",
        json.dumps(trajectory["final_spectral_energy_bands"], ensure_ascii=False),
        "",
        "## Alternativas del problema del milenio",
        "",
        "- A — regularidad global sin forzamiento en todo el espacio: NO DEMOSTRADA",
        "- B — regularidad global periódica sin forzamiento: NO DEMOSTRADA",
        "- C — pérdida de regularidad con forzamiento en todo el espacio: NO IMPLEMENTADA NI DEMOSTRADA",
        "- D — pérdida de regularidad periódica con forzamiento: NO IMPLEMENTADA NI DEMOSTRADA",
        "",
        report["Clay_alternatives"]["reason"],
        "",
        "## Condiciones del proceso del premio",
        "",
        "- Publicación válida: no evaluada por este programa.",
        "- Plazo de dos años desde la publicación: no evaluado por este programa.",
        "- Aceptación general: no evaluada por este programa.",
        "- El CMI no acepta presentaciones directas.",
        "",
        "## Interpretación",
        "",
        report["interpretation"],
        "",
        "## Reproducibilidad",
        "",
        "- Python: " + report["python"],
        "- NumPy: " + report["numpy"],
        "- Plataforma: " + report["platform"],
        "- Configuración: " + json.dumps(report["configuration"], ensure_ascii=False),
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    report["artifacts"] = {"markdown": str(md_path), "json": str(json_path)}
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Ejecutar una auditoría numérica y del alcance del problema de Clay."
    )
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--nu", type=float, default=0.01)
    parser.add_argument("--dt", type=float, default=0.0005)
    parser.add_argument("--final-time", type=float, default=0.01)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument(
        "--initial-condition",
        choices=("taylor-green", "abc-beltrami", "random-solenoidal"),
        default="taylor-green",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    report = run_audit(
        args.n, args.nu, args.dt, args.final_time, args.output_dir,
        initial_condition=args.initial_condition, seed=args.seed
    )
    print(json.dumps(report["summary"], indent=2))
    print("Informe Markdown: " + report["artifacts"]["markdown"])
    print("Informe JSON: " + report["artifacts"]["json"])
    if report["summary"]["numerical_status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
