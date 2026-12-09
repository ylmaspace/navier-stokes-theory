"""Numerical audit report; it cannot certify a continuum theorem or prize eligibility."""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np

from .solver import SpectralNavierStokes3D, taylor_green_vortex


def _check(name, passed, value, threshold, meaning):
    return {
        "name": name,
        "status": "PASS" if passed else "FAIL",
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


def _run_tg(n, nu, dt, final_time):
    solver = SpectralNavierStokes3D(n, nu)
    solver.set_velocity(taylor_green_vortex(n))
    initial = solver.diagnostics(0.0)
    integral = 0.0
    previous = initial.viscous_dissipation
    for step in range(1, round(final_time / dt) + 1):
        solver.step(dt)
        diag = solver.diagnostics(step * dt, dt)
        integral += 0.5 * (previous + diag.viscous_dissipation) * dt
        previous = diag.viscous_dissipation
    final = solver.diagnostics(final_time, dt)
    residual = (initial.kinetic_energy - final.kinetic_energy) - integral
    relative = abs(residual) / max(initial.kinetic_energy, integral, 1e-30)
    return solver.velocity(), initial, final, relative


def run_audit(n=8, viscosity=0.01, dt=0.0005, final_time=0.01, output_dir="reports"):
    if n < 8 or n % 2:
        raise ValueError("n must be even and >= 8")
    if not all(math.isfinite(float(x)) and float(x) > 0 for x in (viscosity, dt, final_time)):
        raise ValueError("viscosity, dt, and final_time must be finite and positive")
    if not math.isclose(round(final_time / dt) * dt, final_time, abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")

    checks = []
    field, initial, final, budget = _run_tg(n, viscosity, dt, final_time)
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
    fields = {}
    for resolution in resolutions:
        fields[resolution] = _run_tg(resolution, viscosity, dt, final_time)[0]
    grid_differences = []
    for low, high in pairwise(resolutions):
        restricted = fields[high][:, ::2, ::2, ::2]
        error = float(
            np.linalg.norm(fields[low] - restricted) / max(np.linalg.norm(restricted), 1e-30)
        )
        grid_differences.append({"resolutions": [low, high], "relative_l2_difference": error})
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

    passed = sum(c["status"] == "PASS" for c in checks)
    failed = len(checks) - passed
    report = {
        "title": "Navier-Stokes Lab Navier–Stokes Lab — Auditoría numérica",
        "generated_utc": datetime.now(UTC).isoformat(),
        "version": "0.2.0",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "configuration": {
            "initial_condition": "Taylor-Green",
            "domain": "[0,2*pi)^3",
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
            "numerical_status": "PASS" if failed == 0 else "FAIL",
            "millennium_prize_readiness": "NOT_ESTABLISHED",
        },
        "checks": checks,
        "grid_comparison": grid_differences,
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
        + ("SUPERADA" if report["summary"]["numerical_status"] == "PASS" else "FALLIDA")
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
            + ("SUPERADA" if item["status"] == "PASS" else "FALLIDA")
            + " | "
            + json.dumps(item["value"], ensure_ascii=False)
            + " | "
            + item["threshold"]
            + " |"
        )
    lines += [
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
    args = parser.parse_args()
    report = run_audit(args.n, args.nu, args.dt, args.final_time, args.output_dir)
    print(json.dumps(report["summary"], indent=2))
    print("Informe Markdown: " + report["artifacts"]["markdown"])
    print("Informe JSON: " + report["artifacts"]["json"])
    if report["summary"]["numerical_status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
