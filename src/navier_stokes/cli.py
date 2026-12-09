"""Command-line runner for reproducible baseline experiments."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .solver import SpectralNavierStokes3D, taylor_green_vortex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a 3D periodic Navier-Stokes experiment.")
    parser.add_argument(
        "--n", type=int, default=16, help="even grid size per dimension (default: 16)"
    )
    parser.add_argument(
        "--nu", type=float, default=0.01, help="kinematic viscosity (default: 0.01)"
    )
    parser.add_argument("--dt", type=float, default=0.001, help="fixed time step (default: 0.001)")
    parser.add_argument(
        "--adaptive-cfl", type=float, default=None, help="enable adaptive dt at this target CFL"
    )
    parser.add_argument("--dt-max", type=float, default=None, help="maximum adaptive time step")
    parser.add_argument(
        "--steps", type=int, default=100, help="number of time steps (default: 100)"
    )
    parser.add_argument("--output", type=Path, default=Path("results/taylor_green.csv"))
    parser.add_argument("--report-every", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.steps < 1 or args.report_every < 1:
        raise SystemExit("--steps and --report-every must be positive")
    if args.dt <= 0.0:
        raise SystemExit("--dt must be positive")
    if args.dt_max is not None and args.dt_max <= 0.0:
        raise SystemExit("--dt-max must be positive")

    solver = SpectralNavierStokes3D(args.n, args.nu)
    solver.set_velocity(taylor_green_vortex(args.n))
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "step",
        "time",
        "kinetic_energy",
        "enstrophy",
        "max_vorticity",
        "divergence_rms",
        "cfl",
        "viscous_dissipation",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        first_dt = (
            solver.suggest_dt(args.adaptive_cfl, dt_max=args.dt_max or args.dt)
            if args.adaptive_cfl is not None
            else args.dt
        )
        initial = solver.diagnostics(0.0, first_dt)
        writer.writerow({"step": 0, **initial.__dict__})
        print(
            f"step=0 t=0 E={initial.kinetic_energy:.8e} "
            f"Z={initial.enstrophy:.8e} div={initial.divergence_rms:.3e}"
        )

        current_time = 0.0
        for step in range(1, args.steps + 1):
            dt_step = (
                solver.suggest_dt(args.adaptive_cfl, dt_max=args.dt_max or args.dt)
                if args.adaptive_cfl is not None
                else args.dt
            )
            solver.step(dt_step)
            current_time += dt_step
            if step % args.report_every == 0 or step == args.steps:
                diag = solver.diagnostics(current_time, dt_step)
                writer.writerow({"step": step, **diag.__dict__})
                print(
                    f"step={step} t={diag.time:.5f} E={diag.kinetic_energy:.8e} "
                    f"Z={diag.enstrophy:.8e} |w|max={diag.max_vorticity:.5e} "
                    f"div={diag.divergence_rms:.3e} CFL={diag.cfl:.3e}"
                )

    print(f"Saved diagnostics to {args.output}")


if __name__ == "__main__":
    main()
