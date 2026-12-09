"""Independent analytic/ODE cross-check for one finite classical shear-flow benchmark."""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from datetime import UTC, datetime
import numpy as np
from .solver import SpectralNavierStokes3D

def run_reality_cross_check(n: int=16, viscosity: float=0.1, dt: float=1e-3, final_time: float=0.01) -> dict:
    if isinstance(n,bool) or int(n)!=n or n<8 or n%2: raise ValueError("n must be an even integer >= 8")
    if not all(math.isfinite(float(x)) and float(x)>0 for x in (viscosity,dt,final_time)):
        raise ValueError("viscosity, dt and final_time must be finite and positive")
    steps=round(final_time/dt)
    if steps<1 or not math.isclose(steps*dt,final_time,rel_tol=0,abs_tol=1e-12):
        raise ValueError("final_time must be an integer multiple of dt")
    try:
        from scipy.integrate import solve_ivp
        import sympy as sp
        import mpmath as mp
    except ImportError as exc:
        raise RuntimeError("Install with: python -m pip install -e '.[science]'") from exc
    x=np.arange(n,dtype=np.float64)*(2*np.pi/n)
    _,y,_=np.meshgrid(x,x,x,indexing="ij")
    mode=np.sin(y)
    initial=np.stack((mode,np.zeros_like(mode),np.zeros_like(mode)))
    solver=SpectralNavierStokes3D(n,viscosity)
    solver.set_velocity(initial)
    for _ in range(steps):
        solver.step(dt)
        if solver.velocity_hat is None or not np.all(np.isfinite(solver.velocity_hat)):
            raise FloatingPointError("non-finite spectral state")
    ode=solve_ivp(lambda _t,a:-float(viscosity)*a,(0,float(final_time)),[1.0],
                  method="DOP853",rtol=1e-12,atol=1e-14)
    if not ode.success: raise RuntimeError(f"SciPy DOP853 failed: {ode.message}")
    scipy_amp=float(ode.y[0,-1])
    final=solver.velocity()
    spectral_amp=float(np.sum(final[0]*mode)/np.sum(mode*mode))
    mp.mp.dps=60
    mp_amp=mp.exp(-mp.mpf(str(viscosity))*mp.mpf(str(final_time)))
    mp_float=float(mp_amp)
    scipy_error=abs(scipy_amp-mp_float)
    spectral_error=abs(spectral_amp-mp_float)
    t,nu,k=sp.symbols("t nu k",positive=True,real=True)
    amplitude=sp.exp(-nu*k**2*t)
    symbolic_residual=sp.simplify(sp.diff(amplitude,t)+nu*k**2*amplitude)
    symbolic_ok=symbolic_residual==0
    tolerance=max(1e-10,500*np.finfo(float).eps)
    checks=[
        {"name":"SciPy DOP853 integration","status":"PASS" if ode.success else "FAIL","value":bool(ode.success)},
        {"name":"SymPy analytic ODE identity","status":"PASS" if symbolic_ok else "FAIL","value":str(symbolic_residual)},
        {"name":"DOP853 versus 60-digit mpmath","status":"PASS" if scipy_error<=1e-12 else "FAIL","value":scipy_error},
        {"name":"Fourier RK4 versus high-precision reference","status":"PASS" if spectral_error<=tolerance else "FAIL","value":spectral_error,"tolerance":tolerance},
    ]
    optional={"dedalus":"dedalus","fenicsx":"dolfinx","petsc4py":"petsc4py","jax":"jax","qutip_quantum_only":"qutip"}
    detected={name:importlib.util.find_spec(module) is not None for name,module in optional.items()}
    return {
        "generated_utc":datetime.now(UTC).isoformat(),"name":"YLMA REALITY CROSS-CHECK",
        "benchmark":"unforced periodic shear mode with exact exponential decay",
        "configuration":{"n":int(n),"viscosity":float(viscosity),"dt":float(dt),"final_time":float(final_time)},
        "amplitudes":{"spectral_rk4":spectral_amp,"scipy_dop853":scipy_amp,"mpmath_60_digit_reference":mp.nstr(mp_amp,30)},
        "errors":{"scipy_vs_mpmath":scipy_error,"spectral_vs_mpmath":spectral_error},
        "checks":checks,
        "summary":{"checks_passed":sum(c["status"]=="PASS" for c in checks),
                   "checks_failed":sum(c["status"]=="FAIL" for c in checks),"checks_total":len(checks),
                   "status":"PASS" if all(c["status"]=="PASS" for c in checks) else "FAIL"},
        "optional_backends_detected_not_executed":detected,
        "interpretation":"One exact finite classical benchmark only. Not general CFD validation, a quantum Navier-Stokes model, a continuum error bound, or proof of regularity/blow-up."
    }

def main() -> int:
    parser=argparse.ArgumentParser(description="Run YLMA REALITY CROSS-CHECK.")
    parser.add_argument("--n",type=int,default=16)
    parser.add_argument("--nu",type=float,default=0.1)
    parser.add_argument("--dt",type=float,default=0.001)
    parser.add_argument("--final-time",type=float,default=0.01)
    args=parser.parse_args()
    try: report=run_reality_cross_check(args.n,args.nu,args.dt,args.final_time)
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        print(json.dumps({"status":"ERROR","error":str(exc)},indent=2)); return 2
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if report["summary"]["status"]=="PASS" else 1

if __name__=="__main__":
    raise SystemExit(main())
