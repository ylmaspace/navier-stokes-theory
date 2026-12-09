"""Conservative finite-run numerical checks; no continuum theorem is certified."""
from __future__ import annotations
import math
from dataclasses import asdict, dataclass
from typing import Iterable
import numpy as np

VALID_STATUSES = {"PASS", "FAIL", "INCONCLUSIVE"}

@dataclass(frozen=True)
class FilterResult:
    name: str
    status: str
    value: object
    criterion: str
    def to_dict(self) -> dict:
        return asdict(self)

def _result(name: str, status: str, value: object, criterion: str) -> FilterResult:
    if status not in VALID_STATUSES:
        raise ValueError(f"invalid filter status: {status}")
    return FilterResult(name, status, value, criterion)

def finite_values(values: object, name: str = "finite_values") -> FilterResult:
    ok = bool(np.all(np.isfinite(np.asarray(values))))
    return _result(name, "PASS" if ok else "FAIL", ok, "all values finite")

def complete_trajectory(completed: int, requested: int) -> FilterResult:
    if isinstance(completed, bool) or isinstance(requested, bool):
        raise TypeError("step counts must be integers")
    if int(completed) != completed or int(requested) != requested or requested < 0:
        raise ValueError("step counts must be non-negative integers")
    ok = completed == requested
    return _result("trajectory_complete", "PASS" if ok else "FAIL",
                   {"completed": int(completed), "requested": int(requested)},
                   "completed equals requested")

def finite_ratio(numerator: float, denominator: float) -> FilterResult:
    a, b = float(numerator), float(denominator)
    if not math.isfinite(a) or not math.isfinite(b):
        return _result("finite_ratio", "FAIL", None, "finite inputs")
    if b == 0:
        return _result("finite_ratio", "INCONCLUSIVE", None, "non-zero denominator")
    ratio = a / b
    return _result("finite_ratio", "PASS" if math.isfinite(ratio) else "FAIL", ratio, "finite ratio")

def temporal_convergence(errors: Iterable[float], expected_order: float = 4.0,
                         refinement: float = 2.0, resolution_floor: float | None = None) -> FilterResult:
    e = np.asarray(tuple(errors), dtype=np.float64)
    if e.shape != (2,):
        raise ValueError("two successive refinement errors are required")
    if not np.all(np.isfinite(e)) or np.any(e < 0):
        return _result("temporal_convergence", "FAIL", e.tolist(), "finite non-negative errors")
    if expected_order <= 0 or refinement <= 1:
        raise ValueError("invalid expected order or refinement factor")
    floor = 100*np.finfo(float).eps if resolution_floor is None else float(resolution_floor)
    if not math.isfinite(floor) or floor < 0:
        raise ValueError("resolution floor must be finite and non-negative")
    if np.any(e <= floor):
        return _result("temporal_convergence", "INCONCLUSIVE", e.tolist(), "errors above numerical floor")
    order = math.log(float(e[0]/e[1]), refinement)
    passed = e[1] < e[0] and expected_order-0.75 <= order <= expected_order+0.75
    return _result("temporal_convergence", "PASS" if passed else "FAIL",
                   {"errors": e.tolist(), "observed_order": order}, f"observed order near {expected_order}")

def observed_order(errors: Iterable[float], refinement: float = 2.0) -> float:
    e = np.asarray(tuple(errors), dtype=np.float64)
    if e.shape != (2,) or not np.all(np.isfinite(e)) or np.any(e <= 0) or refinement <= 1:
        raise ValueError("two positive finite errors and refinement > 1 required")
    return math.log(float(e[0]/e[1]), refinement)

def spatial_convergence(errors: Iterable[float], refinement: float = 2.0,
                        minimum_order: float = 1.0, resolution_floor: float | None = None) -> FilterResult:
    e = np.asarray(tuple(errors), dtype=np.float64)
    if e.shape != (2,):
        raise ValueError("three resolutions (two successive errors) required")
    if not np.all(np.isfinite(e)) or np.any(e < 0):
        return _result("spatial_convergence", "FAIL", e.tolist(), "finite non-negative errors")
    floor = 100*np.finfo(float).eps if resolution_floor is None else float(resolution_floor)
    if np.any(e <= floor):
        return _result("spatial_convergence", "INCONCLUSIVE", e.tolist(), "errors above numerical floor")
    order = observed_order(e, refinement)
    ok = e[1] < e[0] and order >= minimum_order
    return _result("spatial_convergence", "PASS" if ok else "FAIL",
                   {"errors": e.tolist(), "observed_order": order}, f"observed order >= {minimum_order}")

def richardson_extrapolate(coarse: float, fine: float, refinement: float, order: float) -> float:
    vals = tuple(map(float, (coarse, fine, refinement, order)))
    if not all(map(math.isfinite, vals)) or refinement <= 1 or order <= 0:
        raise ValueError("finite inputs, refinement > 1 and order > 0 required")
    return fine + (fine-coarse)/(refinement**order-1)

def energy_balance(delta_energy: float, integrated_dissipation: float,
                   relative_tolerance: float = 1e-5) -> FilterResult:
    a,b,tol = map(float,(delta_energy,integrated_dissipation,relative_tolerance))
    if not all(map(math.isfinite,(a,b,tol))) or tol <= 0:
        return _result("energy_balance","FAIL",[a,b,tol],"finite inputs and positive tolerance")
    residual=a+b
    rel=abs(residual)/max(abs(a),abs(b),np.finfo(float).tiny)
    return _result("energy_balance","PASS" if rel<=tol else "FAIL",
                   {"residual":residual,"relative_residual":rel},f"relative residual <= {tol}")

def divergence_bound(history: Iterable[float], tolerance: float) -> FilterResult:
    a=np.asarray(tuple(history),dtype=np.float64)
    if a.size==0 or not np.all(np.isfinite(a)):
        return _result("divergence_bound","FAIL","empty/non-finite history","finite full trajectory")
    if not math.isfinite(tolerance) or tolerance<=0: raise ValueError("positive finite tolerance required")
    peak=float(np.max(a))
    return _result("divergence_bound","PASS" if peak<=tolerance else "FAIL",peak,f"maximum <= {tolerance}")

def dissipation_identity(dissipation: float, twice_nu_enstrophy: float,
                         tolerance: float=1e-8) -> FilterResult:
    a,b=float(dissipation),float(twice_nu_enstrophy)
    if not all(map(math.isfinite,(a,b))) or min(a,b)<0:
        return _result("dissipation_identity","FAIL",[a,b],"finite non-negative quantities")
    residual=abs(a-b)/max(abs(a),abs(b),np.finfo(float).tiny)
    return _result("dissipation_identity","PASS" if residual<=tolerance else "FAIL",residual,
                   f"relative residual <= {tolerance}")

def cfl_bound(history: Iterable[float], maximum: float) -> FilterResult:
    a=np.asarray(tuple(history),dtype=np.float64)
    if a.size==0 or not np.all(np.isfinite(a)) or np.any(a<0):
        return _result("cfl_bound","FAIL","empty/negative/non-finite history","finite non-negative CFL")
    if not math.isfinite(maximum) or maximum<=0: raise ValueError("positive finite CFL maximum required")
    peak=float(np.max(a))
    return _result("cfl_bound","PASS" if peak<=maximum else "FAIL",peak,f"maximum CFL <= {maximum}")

def nonnegative_dissipation(values: Iterable[float], tolerance: float=0.0) -> FilterResult:
    a=np.asarray(tuple(values),dtype=np.float64)
    if a.size==0 or not np.all(np.isfinite(a)):
        return _result("nonnegative_dissipation","FAIL","empty/non-finite","finite non-negative values")
    ok=bool(np.all(a>=-abs(tolerance)))
    return _result("nonnegative_dissipation","PASS" if ok else "FAIL",float(np.min(a)),
                   f"minimum >= {-abs(tolerance)}")

def aliasing_tail_fraction(spectral_energy: np.ndarray, retained_fraction: float=2/3) -> float:
    e=np.asarray(spectral_energy,dtype=np.float64)
    if e.ndim!=3 or len(set(e.shape))!=1 or not np.all(np.isfinite(e)) or np.any(e<0):
        raise ValueError("finite non-negative cubic spectral-energy array required")
    if not 0<retained_fraction<1: raise ValueError("retained_fraction must lie in (0,1)")
    n=e.shape[0]; modes=np.fft.fftfreq(n)*n
    mx,my,mz=np.meshgrid(modes,modes,modes,indexing="ij")
    cutoff=math.floor((n//2)*retained_fraction)
    tail=(np.abs(mx)>cutoff)|(np.abs(my)>cutoff)|(np.abs(mz)>cutoff)
    total=float(np.sum(e))
    return 0.0 if total==0 else float(np.sum(e[tail])/total)

def nested_grid_difference(coarse: np.ndarray, fine: np.ndarray) -> float:
    a,b=np.asarray(coarse),np.asarray(fine)
    if b.ndim!=a.ndim or any(b.shape[i]!=2*a.shape[i] for i in range(a.ndim)):
        raise ValueError("fine grid must be twice the coarse grid in every dimension")
    restricted=b[tuple(slice(None,None,2) for _ in range(b.ndim))]
    return float(np.linalg.norm(a-restricted)/max(np.linalg.norm(restricted),np.finfo(float).tiny))

def reproducibility_difference(first: np.ndarray, second: np.ndarray,tolerance: float=1e-13) -> FilterResult:
    a,b=np.asarray(first),np.asarray(second)
    if a.shape!=b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return _result("reproducibility","FAIL","shape mismatch/non-finite","equal finite arrays")
    diff=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))
    return _result("reproducibility","PASS" if diff<=tolerance else "FAIL",diff,
                   f"relative difference <= {tolerance}")

def perturbation_response(reference: np.ndarray, perturbed: np.ndarray, perturbation_norm: float) -> FilterResult:
    a,b=np.asarray(reference),np.asarray(perturbed)
    if a.shape!=b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return _result("perturbation_response","FAIL","invalid fields","equal finite fields")
    if not math.isfinite(perturbation_norm) or perturbation_norm<=0:
        return _result("perturbation_response","INCONCLUSIVE",None,"positive input perturbation")
    response=float(np.linalg.norm(b-a)/perturbation_norm)
    return _result("perturbation_response","PASS" if math.isfinite(response) else "FAIL",response,
                   "finite response ratio; not a stability theorem")

def at_least_three_resolutions(values: Iterable[int]) -> FilterResult:
    items=tuple(values)
    ok=(len(items)>=3 and all(isinstance(x,int) and not isinstance(x,bool) and x>0 for x in items)
        and all(y>x for x,y in zip(items,items[1:])))
    return _result("resolution_sequence","PASS" if ok else "FAIL",list(items),
                   "at least three strictly increasing positive integer resolutions")

def aggregate_status(statuses: Iterable[str]) -> str:
    items=tuple(statuses)
    if not items or any(x not in VALID_STATUSES for x in items):
        raise ValueError("non-empty PASS/FAIL/INCONCLUSIVE statuses required")
    if "FAIL" in items: return "REJECTED"
    if "INCONCLUSIVE" in items: return "INCONCLUSIVE"
    return "VALIDATED_FINITE_BENCHMARK"
