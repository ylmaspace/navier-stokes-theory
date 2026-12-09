import pytest

from navier_stokes.reality_cross_check import run_reality_cross_check


def test_reality_cross_check_compares_independent_analytic_backends():
    pytest.importorskip("scipy")
    pytest.importorskip("sympy")
    pytest.importorskip("mpmath")
    report = run_reality_cross_check(
        n=8, viscosity=0.1, dt=0.001, final_time=0.01
    )
    assert report["summary"]["checks_total"] == 4
    assert report["summary"]["status"] == "PASS"
    assert "not general CFD" in report["interpretation"].lower()
