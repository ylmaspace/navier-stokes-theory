from navier_stokes import proof_gate


def test_proof_gate_strips_comments_before_proof_hole_scan():
    source = "-- sorry is only a comment\n/- nested /- axiom -/ comment -/\ntheorem valid : True := by\n  trivial"
    cleaned = proof_gate._strip_lean_comments(source)
    assert proof_gate.FORBIDDEN.search(cleaned) is None


def test_proof_gate_detects_real_proof_hole_token():
    source = "theorem incomplete : True := by\n  sorry"
    assert proof_gate.FORBIDDEN.search(proof_gate._strip_lean_comments(source))


def test_proof_gate_rejects_path_escape(monkeypatch, tmp_path):
    monkeypatch.setattr(proof_gate, "ROOT", tmp_path)
    blockers = []
    assert proof_gate._repo_path("../outside", "test.path", blockers) is None
    assert blockers and "escapes" in blockers[0]


def test_proof_gate_accepts_repository_relative_path(monkeypatch, tmp_path):
    monkeypatch.setattr(proof_gate, "ROOT", tmp_path)
    blockers = []
    result = proof_gate._repo_path("proof/project", "test.path", blockers)
    assert result == tmp_path / "proof" / "project"
    assert not blockers
