"""Conservative readiness gate for the separate formal-proof track."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "proof" / "claim_manifest.json"
VALID_CASES = {"A", "B", "C", "D"}
FORBIDDEN = re.compile(r"\b(sorry|admit|axiom)\b")
DECLARATION = re.compile(r"\b(?:theorem|lemma)\s+([A-Za-z0-9_'.]+)")


def _repo_path(value: object, label: str, blockers: list[str]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        blockers.append(f"{label} must be a non-empty repository-relative path.")
        return None
    path = (ROOT / value).resolve()
    if path != ROOT and ROOT not in path.parents:
        blockers.append(f"{label} escapes the repository root.")
        return None
    return path


def _strip_lean_comments(source: str) -> str:
    out: list[str] = []
    i = depth = 0
    while i < len(source):
        if depth == 0 and source.startswith("--", i):
            end = source.find("\n", i)
            if end < 0:
                break
            out.append("\n")
            i = end + 1
        elif source.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and source.startswith("-/", i):
            depth -= 1
            i += 2
        elif depth:
            if source[i] == "\n":
                out.append("\n")
            i += 1
        else:
            out.append(source[i])
            i += 1
    return "".join(out)


def evaluate(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blockers: list[str] = []
    claim = manifest.get("claim", {})
    formal = manifest.get("formalization", {})
    if claim.get("clay_case") not in VALID_CASES:
        blockers.append("Select exactly one official Clay alternative: A, B, C, or D.")
    statement = claim.get("exact_statement")
    if not isinstance(statement, str) or len(statement.strip()) < 80:
        blockers.append("Record the exact theorem statement, hypotheses and quantifiers.")
        statement = ""
    statement_hash = hashlib.sha256(statement.encode("utf-8")).hexdigest() if statement else None

    project = _repo_path(formal.get("project_path"), "formalization.project_path", blockers)
    theorem_file = _repo_path(formal.get("theorem_file"), "formalization.theorem_file", blockers)
    theorem_name = formal.get("theorem_declaration")
    if not isinstance(theorem_name, str) or not theorem_name.strip():
        blockers.append("Record the fully qualified Lean theorem declaration.")
        theorem_name = ""
    if project and theorem_file and project not in theorem_file.parents:
        blockers.append("The target Lean source must be inside the declared Lean project.")
        theorem_file = None
    if project and not project.is_dir():
        blockers.append("The declared Lean project directory does not exist.")
    if theorem_file and not theorem_file.is_file():
        blockers.append("The declared Lean theorem source file does not exist.")

    sources = []
    if project and project.is_dir():
        sources = [p for p in project.rglob("*.lean") if project in p.resolve().parents]
    theorem_found = False
    if theorem_file and theorem_file.is_file():
        target = theorem_file.read_text(encoding="utf-8")
        declarations = DECLARATION.findall(_strip_lean_comments(target))
        theorem_found = theorem_name.split(".")[-1] in {x.split(".")[-1] for x in declarations}
        if not theorem_found:
            blockers.append("Declared theorem name was not found in the selected Lean source.")
        marker = f"-- YLMA-CLAIM-SHA256: {statement_hash}" if statement_hash else None
        if marker and marker not in target:
            blockers.append("Lean source lacks the claim-statement SHA-256 traceability marker.")

    proof_holes = []
    for source in sources:
        if FORBIDDEN.search(_strip_lean_comments(source.read_text(encoding="utf-8"))):
            proof_holes.append(source.relative_to(ROOT).as_posix())
    if proof_holes:
        blockers.append("Proof-hole/axiom token found in: " + ", ".join(proof_holes))
    lean_status = "NOT_RUN"
    if not proof_holes and theorem_file and theorem_file.is_file() and project and project.is_dir():
        if (project / "lakefile.lean").is_file() or (project / "lakefile.toml").is_file():
            lake = shutil.which("lake")
            if lake:
                result = subprocess.run([lake, "build"], cwd=project, capture_output=True,
                                        text=True, check=False, timeout=300)
                lean_status = "PASS" if result.returncode == 0 else "FAIL"
                if result.returncode:
                    blockers.append("Lean lake build failed.")
            else:
                blockers.append("Lean 4 lake executable is unavailable; kernel build not run.")
        else:
            blockers.append("Lean project is missing lakefile.lean or lakefile.toml.")
    else:
        blockers.append("No complete Lean project and target theorem source were available.")

    obligations = manifest.get("proof_obligations", [])
    if not isinstance(obligations, list):
        blockers.append("proof_obligations must be a JSON array.")
        obligations = []
    open_obligations = [
        item.get("id", "unknown") if isinstance(item, dict) else "invalid-entry"
        for item in obligations
        if not isinstance(item, dict) or item.get("status") != "CLOSED_WITH_EVIDENCE"
    ]
    if open_obligations:
        blockers.append("Open mathematical proof obligations: " + ", ".join(open_obligations) + ".")
    reviews = manifest.get("independent_reviews", [])
    valid_reviews = []
    if isinstance(reviews, list):
        for item in reviews:
            if not isinstance(item, dict):
                continue
            report_path = _repo_path(item.get("report_path"), "review.report_path", blockers)
            if item.get("reviewer") and item.get("affiliation") and report_path and report_path.is_file():
                valid_reviews.append(item)
    else:
        blockers.append("independent_reviews must be a JSON array.")
    if len(valid_reviews) < 2:
        blockers.append("At least two independent expert reviews with written reports are missing.")
    publication = manifest.get("publication", {})
    if not publication.get("doi") or not publication.get("published_on"):
        blockers.append("Publication DOI and date are missing.")
    acceptance = manifest.get("general_acceptance", {})
    if acceptance.get("status") != "DOCUMENTED_BY_HUMAN_REVIEW":
        blockers.append("General mathematical acceptance has not been documented by human review.")

    status = "READY_FOR_EXTERNAL_EXPERT_REVIEW" if not blockers and lean_status == "PASS" else "NOT_ESTABLISHED"
    return {
        "status": status, "mathematical_solution": "NOT_DECLARED_BY_SOFTWARE",
        "claim_statement_sha256": statement_hash, "lean_kernel_build": lean_status,
        "declared_theorem_found": theorem_found, "proof_hole_files": proof_holes,
        "blockers": blockers, "valid_independent_review_reports": len(valid_reviews),
        "open_proof_obligations": open_obligations,
        "important": (
            "The declaration name and hash marker provide traceability only, not semantic proof "
            "that the Lean theorem formalizes the natural-language claim. READY_FOR_EXTERNAL_"
            "EXPERT_REVIEW is not Clay acceptance or a prize decision."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the separate formal-proof evidence track.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        report = evaluate(args.manifest.resolve())
    except (OSError, json.JSONDecodeError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        print(f"[PROOF GATE ERROR] {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "READY_FOR_EXTERNAL_EXPERT_REVIEW" else 1


if __name__ == "__main__":
    sys.exit(main())
