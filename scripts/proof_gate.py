"""Conservative readiness gate for the separate formal-proof track.

This tool inventories evidence and runs Lean when a proof project is supplied.
It can never declare a Clay problem solved; final mathematical assessment belongs
to independent experts and the Clay Mathematics Institute.
"""

from __future__ import annotations

import argparse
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


def evaluate(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    blockers: list[str] = []
    claim = manifest.get("claim", {})
    formal = manifest.get("formalization", {})

    if claim.get("clay_case") not in VALID_CASES:
        blockers.append("Select exactly one official Clay alternative: A, B, C, or D.")
    if (
        not isinstance(claim.get("exact_statement"), str)
        or len(claim["exact_statement"].strip()) < 80
    ):
        blockers.append(
            "Record the exact theorem statement, including all hypotheses and quantifiers."
        )

    project_value = formal.get("project_path")
    theorem_value = formal.get("theorem_file")
    theorem_name = formal.get("theorem_declaration")
    project = (ROOT / project_value).resolve() if project_value else None
    theorem_file = (ROOT / theorem_value).resolve() if theorem_value else None
    if not project_value or not project or not project.is_dir():
        blockers.append("Provide a real Lean 4 project directory.")
    if not theorem_value or not theorem_file or not theorem_file.is_file():
        blockers.append("Provide the Lean source file containing the target theorem.")
    if not isinstance(theorem_name, str) or not theorem_name.strip():
        blockers.append("Record the fully qualified Lean theorem declaration.")

    lean_status = "NOT_RUN"
    if theorem_file and theorem_file.is_file():
        source_files = list((project or theorem_file.parent).rglob("*.lean"))
        for source in source_files:
            text = source.read_text(encoding="utf-8")
            if FORBIDDEN.search(text):
                blockers.append(
                    f"Unresolved proof hole or explicit axiom token found in {source.relative_to(ROOT)}."
                )
        if not any(FORBIDDEN.search(source.read_text(encoding="utf-8")) for source in source_files):
            lakefile = project / "lakefile.lean" if project else None
            if lakefile and lakefile.is_file():
                lake = shutil.which("lake")
                if lake:
                    result = subprocess.run(
                        [lake, "build"], cwd=project, capture_output=True, text=True, check=False
                    )
                    lean_status = "PASS" if result.returncode == 0 else "FAIL"
                    if result.returncode:
                        blockers.append("Lean lake build failed; inspect compiler output.")
                else:
                    blockers.append(
                        "Lean 4 lake executable is not installed; kernel build not run."
                    )
            else:
                blockers.append("Lean project is missing lakefile.lean.")
    else:
        blockers.append("No target Lean source was available for kernel checking.")

    obligations = manifest.get("proof_obligations", [])
    open_obligations = [
        item.get("id", "unknown")
        for item in obligations
        if item.get("status") != "CLOSED_WITH_EVIDENCE"
    ]
    if open_obligations:
        blockers.append("Open mathematical proof obligations: " + ", ".join(open_obligations) + ".")

    reviews = manifest.get("independent_reviews", [])
    valid_reviews = [
        item
        for item in reviews
        if item.get("reviewer")
        and item.get("affiliation")
        and item.get("report_path")
        and (ROOT / item["report_path"]).is_file()
    ]
    if len(valid_reviews) < 2:
        blockers.append(
            "At least two independent expert reviews with accessible written reports are missing."
        )

    publication = manifest.get("publication", {})
    if not publication.get("doi") or not publication.get("published_on"):
        blockers.append("Publication metadata (DOI and publication date) is missing.")
    acceptance = manifest.get("general_acceptance", {})
    if acceptance.get("status") != "DOCUMENTED_BY_HUMAN_REVIEW":
        blockers.append("General mathematical acceptance has not been documented by human review.")

    status = (
        "READY_FOR_EXTERNAL_EXPERT_REVIEW"
        if not blockers and lean_status == "PASS"
        else "NOT_ESTABLISHED"
    )
    return {
        "status": status,
        "mathematical_solution": "NOT_DECLARED_BY_SOFTWARE",
        "lean_kernel_build": lean_status,
        "blockers": blockers,
        "valid_independent_review_reports": len(valid_reviews),
        "open_proof_obligations": open_obligations,
        "important": (
            "Even READY_FOR_EXTERNAL_EXPERT_REVIEW is not a proof certification, "
            "Clay acceptance, or prize decision."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the separate formal-proof evidence track.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        report = evaluate(args.manifest.resolve())
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"[PROOF GATE ERROR] {type(exc).__name__}: {exc}")
        return 2
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "READY_FOR_EXTERNAL_EXPERT_REVIEW" else 1


if __name__ == "__main__":
    sys.exit(main())
