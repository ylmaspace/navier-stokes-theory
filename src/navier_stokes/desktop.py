"""PowerShell-style console research engine for Navier-Stokes Lab.

The executable is intentionally a console application: no GUI, no fake terminal,
and no arbitrary shell-command execution.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .adaptive_search import ALGORITHM_VERSION, candidate_score, propose_candidate
from .audit import run_audit
from .verification import verify_candidate

APP_NAME = "Navier-Stokes Research Engine"
REPORT_ROOT = Path("reports")
RESEARCH_ROOT = REPORT_ROOT / "research"
CHECKPOINT_PATH = RESEARCH_ROOT / "active_checkpoint.json"
DOSSIER_PATH = REPORT_ROOT / "millennium_prize_dossier.md"
PLAN_VERSION = "adaptive-elite-halton-v1"
LEGACY_PLAN_VERSION = "halton-parameter-stream-v1"


def workspace_root() -> Path:
    """Return a writable, stable workspace for both source and packaged runs."""
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        root = base / "Navier-Stokes Lab" / "NavierStokesLab"
    else:
        root = Path(__file__).resolve().parents[2]
    root.mkdir(parents=True, exist_ok=True)
    return root


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def open_report_in_notepad(report_path: Path) -> None:
    """Open a successful candidate report in Windows Notepad."""
    if not report_path.is_file():
        print(f"[AVISO] No se encontró el informe: {report_path}")
        return
    try:
        if os.name == "nt":
            subprocess.Popen(["notepad.exe", str(report_path)])
            print(f"[INFORME DESTACADO] Abierto en el Bloc de notas: {report_path}")
        else:
            print(f"[INFORME DESTACADO] Informe guardado en: {report_path}")
    except OSError as exc:
        print(f"[AVISO] No se pudo abrir el informe automáticamente: {exc}")
        print(f"[INFORME] {report_path}")


def status_in_spanish(status: str) -> str:
    """Translate internal machine states for the human-facing console."""
    return {
        "PASS": "SUPERADA",
        "FAIL": "FALLIDA",
        "NUMERICALLY_REPRODUCIBLE": "REPRODUCIBLE NUMÉRICAMENTE",
        "NUMERICALLY_CONVERGENT": "CONVERGENCIA NUMÉRICA FINITA",
        "NUMERICALLY_CONVERGENT_LEAD": "BENCHMARK FINITO CONVERGENTE",
        "VALIDATED_FINITE_BENCHMARK": "BENCHMARK FINITO VALIDADO",
        "REJECTED": "RECHAZADA",
        "INCONCLUSIVE": "NO CONCLUYENTE",
        "REJECTED_SCREENING": "DESCARTADA EN EL FILTRO",
        "NOT_RUN": "NO EJECUTADA",
        "ERROR": "ERROR",
    }.get(status, status)


def print_banner() -> None:
    print("=" * 62)
    print("  NAVIER-STOKES LAB — LABORATORIO NAVIER–STOKES [v2]")
    print("=" * 62)
    print("[SISTEMA] Motor principal: Fourier pseudoespectral 3D / RK4")
    print("[SISTEMA] Contraste independiente: diferencias finitas 3D / Heun RK2")
    print("[SISTEMA] Modelo: periódico y no forzado (f=0); auditorías TG, ABC y aleatoria solenoidal")
    print("[SISTEMA] Búsqueda adaptativa: élites + exploración Halton reproducible")
    print(f"[CARPETA] Datos e informes: {workspace_root()}")
    print(f"[RECUPERACIÓN] Punto de control: {workspace_root() / CHECKPOINT_PATH}")
    print("[SISTEMA] El progreso se guarda automáticamente y puede recuperarse.")
    print("[AVISO] Los resultados numéricos no constituyen una demostración matemática.")
    print()


def _write_run_summary(
    run_dir: Path, results: list[dict], maximum: int | None, run_id: str
) -> None:
    ordered = sorted(results, key=lambda item: item["index"])
    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "candidate_count": maximum,
        "completed_count": len(ordered),
        "remaining_count": None if maximum is None else max(0, maximum - len(ordered)),
        "interpretation": "Finite numerical checks only; no continuum proof or global optimum.",
        "search_algorithm": ALGORITHM_VERSION,
        "adaptive_proposals": sum(item.get("search", {}).get("strategy") == "ELITE_NEIGHBOUR" for item in ordered),
        "exploration_proposals": sum(item.get("search", {}).get("strategy", "").startswith("HALTON") for item in ordered),
        "results": ordered,
    }
    atomic_json(run_dir / "research_summary.json", payload)
    lines = [
        "# Navier-Stokes — Research sweep",
        "",
        f"- Run ID: {run_id}",
        f"- Generated UTC: {payload['generated_utc']}",
        f"- Completed: {len(ordered)}/{maximum if maximum is not None else 'unbounded'}",
        "- Scope: periodic, unforced Taylor-Green baseline.",
        "- Search: deterministic adaptive elite-neighbour search with 25% Halton exploration.",
        "- Learning ranks outcomes only; scientific acceptance thresholds are unchanged.",
        f"- Candidate budget: {maximum if maximum is not None else 'until stopped'}.",
        "- Status: exploratory numerical evidence only; NOT A CONTINUUM PROOF.",
        "",
        "| Candidate | N | nu | dt | Screening | Audit | Verification | Status |",
        "|---:|---:|---:|---:|---|---|---|---|",
    ]
    for item in ordered:
        lines.append(
            f"| {item['index']} | {item['n']} | {item['nu']} | {item['dt']} | "
            f"{item.get('screening_decision', 'UNKNOWN')} | "
            f"{item.get('initial_audit_status', '—')} | "
            f"{item.get('verification_status', '—')} | {item['status']} |"
        )
    lines += [
        "",
        "## Screening and escalation",
        "",
        (
            "Candidates that fail the first-stage audit are recorded and the engine immediately "
            "continues to the next planned configuration. Only candidates that pass every "
            "screening check are marked PROMISING and sent to the deeper verification battery."
        ),
        "A deeper-test PASS means NUMERICALLY_CONVERGENT_LEAD, not a proof or a solution.",
        "",
        "## Limitations",
        "",
        (
            "The current implementation does not prove any Clay alternative, does not implement "
            "forced cases C/D, and has no rigorous continuum error bounds."
        ),
        "",
    ]
    (run_dir / "research_summary.md").write_text("\n".join(lines), encoding="utf-8")


def generate_millennium_dossier(root: Path | None = None) -> Path:
    """Build a traceable dossier from every recorded experiment and verification."""
    root = root or workspace_root()
    research = root / RESEARCH_ROOT
    run_files = sorted(research.glob("**/research_summary.json")) if research.exists() else []
    destination = root / DOSSIER_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Jorge L?pez Sus?n — Navier-Stokes research evidence dossier",
        "",
        "> STATUS: COMPUTATIONAL RESEARCH DOSSIER — NOT A MATHEMATICAL PROOF.",
        "> NOT READY TO SUBMIT AS A SOLUTION TO THE CLAY MILLENNIUM PROBLEM.",
        "",
        "## Executive result",
        "",
        "This package records finite numerical experiments, screening decisions, detailed",
        "verification checks, configurations, and report locations. It does not claim that",
        "the Millennium Problem has been solved. A numerical lead is not a theorem.",
        "",
        "## Computational scope",
        "",
        "- 3D incompressible Navier-Stokes on a periodic box.",
        "- Primary solver: Fourier pseudo-spectral, rectangular 2/3 dealiasing, RK4.",
        "- Independent reference: centered finite differences, discrete pressure projection, Heun RK2.",
        "- Current baseline: unforced Taylor-Green initial data.",
        "- Finite grids and finite time intervals; no rigorous continuum error bounds.",
        "- A separate finite-difference/Heun reference solver cross-checks selected trajectories; it is not independently certified.",
        "- Forced alternatives C/D are not implemented by this engine.",
        "",
        "## Overall research summary",
        "",
    ]
    total = 0
    promising = 0
    reproducible = 0
    for run_file in run_files:
        try:
            run = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        results = run.get("results", [])
        total += len(results)
        promising += sum(item.get("screening_decision") == "PROMISING" for item in results)
        reproducible += sum(
            item.get("status") == "NUMERICALLY_CONVERGENT_LEAD" for item in results
        )
    lines += [
        f"- Research runs indexed: {len(run_files)}",
        f"- Candidate experiments recorded: {total}",
        f"- Candidates escalated to deeper verification: {promising}",
        f"- Candidates passing the configured numerical verification battery: {reproducible}",
        "- Mathematical solution status: NOT ESTABLISHED.",
        "",
        "## Run-by-run record",
        "",
    ]
    if not run_files:
        lines.append("- No research run summaries were found.")
    for run_file in run_files:
        try:
            run = json.loads(run_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lines += [
            f"### Run {run.get('run_id', run_file.parent.name)}",
            "",
            f"- Generated UTC: {run.get('generated_utc', 'unknown')}",
            (
                f"- Candidates completed: {run.get('completed_count', 0)}/"
                f"{run.get('candidate_count', 0)}"
            ),
            "",
            "| Candidate | N | nu | dt | Screening | Deep verification | Final status |",
            "|---:|---:|---:|---:|---|---|---|",
        ]
        for item in run.get("results", []):
            lines.append(
                f"| {item.get('index', '?')} | {item.get('n', '—')} | "
                f"{item.get('nu', '—')} | {item.get('dt', '—')} | "
                f"{item.get('screening_decision', 'UNKNOWN')} | "
                f"{item.get('verification_status', 'NOT_RUN')} | "
                f"{item.get('status', 'UNKNOWN')} |"
            )
        lines.append("")
        for item in run.get("results", []):
            lines += [
                f"#### Candidate {item.get('index', '?')}",
                "",
                f"- Configuration: N={item.get('n')}, nu={item.get('nu')}, dt={item.get('dt')}",
                f"- Screening: {item.get('screening_decision', 'UNKNOWN')}",
                f"- Final status: {item.get('status', 'UNKNOWN')}",
            ]
            report_dir = item.get("report_dir")
            if report_dir:
                lines.append(f"- Artifact directory: `{report_dir}`")
                audit_path = root / report_dir / "audit_report.json"
                verify_path = root / report_dir / "verification_report.json"
                if audit_path.exists():
                    try:
                        audit = json.loads(audit_path.read_text(encoding="utf-8"))
                        summary = audit.get("summary", {})
                        lines += [
                            (
                                f"- First-stage audit: {summary.get('numerical_status', 'UNKNOWN')} "
                                f"({summary.get('checks_passed', 0)}/{summary.get('checks_total', 0)} checks)."
                            ),
                            "",
                            "| Audit check | Status | Value | Threshold |",
                            "|---|---|---|---|",
                        ]
                        for check in audit.get("checks", []):
                            lines.append(
                                f"| {check.get('name')} | {check.get('status')} | "
                                f"{json.dumps(check.get('value'), ensure_ascii=False)} | "
                                f"{check.get('threshold', '')} |"
                            )
                    except (OSError, json.JSONDecodeError):
                        lines.append("- Audit JSON could not be read.")
                if verify_path.exists():
                    try:
                        verification = json.loads(verify_path.read_text(encoding="utf-8"))
                        summary = verification.get("summary", {})
                        lines += [
                            "",
                            (
                                f"- Deep verification: {verification.get('status', 'UNKNOWN')} "
                                f"({summary.get('checks_passed', 0)}/{summary.get('checks_total', 0)} checks)."
                            ),
                            "",
                            "| Verification check | Status | Value | Threshold |",
                            "|---|---|---|---|",
                        ]
                        for check in verification.get("checks", []):
                            lines.append(
                                f"| {check.get('name')} | {check.get('status')} | "
                                f"{json.dumps(check.get('value'), ensure_ascii=False)} | "
                                f"{check.get('threshold', '')} |"
                            )
                            if check.get("operation"):
                                lines.append(f"  - Operation performed: {check['operation']}")
                        if verification.get("operations"):
                            lines += ["", "**Verification operations:**"]
                            lines.extend(
                                "- " + operation for operation in verification["operations"]
                            )
                        if verification.get("limitations"):
                            lines += ["", "**Limitations:**"]
                            lines.extend("- " + note for note in verification["limitations"])
                    except (OSError, json.JSONDecodeError):
                        lines.append("- Verification JSON could not be read.")
            if item.get("error"):
                lines.append(f"- Recorded error: {item['error']}")
            lines.append("")
    lines += [
        "## How the research engine operates",
        "",
        "1. It uses eight Halton warm-up samples, then ranks prior outcomes and perturbs elite configurations.",
        "   Every fourth sample is reserved for low-discrepancy exploration to reduce premature convergence.",
        "   The ranking score guides sampling only; it never changes scientific acceptance thresholds.",
        "2. It executes the first-stage audit and records every check and threshold.",
        "3. If any screening check fails, the candidate is rejected and the engine advances.",
        "4. If every screening check passes, the candidate is labelled PROMISING and escalated.",
        "5. The deeper battery repeats fresh runs, refines the time step, and cross-checks",
        "   trajectories with a separate centered finite-difference/Heun reference solver.",
        "6. Candidate provenance, failed checks, ranking scores, and search strategy are recorded.",
        "7. All reports are retained as Markdown and JSON for reproducibility and review.",
        "8. The separate proof gate tracks formal obligations and expert-review evidence; it never declares a theorem solved.",
        "",
        "## What would be required for a genuine Millennium solution",
        "",
        "A genuine result must prove one exact official Clay alternative with a gap-free",
        "mathematical argument covering the full continuum problem and all required hypotheses.",
        "Finite computations, parameter searches, plots, and numerical stability tests cannot",
        "establish global regularity or continuum blow-up. Any mathematical claim requires",
        "independent expert scrutiny and the applicable publication and acceptance process.",
        "",
        "## Submission and prize safeguards",
        "",
        "- This software does not decide that the Millennium Problem is solved.",
        "- This software does not submit claims to the Clay Mathematics Institute.",
        "- No prize eligibility or payment is promised.",
        "- This dossier is a research record, not a proof manuscript.",
        "",
        f"_Generated UTC: {datetime.now(UTC).isoformat()}_",
        "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


class ResearchEngine:
    def __init__(self) -> None:
        self.thread: threading.Thread | None = None
        self.pause_event = threading.Event()
        self.pause_event.set()
        self.stop_event = threading.Event()
        self.lock = threading.RLock()
        self.state = "IDLE"
        self.current = "—"
        self.completed = 0
        self.maximum: int | None = 0
        self.started = 0.0
        self.results: list[dict] = []
        self.run_id = ""
        self.run_dir: Path | None = None
        self.mode = ""
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: threading.Thread | None = None

    def active(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def status(self) -> None:
        with self.lock:
            elapsed = max(0.0, time.monotonic() - self.started) if self.started else 0.0
            rate = self.completed / elapsed * 60 if elapsed else 0.0
            print(
                f"[STATUS] {self.state} | Candidato: {self.current} | "
                f"Completadas: {self.completed}/{self.maximum if self.maximum is not None else '∞'} | "
                f"Ritmo: {rate:.2f} investigaciones/min | Tiempo: {elapsed:.1f}s"
            )

    def start_sweep(self, maximum: int | None, resume: bool = True, fresh: bool = False) -> None:
        if self.active():
            print("[BUSY] Ya hay una investigación activa.")
            return
        if maximum is not None and (isinstance(maximum, bool) or maximum < 1):
            print("[ERROR] El presupuesto debe ser positivo o usar --until-stop.")
            return
        root = workspace_root()
        checkpoint = root / CHECKPOINT_PATH
        payload = None
        if resume and not fresh and checkpoint.exists():
            try:
                candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
                if (
                    candidate.get("maximum") == maximum
                    and candidate.get("plan_version") in {PLAN_VERSION, LEGACY_PLAN_VERSION}
                    and candidate.get("state") != "COMPLETED"
                ):
                    payload = candidate
            except (OSError, json.JSONDecodeError):
                print("[WARN] Checkpoint ilegible; se inicia una investigación nueva.")
        if payload:
            self.run_id = payload["run_id"]
            self.results = payload.get("results", [])
            self.run_dir = root / payload["run_dir"]
            if not self.results and self.run_dir.exists():
                for result_file in sorted(self.run_dir.glob("candidate_*/candidate_result.json")):
                    try:
                        self.results.append(json.loads(result_file.read_text(encoding="utf-8")))
                    except (OSError, json.JSONDecodeError):
                        print(f"[WARN] Resultado dañado ignorado: {result_file.name}")
            print(
                f"[RESUME] Checkpoint recuperado: {len(self.results)}/{maximum if maximum is not None else '∞'} candidatos "
                f"completados. Run ID: {self.run_id}"
            )
        else:
            self.run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
            self.results = []
            self.run_dir = root / RESEARCH_ROOT / self.run_id
            self.run_dir.mkdir(parents=True, exist_ok=True)
            print(f"[INIT] Nueva investigación: {self.run_id}")
        self.maximum = maximum
        self.mode = "sweep"
        self.completed = len(self.results)
        self.started = time.monotonic()
        self.stop_event.clear()
        self.pause_event.set()
        self.state = "RUNNING"
        self._save_checkpoint("RUNNING")
        self.thread = threading.Thread(target=self._sweep, daemon=True, name="NavierLabResearch")
        self._start_heartbeat()
        self.thread.start()

    def _save_checkpoint(self, state: str, write_summary: bool = False) -> None:
        if self.run_dir is None:
            return
        payload = {
            "run_id": self.run_id,
            "state": state,
            "maximum": self.maximum,
            "plan_version": PLAN_VERSION,
            "search_algorithm": ALGORITHM_VERSION,
            "run_dir": str(self.run_dir.relative_to(workspace_root())),
            "completed": len(self.results),
            "updated_utc": datetime.now(UTC).isoformat(),
        }
        atomic_json(workspace_root() / CHECKPOINT_PATH, payload)
        if write_summary:
            _write_run_summary(self.run_dir, self.results, self.maximum, self.run_id)

    def _wait_boundary(self) -> bool:
        if self.stop_event.is_set():
            return False
        if not self.pause_event.is_set():
            self.state = "PAUSED"
            self._save_checkpoint("PAUSED", write_summary=True)
            print("[PAUSE] Motor pausado en un límite seguro entre candidatos.")
            while not self.pause_event.wait(0.25):
                if self.stop_event.is_set():
                    return False
            self.state = "RUNNING"
            self._save_checkpoint("RUNNING")
            print("[RESUME] Investigación reanudada.")
        return not self.stop_event.is_set()

    def _sweep(self) -> None:
        assert self.run_dir is not None
        completed_indices = {item["index"] for item in self.results}
        total_label = str(self.maximum) if self.maximum is not None else "sin límite (stop/Ctrl+C)"
        print(
            f"[MOTOR ACTIVO] Motor en marcha | Presupuesto: {total_label} | "
            f"Recuperadas: {len(completed_indices)}"
        )
        index = 1
        while self.maximum is None or index <= self.maximum:
            if index in completed_indices:
                index += 1
                continue
            candidate, search_metadata = propose_candidate(index, self.results)
            n, nu, dt = candidate
            if not self._wait_boundary():
                break
            total_label = self.maximum if self.maximum is not None else "∞"
            self.current = f"{index}/{total_label} | N={n}, nu={nu:.6g}, dt={dt:g}"
            print(f"[SIMULACIÓN] [{index}/{total_label}] {self.current} | Tiempo final: 0.002")
            print(
                f"[APRENDIZAJE] Estrategia: {search_metadata['strategy']} | "
                f"Origen: {search_metadata.get('parent_index') or 'exploración'}"
            )
            output_dir = self.run_dir / f"candidate_{index:03d}"
            try:
                report = run_audit(
                    n=n, viscosity=nu, dt=dt, final_time=0.002, output_dir=output_dir
                )
                audit_status = report["summary"]["numerical_status"]
                verification = None
                screening_decision = "PROMISING" if audit_status == "PASS" else "NOT_PROMISING"
                if screening_decision == "PROMISING":
                    print(
                        f"[FILTRO SUPERADO] Investigación {index}: "
                        f"{report['summary']['checks_passed']}/{report['summary']['checks_total']} "
                        "comprobaciones preliminares superadas."
                    )
                    print(f"[VERIFICACIÓN] Investigación {index}: batería profunda de pruebas...")
                    verification = verify_candidate(
                        n=n,
                        viscosity=nu,
                        dt=dt,
                        final_time=0.002,
                        initial_report=report,
                        output_dir=output_dir,
                    )
                    verification_status = verification["status"]
                    status = (
                        "NUMERICALLY_CONVERGENT_LEAD"
                        if verification_status == "NUMERICALLY_CONVERGENT"
                        else ("REJECTED" if verification_status == "REJECTED" else "INCONCLUSIVE")
                    )
                    print(
                        f"[VERIFICACIÓN {status_in_spanish(verification_status)}] "
                        f"{verification['summary']['checks_passed']}/"
                        f"{verification['summary']['checks_total']} comprobaciones avanzadas."
                    )
                else:
                    verification_status = "NOT_RUN"
                    status = "REJECTED_SCREENING"
                    print(
                        f"[DESCARTADA] Investigación {index}: "
                        "no supera todos los criterios; el motor continúa automáticamente."
                    )
                item = {
                    "index": index,
                    "n": n,
                    "nu": nu,
                    "dt": dt,
                    "screening_decision": screening_decision,
                    "checks_passed": report["summary"]["checks_passed"],
                    "checks_failed": report["summary"]["checks_failed"],
                    "checks_total": report["summary"]["checks_total"],
                    "failed_checks": [check.get("name") for check in report.get("checks", []) if check.get("status") == "FAIL"],
                    "inconclusive_checks": [check.get("name") for check in report.get("checks", []) if check.get("status") == "INCONCLUSIVE"],
                    "search": search_metadata,
                    "initial_audit_status": audit_status,
                    "verification_status": verification_status,
                    "status": status,
                    "report_dir": str(output_dir.relative_to(workspace_root())),
                }
            except Exception as exc:  # noqa: BLE001 - isolate candidate failure and preserve the sweep
                item = {
                    "index": index,
                    "n": n,
                    "nu": nu,
                    "dt": dt,
                    "checks_passed": 0,
                    "checks_failed": 1,
                    "checks_total": 1,
                    "search": search_metadata,
                    "initial_audit_status": "ERROR",
                    "verification_status": "NOT_RUN",
                    "screening_decision": "ERROR",
                    "status": "ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"[ERROR] Investigación {index}: {item['error']}")
            self.results.append(item)
            atomic_json(output_dir / "candidate_result.json", item)
            self.completed = len(self.results)
            self._save_checkpoint("RUNNING")
            print(
                f"[RESULTADO] {index}/{self.maximum if self.maximum is not None else '∞'} | "
                f"Auditoría: {status_in_spanish(item['initial_audit_status'])} | "
                f"Verificación: {status_in_spanish(item['verification_status'])} | "
                f"Score de búsqueda: {candidate_score(item):.3f} | Estado: {status_in_spanish(item['status'])}"
            )
            if item["status"] == "NUMERICALLY_CONVERGENT_LEAD":
                open_report_in_notepad(output_dir / "verification_report.md")
            if self.stop_event.is_set():
                break
            index += 1
        final_state = "STOPPED" if self.stop_event.is_set() else "COMPLETED"
        self.state = final_state
        self._save_checkpoint(final_state, write_summary=True)
        self.current = "—"
        self._heartbeat_stop.set()
        passed = sum(x["status"] == "NUMERICALLY_CONVERGENT_LEAD" for x in self.results)
        print(f"[PUNTO DE CONTROL] Guardado: {workspace_root() / CHECKPOINT_PATH}")
        print(
            f"[SUMMARY] {len(self.results)}/{self.maximum if self.maximum is not None else '∞'} investigaciones procesadas."
        )
        escalated = sum(x.get("screening_decision") == "PROMISING" for x in self.results)
        print(
            f"[SUMMARY] {escalated} investigaciones pasaron el filtro y llegaron a la verificación avanzada."
        )
        print(f"[SUMMARY] {passed} superaron todas las comprobaciones numéricas configuradas.")
        print(
            "[LÍMITE CIENTÍFICO] Un candidato reproducible es evidencia numérica, NO una demostración matemática."
        )

    def _start_heartbeat(self) -> None:
        self._heartbeat_stop.set()
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=1.0)
        self._heartbeat_stop.clear()
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat, daemon=True, name="NavierLabStatistics"
        )
        self._heartbeat_thread.start()

    def _heartbeat(self) -> None:
        while not self._heartbeat_stop.wait(5.0):
            if not self.active():
                return
            with self.lock:
                elapsed = max(0.0, time.monotonic() - self.started)
                count = self.completed
                maximum = self.maximum
                current = self.current
                state = self.state
                rate = count / elapsed * 60.0 if elapsed else 0.0
            print(
                f"[PROGRESO] {rate:.2f} candidatos/min | "
                f"Completados: {count}/{maximum if maximum is not None else '∞'} | "
                f"En curso: {current} | Estado: {state} | "
                f"Tiempo: {elapsed:.0f}s"
            )

    def pause(self) -> None:
        if not self.active():
            print("[CONTROL] No hay una investigación activa.")
            return
        if self.mode != "sweep":
            print("[CONTROL] La pausa por candidato solo está disponible durante un barrido.")
            return
        self.pause_event.clear()
        print("[CONTROL] Pausa solicitada; terminará el candidato en curso.")

    def resume(self) -> None:
        if not self.active():
            print("[CONTROL] No hay una investigación activa.")
            return
        if self.mode != "sweep":
            print("[CONTROL] No hay un barrido pausado.")
            return
        self.pause_event.set()
        print("[CONTROL] Reanudación solicitada.")

    def stop(self) -> None:
        if not self.active():
            print("[CONTROL] No hay una investigación activa.")
            return
        if self.mode == "audit":
            print(
                "[CONTROL] La auditoría actual se deja terminar para conservar un informe íntegro."
            )
            return
        self.stop_event.set()
        self.pause_event.set()
        print("[CONTROL] Parada segura solicitada; se guardará el checkpoint.")

    def start_audit(self, args: argparse.Namespace) -> None:
        if self.active():
            print("[BUSY] Ya hay una investigación activa.")
            return
        self.mode = "audit"
        self.state = "RUNNING"
        self.started = time.monotonic()
        self.maximum = 1
        self.completed = 0
        self.current = "Single audit + verification"
        self.stop_event.clear()
        self.pause_event.set()

        def task() -> None:
            try:
                out = workspace_root() / REPORT_ROOT / "manual_audit"
                report = run_audit(
                    n=args.n,
                    viscosity=args.nu,
                    dt=args.dt,
                    final_time=args.final_time,
                    output_dir=out,
                    initial_condition=args.initial_condition,
                    seed=args.seed,
                )
                print(
                    f"[AUDIT] {report['summary']['numerical_status']} — "
                    f"{report['summary']['checks_passed']}/{report['summary']['checks_total']}"
                )
                if (
                    report["summary"]["numerical_status"] == "PASS"
                    and args.initial_condition == "taylor-green"
                ):
                    print("[VERIFY] Iniciando repetición y refinamiento temporal...")
                    result = verify_candidate(
                        n=args.n,
                        viscosity=args.nu,
                        dt=args.dt,
                        final_time=args.final_time,
                        initial_report=report,
                        output_dir=workspace_root() / REPORT_ROOT / "manual_verification",
                    )
                    print(f"[VERIFY] {result['status']}")
                if (
                    report["summary"]["numerical_status"] == "PASS"
                    and args.initial_condition != "taylor-green"
                ):
                    print(
                        "[VERIFY] La batería profunda heredada solo verifica Taylor-Green; "
                        "esta familia queda registrada sin ascenderla."
                    )
                print(f"[REPORT] {out / 'audit_report.md'}")
                self.completed = 1
                self.state = "COMPLETED"
            except Exception as exc:  # noqa: BLE001 - report task failure without crashing the console
                self.state = "FAILED"
                print(f"[FATAL] {type(exc).__name__}: {exc}")
            finally:
                self._heartbeat_stop.set()

        self.thread = threading.Thread(target=task, daemon=True, name="NavierLabAudit")
        self._start_heartbeat()
        self.thread.start()

    def reports(self) -> None:
        root = workspace_root() / REPORT_ROOT
        files = (
            sorted(root.rglob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
            if root.exists()
            else []
        )
        if not files:
            print("[REPORTS] No hay informes todavía.")
            return
        print(f"[REPORTS] {len(files)} informes Markdown:")
        for path in files[:30]:
            print(f"  {path.relative_to(workspace_root())}")

    def quality(self) -> bool:
        if getattr(sys, "frozen", False):
            print("[SKIP] Ruff/Pytest/Git requieren un checkout del código fuente.")
            return True
        root = Path(__file__).resolve().parents[2]
        checks = [
            ("Ruff", [sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"]),
            ("Pytest", [sys.executable, "-m", "pytest", "-q"]),
            ("Compile", [sys.executable, "-m", "compileall", "-q", "src", "tests", "scripts"]),
        ]
        for label, command in checks:
            print(f"[TEST] {label}...")
            result = subprocess.run(command, cwd=root, check=False)
            print(f"[{'PASS' if result.returncode == 0 else 'FAIL'}] {label}")
            if result.returncode:
                return False
        return True


def help_text() -> None:
    print("""
COMANDOS DEL MOTOR
  NavierLab -init --max 500 [--fresh]    Presupuesto finito de experimentos
  NavierLab -init --until-stop [--fresh] Ejecutar hasta stop/Ctrl+C
  run audit --n 16 --nu 0.01 --dt 0.00025 --final-time 0.002 --initial-condition abc-beltrami
  run quality                            Ejecutar Ruff, Pytest y compilación
  run reality                            Ejecutar REALITY CROSS-CHECK (SciPy/SymPy/mpmath)
  pause | resume | stop                  Controlar investigación activa
  status                                 Mostrar estado y rendimiento
  reports                                Listar informes Markdown
  report dossier                         Generar dossier de investigación
  clear                                  Limpiar consola
  help                                   Mostrar ayuda
  exit                                   Salir (checkpoint conservado)

--max no tiene un límite artificial de 27; la secuencia determinista puede ampliarse.
--until-stop ejecuta la secuencia hasta recibir stop/Ctrl+C (vigila recursos y tiempo).
Los candidatos son configuraciones numéricas, no hipótesis matemáticas ni pruebas.
Si falla el filtro inicial, pasa al siguiente; si lo supera, activa la verificación profunda.
Ctrl+C solicita una parada segura. La pausa se aplica al terminar el investigación actual.
""")


def dispatch(engine: ResearchEngine, command: str) -> bool:
    try:
        parts = shlex.split(command)
    except ValueError as exc:
        print(f"[COMMAND ERROR] {exc}")
        return True
    if not parts:
        return True
    verb = parts[0].lower()
    if verb in {"help", "?"}:
        help_text()
    elif verb == "clear":
        os.system("cls" if os.name == "nt" else "clear")
    elif verb == "status":
        engine.status()
    elif verb == "pause":
        engine.pause()
    elif verb == "resume":
        engine.resume()
    elif verb == "stop":
        engine.stop()
    elif verb == "reports":
        engine.reports()
    elif verb == "report" and len(parts) == 2 and parts[1].lower() == "dossier":
        print(f"[DOSSIER] Generado: {generate_millennium_dossier()}")
    elif verb == "navierlab":
        parser = argparse.ArgumentParser(prog="NavierLab", add_help=False)
        parser.add_argument("-init", action="store_true")
        parser.add_argument("--max", type=int, default=100)
        parser.add_argument("--until-stop", action="store_true")
        parser.add_argument("--fresh", action="store_true")
        try:
            args, unknown = parser.parse_known_args(parts[1:])
            if unknown:
                raise ValueError(f"Opciones desconocidas: {' '.join(unknown)}")
            if not args.init:
                raise ValueError("Sintaxis: NavierLab -init --max 12 [--fresh]")
            if args.max < 1:
                raise ValueError("--max debe ser un entero positivo.")
            if args.until_stop and "--max" in parts:
                raise ValueError("Usa --until-stop o --max, no ambos.")
            budget = None if args.until_stop else args.max
            engine.start_sweep(budget, resume=not args.fresh, fresh=args.fresh)
        except (ValueError, SystemExit) as exc:
            print(f"[COMMAND ERROR] {exc}")
    elif verb == "run" and len(parts) >= 2 and parts[1].lower() == "quality":
        if engine.active():
            print("[BUSY] Hay una investigación activa.")
        elif not engine.quality():
            print("[FAIL] Quality gate falló; no se inicia ningún barrido.")
    elif verb == "run" and len(parts) >= 2 and parts[1].lower() == "reality":
        if engine.active():
            print("[BUSY] Hay una investigación activa.")
        else:
            from .reality_cross_check import run_reality_cross_check
            try:
                result = run_reality_cross_check()
                print(json.dumps(result, indent=2, ensure_ascii=False))
            except (ValueError, RuntimeError, FloatingPointError) as exc:
                print(f"[REALITY CROSS-CHECK ERROR] {type(exc).__name__}: {exc}")
    elif verb == "run" and len(parts) >= 2 and parts[1].lower() == "audit":
        parser = argparse.ArgumentParser(prog="run audit", add_help=False)
        parser.add_argument("--n", type=int, default=8)
        parser.add_argument("--nu", type=float, default=0.01)
        parser.add_argument("--dt", type=float, default=0.0005)
        parser.add_argument("--final-time", type=float, default=0.002)
        parser.add_argument(
            "--initial-condition",
            choices=("taylor-green", "abc-beltrami", "random-solenoidal"),
            default="taylor-green",
        )
        parser.add_argument("--seed", type=int, default=0)
        try:
            args, unknown = parser.parse_known_args(parts[2:])
            if unknown:
                raise ValueError(f"Argumentos desconocidos: {' '.join(unknown)}")
            engine.start_audit(args)
        except (ValueError, SystemExit) as exc:
            print(f"[COMMAND ERROR] {exc}")
    else:
        print(f"[COMMAND ERROR] Comando desconocido: {parts[0]}. Escribe help.")
    return True


def choose_research_count() -> int | None:
    """Ask once for a small finite run or continuous MAX mode."""
    print("¿CUÁNTAS INVESTIGACIONES QUIERES EJECUTAR?")
    print("Elige un número del 1 al 11 o escribe MAX para continuar hasta detener el motor.\n")
    while True:
        try:
            choice = input("Número de investigaciones [1-11 / MAX]: ").strip().upper()
        except (EOFError, KeyboardInterrupt):
            print("\n[INICIO CANCELADO] No se ha iniciado ninguna investigación.")
            return 0
        if choice == "MAX":
            return None
        if choice.isdigit() and 1 <= int(choice) <= 11:
            return int(choice)
        print("[SELECCIÓN NO VÁLIDA] Introduce un número del 1 al 11 o MAX.")


def _handle_control_key(engine: ResearchEngine, key: str) -> bool:
    """Handle a single-key control. Return True when the user requests exit."""
    key = key.strip().lower()
    if key == "p":
        engine.pause()
    elif key == "r":
        engine.resume()
    elif key == "d":
        engine.stop()
    elif key == "e":
        engine.status()
    elif key == "i":
        report_folder = workspace_root() / REPORT_ROOT
        report_folder.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(report_folder))
        else:
            print(f"[INFORMES] {report_folder}")
    elif key == "q":
        if engine.active():
            engine.stop()
        return True
    elif key:
        print(
            "[AYUDA] Teclas: P pausar | R reanudar | D detener | E estado | I informes | Q salir."
        )
    return False


def main() -> None:
    print_banner()
    budget = choose_research_count()
    if budget == 0:
        return

    engine = ResearchEngine()
    engine.start_sweep(budget, resume=True, fresh=False)
    print(
        "\n[CONTROLES] P=pausar | R=reanudar | D=detener | E=estado | I=carpeta de informes | Q=salir"
    )

    if os.name == "nt":
        import msvcrt

        while engine.active():
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in {"\\x00", "\\xe0"}:
                    msvcrt.getwch()
                    continue
                if _handle_control_key(engine, key):
                    break
            time.sleep(0.1)
    else:
        while engine.active():
            try:
                key = input("[CONTROL] P/R/D/E/I/Q: ")
            except (EOFError, KeyboardInterrupt):
                key = "d"
            if _handle_control_key(engine, key):
                break

    if engine.active():
        engine.stop()
    if engine.thread:
        engine.thread.join()
    print("\n[FIN] Sesión finalizada. El progreso y los informes están guardados.")
    print(f"[CARPETA DE INFORMES] {workspace_root() / REPORT_ROOT}")


if __name__ == "__main__":
    main()
