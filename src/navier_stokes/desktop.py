"""PowerShell-style console research engine for YLMA Navier-Stokes Lab.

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

from .audit import run_audit
from .experiment_plan import build_candidate_matrix
from .verification import verify_candidate

APP_NAME = "YLMA Space - Navier-Stokes Research Engine"
REPORT_ROOT = Path("reports")
RESEARCH_ROOT = REPORT_ROOT / "research"
CHECKPOINT_PATH = RESEARCH_ROOT / "active_checkpoint.json"
DOSSIER_PATH = REPORT_ROOT / "millennium_prize_dossier.md"


def workspace_root() -> Path:
    """Return a writable, stable workspace for both source and packaged runs."""
    if getattr(sys, "frozen", False):
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        root = base / "YLMA" / "NavierStokesLab"
    else:
        root = Path(__file__).resolve().parents[2]
    root.mkdir(parents=True, exist_ok=True)
    return root


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def print_banner() -> None:
    print("=" * 62)
    print("  YLMA Space - Navier-Stokes Research Engine [v1]")
    print("=" * 62)
    print(f"[INFO] Motor: Fourier pseudo-spectral 3D / RK4")
    print("[INFO] Modelo actual: periódico, no forzado, Taylor-Green")
    print("[INFO] Verificación automática: repetibilidad + dt/dt2/dt4")
    print(f"[INFO] Carpeta de trabajo: {workspace_root()}")
    print(f"[INFO] Checkpoint: {workspace_root() / CHECKPOINT_PATH}")
    print("[INFO] Ctrl+C solicita parada segura; el progreso se conserva.")
    print("[WARN] Evidencia numérica finita NO equivale a una demostración matemática.")
    print("[READY] Motor inicializado. Escribe 'help' para ver los comandos.")
    print()


def _write_run_summary(run_dir: Path, results: list[dict], maximum: int, run_id: str) -> None:
    ordered = sorted(results, key=lambda item: item["index"])
    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "run_id": run_id,
        "candidate_count": maximum,
        "completed_count": len(ordered),
        "remaining_count": max(0, maximum - len(ordered)),
        "interpretation": "Finite numerical checks only; no continuum proof or global optimum.",
        "results": ordered,
    }
    atomic_json(run_dir / "research_summary.json", payload)
    lines = [
        "# YLMA Navier-Stokes — Research sweep", "",
        f"- Run ID: {run_id}",
        f"- Generated UTC: {payload['generated_utc']}",
        f"- Completed: {len(ordered)}/{maximum}",
        "- Scope: periodic, unforced Taylor-Green baseline.",
        "- Status: exploratory numerical evidence only; NOT A CONTINUUM PROOF.", "",
        "| Candidate | N | nu | dt | Audit | Verification | Status |",
        "|---:|---:|---:|---:|---|---|---|",
    ]
    for item in ordered:
        lines.append(
            f"| {item['index']} | {item['n']} | {item['nu']} | {item['dt']} | "
            f"{item.get('initial_audit_status', '—')} | "
            f"{item.get('verification_status', '—')} | {item['status']} |"
        )
    lines += [
        "", "## Interpretation", "",
        "A candidate is called numerically reproducible only after the configured finite checks. "
        "This is not independent code validation, a rigorous error bound, or a proof.",
        "", "## Limitations", "",
        "The current implementation does not prove any Clay alternative, does not implement "
        "forced cases C/D, and has no rigorous continuum error bounds.", "",
    ]
    (run_dir / "research_summary.md").write_text("\n".join(lines), encoding="utf-8")


def generate_millennium_dossier(root: Path | None = None) -> Path:
    root = root or workspace_root()
    research = root / RESEARCH_ROOT
    runs = []
    if research.exists():
        for path in research.glob("**/research_summary.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                runs.append((str(path.relative_to(root)), data.get("generated_utc", "unknown"),
                             data.get("completed_count", 0)))
            except (OSError, json.JSONDecodeError):
                continue
    destination = root / DOSSIER_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# YLMA Space — Navier-Stokes Millennium Problem evidence dossier", "",
        "> STATUS: NOT A PROOF — NOT READY TO SUBMIT AS A SOLUTION.", "",
        "This is an internal index of computational evidence, not a mathematical proof.",
        "", "## Current computational scope", "",
        "- 3D incompressible Navier-Stokes on a periodic box.",
        "- Fourier pseudo-spectral discretization with 2/3 dealiasing.",
        "- Classical explicit RK4 time integration.",
        "- Unforced Taylor-Green initial data.",
        "- Finite-resolution tests without rigorous continuum error bounds.",
        "", "## Research runs", "",
    ]
    lines.extend(
        f"- {path}: {count} completed candidates; generated {date}."
        for path, date, count in runs
    ) if runs else lines.append("- No completed research runs indexed.")
    lines += [
        "", "## What would be required for a genuine solution", "",
        "1. A precise theorem matching one official problem alternative.",
        "2. Complete hypotheses, definitions, and quantifiers.",
        "3. A gap-free proof of every lemma and the main theorem.",
        "4. Independent expert verification and an appropriate publication process.",
        "", "## Safeguards", "",
        "- A numerical PASS is not a proof of global regularity or blow-up.",
        "- Finite-grid growth is not proof of continuum blow-up.",
        "- Forced alternatives C/D are not implemented by this solver.",
        "- Automatic submission is disabled; no prize eligibility or payment is promised.",
        "", f"_Generated UTC: {datetime.now(UTC).isoformat()}_", "",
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
        self.maximum = 0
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
                f"Completados: {self.completed}/{self.maximum} | "
                f"Ritmo: {rate:.2f} candidatos/min | Tiempo: {elapsed:.1f}s"
            )

    def start_sweep(self, maximum: int, resume: bool = True, fresh: bool = False) -> None:
        if self.active():
            print("[BUSY] Ya hay una investigación activa.")
            return
        root = workspace_root()
        checkpoint = root / CHECKPOINT_PATH
        payload = None
        if resume and not fresh and checkpoint.exists():
            try:
                candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
                if candidate.get("maximum") == maximum and candidate.get("state") != "COMPLETED":
                    payload = candidate
            except (OSError, json.JSONDecodeError):
                print("[WARN] Checkpoint ilegible; se inicia una investigación nueva.")
        if payload:
            self.run_id = payload["run_id"]
            self.results = payload.get("results", [])
            self.run_dir = root / payload["run_dir"]
            print(
                f"[RESUME] Checkpoint recuperado: {len(self.results)}/{maximum} candidatos "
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

    def _save_checkpoint(self, state: str) -> None:
        if self.run_dir is None:
            return
        payload = {
            "run_id": self.run_id,
            "state": state,
            "maximum": self.maximum,
            "run_dir": str(self.run_dir.relative_to(workspace_root())),
            "completed": len(self.results),
            "updated_utc": datetime.now(UTC).isoformat(),
            "results": self.results,
        }
        atomic_json(workspace_root() / CHECKPOINT_PATH, payload)
        _write_run_summary(self.run_dir, self.results, self.maximum, self.run_id)

    def _wait_boundary(self) -> bool:
        if self.stop_event.is_set():
            return False
        if not self.pause_event.is_set():
            self.state = "PAUSED"
            self._save_checkpoint("PAUSED")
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
        candidates = build_candidate_matrix(self.maximum)
        completed_indices = {item["index"] for item in self.results}
        print(
            f"[INFO] Motor en marcha | Plan: {self.maximum} configuraciones | "
            f"Recuperadas: {len(completed_indices)}"
        )
        for index, (n, nu, dt) in enumerate(candidates, 1):
            if index in completed_indices:
                continue
            if not self._wait_boundary():
                break
            self.current = f"{index}/{self.maximum} | N={n}, nu={nu:g}, dt={dt:g}"
            print(f"[SIM] [{index}/{self.maximum}] {self.current} | T=0.002")
            output_dir = self.run_dir / f"candidate_{index:03d}"
            try:
                report = run_audit(
                    n=n, viscosity=nu, dt=dt, final_time=0.002, output_dir=output_dir
                )
                audit_status = report["summary"]["numerical_status"]
                verification = None
                if audit_status == "PASS":
                    print(f"[VERIFY] Candidato {index}: repetibilidad y refinamiento temporal...")
                    verification = verify_candidate(
                        n=n, viscosity=nu, dt=dt, final_time=0.002,
                        initial_report=report, output_dir=output_dir,
                    )
                    verification_status = verification["status"]
                    status = (
                        "NUMERICALLY_REPRODUCIBLE"
                        if verification_status == "NUMERICALLY_REPRODUCIBLE"
                        else "INCONCLUSIVE"
                    )
                    print(
                        f"[VERIFY {verification_status}] "
                        f"{verification['summary']['checks_passed']}/"
                        f"{verification['summary']['checks_total']} pruebas profundas."
                    )
                else:
                    verification_status = "NOT_RUN"
                    status = "AUDIT_FAILED"
                item = {
                    "index": index, "n": n, "nu": nu, "dt": dt,
                    "checks_passed": report["summary"]["checks_passed"],
                    "checks_failed": report["summary"]["checks_failed"],
                    "checks_total": report["summary"]["checks_total"],
                    "initial_audit_status": audit_status,
                    "verification_status": verification_status,
                    "status": status,
                    "report_dir": str(output_dir.relative_to(workspace_root())),
                }
            except Exception as exc:  # isolate candidate failure and preserve the sweep
                item = {
                    "index": index, "n": n, "nu": nu, "dt": dt,
                    "checks_passed": 0, "checks_failed": 1, "checks_total": 1,
                    "initial_audit_status": "ERROR", "verification_status": "NOT_RUN",
                    "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
                }
                print(f"[ERROR] Candidato {index}: {item['error']}")
            self.results.append(item)
            self.completed = len(self.results)
            self._save_checkpoint("RUNNING")
            print(
                f"[RESULT] {index}/{self.maximum} | Audit: {item['initial_audit_status']} | "
                f"Verificación: {item['verification_status']} | Estado: {item['status']}"
            )
            if self.stop_event.is_set():
                break
        final_state = "STOPPED" if self.stop_event.is_set() else "COMPLETED"
        self.state = final_state
        self._save_checkpoint(final_state)
        self.current = "—"
        self._heartbeat_stop.set()
        passed = sum(x["status"] == "NUMERICALLY_REPRODUCIBLE" for x in self.results)
        print(f"[CHECKPOINT] Guardado: {workspace_root() / CHECKPOINT_PATH}")
        print(f"[SUMMARY] {len(self.results)}/{self.maximum} candidatos procesados.")
        print(f"[SUMMARY] {passed} numéricamente reproducibles; el resto falló o es inconcluso.")
        print("[LIMIT] Ningún resultado numérico constituye por sí mismo una prueba del milenio.")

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
                f"[ESTADISTICAS] {rate:.2f} candidatos/min | "
                f"Completados: {count}/{maximum} | "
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
            print("[CONTROL] La auditoría actual se deja terminar para conservar un informe íntegro.")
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
                    n=args.n, viscosity=args.nu, dt=args.dt,
                    final_time=args.final_time, output_dir=out,
                )
                print(f"[AUDIT] {report['summary']['numerical_status']} — "
                      f"{report['summary']['checks_passed']}/{report['summary']['checks_total']}")
                if report["summary"]["numerical_status"] == "PASS":
                    print("[VERIFY] Iniciando repetición y refinamiento temporal...")
                    result = verify_candidate(
                        n=args.n, viscosity=args.nu, dt=args.dt,
                        final_time=args.final_time, initial_report=report,
                        output_dir=workspace_root() / REPORT_ROOT / "manual_verification",
                    )
                    print(f"[VERIFY] {result['status']}")
                print(f"[REPORT] {out / 'audit_report.md'}")
                self.completed = 1
                self.state = "COMPLETED"
            except Exception as exc:
                self.state = "FAILED"
                print(f"[FATAL] {type(exc).__name__}: {exc}")
            finally:
                self._heartbeat_stop.set()
        self.thread = threading.Thread(target=task, daemon=True, name="NavierLabAudit")
        self._start_heartbeat()
        self.thread.start()

    def reports(self) -> None:
        root = workspace_root() / REPORT_ROOT
        files = sorted(root.rglob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True) if root.exists() else []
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
        checks = [
            ("Ruff", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
            ("Pytest", [sys.executable, "-m", "pytest", "-q"]),
            ("Compile", [sys.executable, "-m", "compileall", "-q", "src", "tests"]),
        ]
        for label, command in checks:
            print(f"[TEST] {label}...")
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], check=False)
            print(f"[{'PASS' if result.returncode == 0 else 'FAIL'}] {label}")
            if result.returncode:
                return False
        return True


def help_text() -> None:
    print("""
COMANDOS DEL MOTOR
  NavierLab -init --max 12 [--fresh]    Iniciar/reanudar barrido (1..27 candidatos)
  run audit --n 16 --nu 0.01 --dt 0.00025 --final-time 0.002
  run quality                            Ejecutar Ruff, Pytest y compilación
  pause | resume | stop                  Controlar investigación activa
  status                                 Mostrar estado y rendimiento
  reports                                Listar informes Markdown
  report dossier                         Generar dossier del problema del milenio
  clear                                  Limpiar consola
  help                                   Mostrar ayuda
  exit                                   Salir (checkpoint conservado)

--max es el número de configuraciones de prueba, no resolución ni garantía de solución.
Ctrl+C solicita una parada segura. La pausa se aplica al terminar el candidato actual.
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
        parser.add_argument("--max", type=int, default=12)
        parser.add_argument("--fresh", action="store_true")
        try:
            args, unknown = parser.parse_known_args(parts[1:])
            if unknown:
                raise ValueError(f"Opciones desconocidas: {' '.join(unknown)}")
            if not args.init:
                raise ValueError("Sintaxis: NavierLab -init --max 12 [--fresh]")
            if not 1 <= args.max <= 27:
                raise ValueError("--max debe estar entre 1 y 27.")
            engine.start_sweep(args.max, resume=not args.fresh, fresh=args.fresh)
        except (ValueError, SystemExit) as exc:
            print(f"[COMMAND ERROR] {exc}")
    elif verb == "run" and len(parts) >= 2 and parts[1].lower() == "quality":
        if engine.active():
            print("[BUSY] Hay una investigación activa.")
        elif not engine.quality():
            print("[FAIL] Quality gate falló; no se inicia ningún barrido.")
    elif verb == "run" and len(parts) >= 2 and parts[1].lower() == "audit":
        parser = argparse.ArgumentParser(prog="run audit", add_help=False)
        parser.add_argument("--n", type=int, default=8)
        parser.add_argument("--nu", type=float, default=0.01)
        parser.add_argument("--dt", type=float, default=0.0005)
        parser.add_argument("--final-time", type=float, default=0.002)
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


def main() -> None:
    print_banner()
    engine = ResearchEngine()
    while True:
        try:
            command = input("PS YLMA> ").strip()
        except EOFError:
            command = "exit"
        except KeyboardInterrupt:
            print("\n[CTRL+C] Solicitando parada segura...")
            engine.stop()
            if engine.thread:
                engine.thread.join()
            print("[EXIT] Checkpoint conservado.")
            return
        if command.lower() in {"exit", "quit"}:
            if engine.active():
                engine.stop()
                print("[EXIT] Esperando a que termine el candidato actual...")
                engine.thread.join()
            print("[EXIT] YLMA Navier-Stokes Engine cerrado.")
            return
        dispatch(engine, command)


if __name__ == "__main__":
    main()
