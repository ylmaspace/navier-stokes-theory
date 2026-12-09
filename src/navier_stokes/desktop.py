"""PySide6 desktop control center for the YLMA Navier-Stokes research lab."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .audit import run_audit
from .experiment_plan import build_candidate_matrix
from .verification import verify_candidate

APP_NAME = "YLMA Navier-Stokes Lab"
REPORT_ROOT = Path("reports")
RESEARCH_ROOT = REPORT_ROOT / "research"
DOSSIER_PATH = REPORT_ROOT / "millennium_prize_dossier.md"


def repo_root() -> Path:
    """Return the source checkout root, independent of the process working directory."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def workspace_root() -> Path:
    """Use a writable per-user directory for packaged-app reports and experiment data."""
    if getattr(sys, "frozen", False):
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        root = local / "YLMA" / "NavierStokesLab"
    else:
        root = repo_root()
    root.mkdir(parents=True, exist_ok=True)
    return root


def write_sweep_summary(run_dir: Path, results: list[dict]) -> None:
    """Atomically refresh a human- and machine-readable checkpoint for a sweep."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(results, key=lambda item: item.get("index", 0))
    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "candidate_count": len(ordered),
        "completed_count": len(ordered),
        "interpretation": (
            "Finite numerical experiment checks only; no continuum proof or global optimum."
        ),
        "results": ordered,
    }
    json_path = run_dir / "research_summary.json"
    json_tmp = json_path.with_suffix(".json.tmp")
    json_tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    json_tmp.replace(json_path)

    lines = [
        "# YLMA Navier-Stokes — Research sweep", "",
        f"- Generated UTC: {payload['generated_utc']}",
        f"- Completed candidates: {len(ordered)}",
        "- Scope: periodic, unforced Taylor-Green baseline.",
        "- Status: exploratory numerical evidence only; NOT A CONTINUUM PROOF.", "",
        "| Candidate | N | nu | dt | Checks | Status |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for item in ordered:
        lines.append(
            f"| {item.get('index', '?')} | {item.get('n', '—')} | {item.get('nu', '—')} | "
            f"{item.get('dt', '—')} | {item.get('checks_passed', 0)}/"
            f"{item.get('checks_total', 0)} | {item.get('status', 'UNKNOWN')} |"
        )
    lines += [
        "", "## Interpretation", "",
        (
            "The experiment matrix is a reproducible sample of finite configurations. "
            "Pass/fail checks are validation gates, not an optimization objective. "
            "A tie or a PASS does not identify a mathematically optimal parameter set."
        ),
        "",
        "## Limitations",
        "",
        (
            "These runs cannot establish global regularity, uniqueness, or blow-up. "
            "The current solver does not implement forced alternatives C/D and supplies "
            "no rigorous continuum error bounds."
        ),
        "",
    ]
    md_path = run_dir / "research_summary.md"
    md_tmp = md_path.with_suffix(".md.tmp")
    md_tmp.write_text("\n".join(lines), encoding="utf-8")
    md_tmp.replace(md_path)


def generate_millennium_dossier(root: Path | None = None) -> Path:
    """Create an honest evidence index; never label numerical output as a proof."""
    root = root or workspace_root()
    research = root / RESEARCH_ROOT
    runs = []
    if research.exists():
        for path in research.glob("**/research_summary.json"):
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
                runs.append((str(path.relative_to(root)), item.get("generated_utc", "unknown"),
                             item.get("candidate_count", 0)))
            except (OSError, json.JSONDecodeError):
                continue
    destination = root / DOSSIER_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# YLMA Space — Navier-Stokes Millennium Problem evidence dossier", "",
        "> STATUS: NOT A PROOF — NOT READY TO SUBMIT AS A SOLUTION.", "",
        (
            "This is an internal evidence index. It does not claim to solve the Navier-Stokes "
            "Millennium Problem and must not be represented as a proof."
        ),
        "",
        "## 1. Mathematical claim",
        "",
        (
            "No theorem establishing any of the four Clay alternatives is certified by this software. "
            "Any future claim must state its domain, initial data, forcing assumptions, regularity "
            "class, and quantifiers precisely."
        ),
        "",
        "## 2. Current computational scope", "",
        "- 3D incompressible Navier-Stokes on a periodic box.",
        "- Fourier pseudo-spectral spatial discretization with rectangular 2/3 dealiasing.",
        "- Classical explicit RK4 time integration.",
        "- Current baseline: unforced Taylor-Green initial data.",
        "- Finite-resolution numerical audits; no rigorous continuum error bounds.", "",
        "## 3. Research run indexes", "",
    ]
    if runs:
        lines.extend(f"- {p} — {n} candidates; generated {date}." for p, date, n in runs)
    else:
        lines.append("- No parameter-sweep summaries indexed yet.")
    lines += [
        "", "## 4. Required mathematical evidence", "",
        "1. A precise theorem matching one official problem alternative.",
        "2. Complete hypotheses, definitions, and quantifiers.",
        "3. A gap-free proof of every lemma and the main theorem.",
        "4. Independent verification by qualified researchers.",
        "5. A publication and acceptance process consistent with the prize rules.", "",
        "## 5. Automated validation status", "",
        "- Numerical checks can detect implementation errors and test selected examples.",
        "- Numerical checks cannot prove a statement for all admissible initial data.",
        "- Finite-grid growth is not proof of continuum blow-up.",
        "- PASS means only that configured finite numerical checks passed.", "",
        "## 6. Review and submission gate", "",
        (
            "**Automatic submission is disabled.** This dossier is an internal research artifact. "
            "It must not be sent as a claimed solution or prize application. Any future proof requires "
            "independent expert review and compliance with the official prize process. No prize award "
            "or payment is guaranteed."
        ),
        "",
        f"_Generated UTC: {datetime.now(UTC).isoformat()}_", "",
    ]
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


class ResearchWorker(QThread):
    log = Signal(str)
    progress = Signal(int, int)
    candidate = Signal(dict)
    state = Signal(str)

    def __init__(self, mode: str, max_candidates: int = 12, audit_args: dict | None = None):
        super().__init__()
        self.mode = mode
        self.max_candidates = max_candidates
        self.audit_args = audit_args or {}
        self._pause = threading.Event()
        self._pause.set()
        self._stop = threading.Event()
        self.results: list[dict] = []

    def pause(self) -> None:
        self._pause.clear()

    def resume(self) -> None:
        self._pause.set()

    def stop(self) -> None:
        self._stop.set()
        self._pause.set()

    def checkpoint(self) -> bool:
        if not self._pause.is_set():
            self.state.emit("PAUSED")
            while not self._pause.wait(0.2):
                if self._stop.is_set():
                    return False
            self.state.emit("RUNNING")
        return not self._stop.is_set()

    def run_quality(self) -> bool:
        if getattr(sys, "frozen", False):
            self.log.emit(
                "[SKIP] Ruff/Pytest/Git source-tree checks require a source checkout. "
                "Packaged numerical research remains available."
            )
            return True
        commands = [
            ("Ruff", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
            ("Ruff format", [
                sys.executable, "-m", "ruff", "format",
                "src", "tests", "run_desktop.py",
            ]),
            ("Python compile", [
                sys.executable, "-m", "compileall", "-q", "src", "tests", "run_desktop.py",
            ]),
            ("Pytest", [sys.executable, "-m", "pytest", "-v"]),
            ("Git diff check", ["git", "diff", "--check"]),
        ]
        for label, command in commands:
            if not self.checkpoint():
                return False
            self.log.emit(f"> {label}: {' '.join(command)}")
            try:
                proc = subprocess.run(command, cwd=repo_root(), text=True,
                                      capture_output=True, check=False)
                output = (proc.stdout or "") + (proc.stderr or "")
                if output.strip():
                    self.log.emit(output.rstrip())
                self.log.emit(f"[{'PASS' if proc.returncode == 0 else 'FAIL'}] {label}")
                if proc.returncode:
                    self.log.emit("[STOP] Quality gate failed; sweep not started.")
                    return False
            except FileNotFoundError as exc:
                self.log.emit(f"[FAIL] Required quality tool unavailable for {label}: {exc}")
                return False
        return True

    def run_sweep(self) -> None:
        all_candidates = build_candidate_matrix(27)
        candidates = build_candidate_matrix(self.max_candidates)
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        run_dir = workspace_root() / RESEARCH_ROOT / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        self.log.emit(
            f"[INIT] Balanced deterministic sweep: {len(candidates)}/{len(all_candidates)} candidates."
        )
        self.log.emit(
            "[SCOPE] Periodic unforced Taylor-Green only. The sample spans the configured "
            "resolution/viscosity/time-step grid; it does not search for a proof."
        )
        write_sweep_summary(run_dir, self.results)
        for index, (n, nu, dt) in enumerate(candidates, 1):
            if not self.checkpoint():
                self.log.emit("[STOP] Sweep interrupted by user.")
                break
            self.progress.emit(index - 1, len(candidates))
            self.log.emit(f"[RUN {index}/{len(candidates)}] N={n}, nu={nu}, dt={dt}, T=0.002")
            output_dir = run_dir / f"candidate_{index:03d}"
            try:
                report = run_audit(
                    n=n, viscosity=nu, dt=dt, final_time=0.002, output_dir=output_dir
                )
                summary = report["summary"]
                verification = None
                if summary["numerical_status"] == "PASS":
                    self.log.emit(
                        f"[VERIFY] Candidate {index}: repeating from a fresh state and "
                        "checking dt, dt/2, dt/4."
                    )
                    verification = verify_candidate(
                        n=n, viscosity=nu, dt=dt, final_time=0.002,
                        initial_report=report, output_dir=output_dir,
                    )
                    verification_status = verification["status"]
                    candidate_status = (
                        "VERIFIED_NUMERICALLY"
                        if verification_status == "NUMERICALLY_REPRODUCIBLE"
                        else "AUDIT_PASS_VERIFICATION_INCONCLUSIVE"
                    )
                    self.log.emit(
                        f"[VERIFY {verification_status}] "
                        f"{verification['summary']['checks_passed']}/"
                        f"{verification['summary']['checks_total']} deeper checks."
                    )
                else:
                    candidate_status = "AUDIT_FAILED"
                item = {
                    "index": index, "n": n, "nu": nu, "dt": dt,
                    "checks_passed": summary["checks_passed"],
                    "checks_failed": summary["checks_failed"],
                    "checks_total": summary["checks_total"],
                    "initial_audit_status": summary["numerical_status"],
                    "verification_status": verification["status"] if verification else "NOT_RUN",
                    "status": candidate_status,
                    "report_dir": str(output_dir.relative_to(workspace_root())),
                }
            except Exception as exc:  # noqa: BLE001 - isolate a failed candidate and keep the sweep auditable
                item = {
                    "index": index, "n": n, "nu": nu, "dt": dt,
                    "checks_passed": 0, "checks_failed": 1, "checks_total": 1,
                    "status": "ERROR", "error": f"{type(exc).__name__}: {exc}",
                }
            self.results.append(item)
            write_sweep_summary(run_dir, self.results)
            self.candidate.emit(item)
            self.log.emit(
                f"[{item['status']}] {item['checks_passed']}/{item['checks_total']} checks"
            )
            self.progress.emit(index, len(candidates))
        passed = sum(item["status"] == "VERIFIED_NUMERICALLY" for item in self.results)
        not_passed = len(self.results) - passed
        self.log.emit(f"[SUMMARY] {run_dir / 'research_summary.md'}")
        self.log.emit(
            f"[RESULT] {passed} candidate(s) passed the deeper numerical verification; "
            f"{not_passed} failed or remain inconclusive. No proof or optimum is inferred."
        )

    def run_single_audit(self) -> None:
        args = {
            "n": self.audit_args.get("n", 8),
            "viscosity": self.audit_args.get("nu", 0.01),
            "dt": self.audit_args.get("dt", 0.0005),
            "final_time": self.audit_args.get("final_time", 0.002),
            "output_dir": workspace_root() / REPORT_ROOT / "manual_audit",
        }
        report = run_audit(**args)
        self.log.emit(json.dumps(report["summary"], indent=2))
        if report["summary"]["numerical_status"] == "PASS":
            self.log.emit("[VERIFY] Initial audit passed; starting repeatability and time-refinement checks.")
            verification = verify_candidate(
                n=args["n"], viscosity=args["viscosity"], dt=args["dt"],
                final_time=args["final_time"], initial_report=report,
                output_dir=Path(args["output_dir"]).parent / "manual_verification",
            )
            self.log.emit(f"[VERIFY] {verification['status']}")
        self.log.emit(f"[REPORT] {report['artifacts']['markdown']}")

    def run(self) -> None:
        self.state.emit("RUNNING")
        try:
            if self.mode in {"quality", "all"} and not self.run_quality():
                self.state.emit("FAILED")
                return
            if self._stop.is_set():
                self.state.emit("STOPPED")
                return
            if self.mode in {"sweep", "all"}:
                self.run_sweep()
            elif self.mode == "audit":
                self.run_single_audit()
            self.state.emit("STOPPED" if self._stop.is_set() else "COMPLETED")
        except Exception as exc:  # noqa: BLE001 - prevent an uncaught exception escaping the worker thread
            self.log.emit(f"[FATAL] {type(exc).__name__}: {exc}")
            self.state.emit("FAILED")


class LabWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1360, 860)
        self.worker: ResearchWorker | None = None
        workspace_root()
        self.build_ui()
        self.refresh_reports()
        self.append("YLMA NAVIER-STOKES LAB — ready.")
        self.append("Type 'help'. This is the app's own command console, not PowerShell.")

    def build_ui(self) -> None:
        self.setStyleSheet("""
            QMainWindow, QWidget { background:#071016; color:#e8eef2; }
            QTabWidget::pane { border:1px solid #263640; }
            QTabBar::tab { background:#101d25; padding:12px 28px; color:#aab8c0; }
            QTabBar::tab:selected { color:#ffbd24; border-bottom:2px solid #ffbd24; }
            QPlainTextEdit,QLineEdit,QTextBrowser,QListWidget,QTableWidget {
                background:#050b10; color:#d7e3e9; border:1px solid #263640;
            }
            QPushButton { background:#172832; border:1px solid #3b505c; padding:8px 14px; }
            QPushButton:hover { border-color:#ffbd24; }
            QPushButton#primary { background:#8a6200; color:white; font-weight:bold; }
            QProgressBar { border:1px solid #334650; text-align:center; background:#0a151c; }
            QProgressBar::chunk { background:#d99b12; }
            QHeaderView::section { background:#14232c; color:#ffbd24; padding:6px; }
        """)
        tabs = QTabWidget()
        tabs.addTab(self.build_lab_page(), "LAB")
        tabs.addTab(self.build_reports_page(), "REPORTS")
        self.setCentralWidget(tabs)

    def metric(self, label: str, value: str) -> QWidget:
        card = QWidget()
        card.setStyleSheet("background:#101d25; border:1px solid #263640;")
        box = QVBoxLayout(card)
        name = QLabel(label)
        name.setStyleSheet("color:#91a3ad; font-size:10px; border:0;")
        value_label = QLabel(value)
        value_label.setStyleSheet("color:#ffbd24; font-size:19px; font-weight:bold; border:0;")
        box.addWidget(name)
        box.addWidget(value_label)
        card.value_label = value_label
        return card

    def build_lab_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        header = QHBoxLayout()
        title = QLabel("YLMA / NAVIER-STOKES RESEARCH LAB")
        title.setStyleSheet("font-size:20px; font-weight:700; color:#ffbd24;")
        self.state_label = QLabel("IDLE")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(QLabel("ENGINE STATUS"))
        header.addWidget(self.state_label)
        layout.addLayout(header)

        stats = QHBoxLayout()
        self.metric_candidates = self.metric("CANDIDATES", "0")
        self.metric_pass = self.metric("NUMERICAL PASS", "—")
        self.metric_progress = self.metric("PROGRESS", "0%")
        self.metric_proof = self.metric("PROOF STATUS", "NOT PROVEN")
        for card in (self.metric_candidates, self.metric_pass,
                     self.metric_progress, self.metric_proof):
            stats.addWidget(card)
        layout.addLayout(stats)

        controls = QHBoxLayout()
        for label, command, primary in [
            ("START SWEEP", "NavierLab -init --max 12", True),
            ("PAUSE", "pause", False), ("RESUME", "resume", False), ("STOP", "stop", False),
        ]:
            button = QPushButton(label)
            if primary:
                button.setObjectName("primary")
            button.clicked.connect(lambda checked=False, cmd=command: self.dispatch(cmd))
            controls.addWidget(button)
        controls.addStretch(1)
        layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        layout.addWidget(self.progress)
        self.results_table = QTableWidget(0, 6)
        self.results_table.setHorizontalHeaderLabels(["#", "N", "nu", "dt", "CHECKS", "STATUS"])
        self.results_table.horizontalHeader().setStretchLastSection(True)
        self.results_table.setMaximumHeight(190)
        layout.addWidget(self.results_table)

        console_title = QLabel("COMMAND CONSOLE · NavierLab")
        console_title.setStyleSheet("color:#ffbd24; font-weight:bold;")
        layout.addWidget(console_title)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setFont(QFont("Cascadia Mono", 10))
        self.console.setMaximumBlockCount(5000)
        layout.addWidget(self.console, 1)
        row = QHBoxLayout()
        prompt = QLabel("PS YLMA>")
        prompt.setStyleSheet("color:#ffbd24; font-family:Cascadia Mono;")
        self.command = QLineEdit()
        self.command.setPlaceholderText("NavierLab -init --max 12  |  help")
        self.command.returnPressed.connect(self.submit_command)
        execute = QPushButton("EXECUTE")
        execute.clicked.connect(self.submit_command)
        row.addWidget(prompt)
        row.addWidget(self.command, 1)
        row.addWidget(execute)
        layout.addLayout(row)
        return page

    def build_reports_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        heading = QLabel("REPORT ARCHIVE / SCIENTIFIC REVIEW")
        heading.setStyleSheet("font-size:18px; color:#ffbd24; font-weight:bold;")
        layout.addWidget(heading)
        split = QSplitter()
        self.report_list = QListWidget()
        self.report_preview = QTextBrowser()
        self.report_preview.setOpenExternalLinks(False)
        split.addWidget(self.report_list)
        split.addWidget(self.report_preview)
        split.setSizes([320, 900])
        layout.addWidget(split, 1)
        self.report_list.currentTextChanged.connect(self.preview_report)
        footer = QHBoxLayout()
        refresh = QPushButton("REFRESH REPORTS")
        refresh.clicked.connect(self.refresh_reports)
        dossier = QPushButton("GENERATE MILLENNIUM DOSSIER")
        dossier.setObjectName("primary")
        dossier.clicked.connect(self.generate_dossier)
        footer.addWidget(refresh)
        footer.addWidget(dossier)
        footer.addStretch(1)
        layout.addLayout(footer)
        self.dossier_status = QLabel(
            "DOSSIER: evidence index only — no proof certified; no automatic submission."
        )
        self.dossier_status.setStyleSheet("color:#ffbd24; padding:8px;")
        layout.addWidget(self.dossier_status)
        return page

    def append(self, text: str) -> None:
        self.console.appendPlainText(text)

    def submit_command(self) -> None:
        command = self.command.text().strip()
        self.command.clear()
        if command:
            self.append(f"PS YLMA> {command}")
            self.dispatch(command)

    def dispatch(self, command: str) -> None:
        try:
            parts = shlex.split(command)
        except ValueError as exc:
            self.append(f"[COMMAND ERROR] {exc}")
            return
        if not parts:
            return
        words = [x.lower() for x in parts]
        verb = words[0]
        if verb in {"help", "?"}:
            self.append(
                "COMMANDS:\n"
                "  NavierLab -init --max N   deterministic parameter sweep (1..27)\n"
                "  run all                  quality gates + sweep\n"
                "  run quality              Ruff, format, compile, pytest, git diff\n"
                "  run audit --n 16 --nu 0.01 --dt 0.00025 --final-time 0.002\n"
                "  pause | resume | stop | status | reports | report dossier | clear\n"
                "Scores compare finite numerical experiments only; they are not a proof."
            )
            return
        if verb == "clear":
            self.console.clear()
            return
        if verb == "status":
            state = self.worker.mode if self.worker and self.worker.isRunning() else "IDLE"
            self.append(f"Worker={state}; UI={self.state_label.text()}")
            return
        if verb in {"pause", "resume", "stop"}:
            if not self.worker or not self.worker.isRunning():
                self.append("[CONTROL] No active investigation.")
            elif verb == "pause":
                self.worker.pause()
                self.append("[CONTROL] Pause requested; current candidate finishes first.")
            elif verb == "resume":
                self.worker.resume()
                self.append("[CONTROL] Investigation resumed.")
            else:
                self.worker.stop()
                self.append("[CONTROL] Stop requested; current candidate may finish first.")
            return
        if verb == "reports":
            self.refresh_reports()
            self.append(f"[REPORTS] {self.report_list.count()} Markdown reports indexed.")
            return
        if verb == "report" and len(words) > 1 and words[1] == "dossier":
            self.generate_dossier()
            return
        if verb == "navierlab":
            parser = argparse.ArgumentParser(prog="NavierLab", add_help=False)
            parser.add_argument("-init", action="store_true")
            parser.add_argument("--max", type=int, default=12)
            try:
                args, unknown = parser.parse_known_args(parts[1:])
                if unknown:
                    raise ValueError(f"Unknown option(s): {' '.join(unknown)}")
                if not args.init:
                    raise ValueError("Use NavierLab -init [--max 1..27].")
                if not 1 <= args.max <= 27:
                    raise ValueError("--max must be between 1 and 27.")
                self.start_worker("sweep", args.max)
            except (ValueError, SystemExit) as exc:
                self.append(f"[COMMAND ERROR] {exc}")
            return
        if verb == "run" and len(words) > 1:
            if words[1] in {"all", "quality"}:
                self.start_worker(words[1], 12)
                return
            if words[1] == "audit":
                parser = argparse.ArgumentParser(add_help=False)
                parser.add_argument("--n", type=int, default=8)
                parser.add_argument("--nu", type=float, default=0.01)
                parser.add_argument("--dt", type=float, default=0.0005)
                parser.add_argument("--final-time", type=float, default=0.002)
                try:
                    args, unknown = parser.parse_known_args(parts[2:])
                    if unknown:
                        raise ValueError(f"Unknown arguments: {' '.join(unknown)}")
                    self.start_worker("audit", 1, vars(args))
                except (ValueError, SystemExit) as exc:
                    self.append(f"[COMMAND ERROR] {exc}")
                return
        self.append(f"[COMMAND ERROR] Unknown command {parts[0]!r}. Type help.")

    def start_worker(self, mode: str, maximum: int, audit_args: dict | None = None) -> None:
        if self.worker and self.worker.isRunning():
            self.append("[BUSY] An investigation is already running.")
            return
        self.worker = ResearchWorker(mode, maximum, audit_args)
        self.worker.log.connect(self.append)
        self.worker.progress.connect(self.update_progress)
        self.worker.candidate.connect(self.add_candidate)
        self.worker.state.connect(self.set_state)
        self.worker.finished.connect(self.refresh_reports)
        self.metric_candidates.value_label.setText("0")
        self.metric_pass.value_label.setText("—")
        self.results_table.setRowCount(0)
        self.progress.setValue(0)
        self.append(f"[START] {mode.upper()} job launched.")
        self.worker.start()

    def set_state(self, state: str) -> None:
        self.state_label.setText(state)
        color = "#63d7a0" if state == "COMPLETED" else "#ffbd24"
        if state == "FAILED":
            color = "#ff6666"
        self.state_label.setStyleSheet(f"font-weight:bold; color:{color};")
        self.metric_proof.value_label.setText("NOT PROVEN")

    def update_progress(self, current: int, total: int) -> None:
        percent = int(100 * current / max(total, 1))
        self.progress.setValue(percent)
        self.metric_progress.value_label.setText(f"{percent}%")
        self.metric_candidates.value_label.setText(str(current))

    def add_candidate(self, item: dict) -> None:
        row = self.results_table.rowCount()
        self.results_table.insertRow(row)
        values = [
            item.get("index", row + 1), item.get("n", ""), item.get("nu", ""),
            item.get("dt", ""), f"{item.get('checks_passed', 0)}/{item.get('checks_total', 0)}",
            item.get("status", "UNKNOWN"),
        ]
        for col, value in enumerate(values):
            self.results_table.setItem(row, col, QTableWidgetItem(str(value)))
        passes = sum(
            1 for r in range(self.results_table.rowCount())
            if self.results_table.item(r, 5).text() == "VERIFIED_NUMERICALLY"
        )
        self.metric_pass.value_label.setText(str(passes))

    def refresh_reports(self) -> None:
        self.report_list.clear()
        root = workspace_root() / REPORT_ROOT
        if root.exists():
            paths = []
            for path in root.rglob("*.md"):
                try:
                    if path.is_file() and not path.is_symlink():
                        paths.append(path)
                except OSError:
                    continue
            for path in sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True):
                self.report_list.addItem(str(path.relative_to(workspace_root())))

    def preview_report(self, relative_path: str) -> None:
        if not relative_path:
            return
        try:
            root = (workspace_root() / REPORT_ROOT).resolve()
            target = (workspace_root() / relative_path).resolve()
            if root not in target.parents or target.suffix.lower() != ".md":
                raise ValueError("Report path is outside the report archive.")
            self.report_preview.setMarkdown(target.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self.report_preview.setPlainText(f"Could not read report: {exc}")

    def generate_dossier(self) -> None:
        try:
            path = generate_millennium_dossier(workspace_root())
            self.refresh_reports()
            self.dossier_status.setText("DOSSIER GENERATED — NOT A PROOF; not approved for submission.")
            self.append(f"[DOSSIER] Generated evidence index: {path}")
            self.report_preview.setMarkdown(path.read_text(encoding="utf-8"))
        except OSError as exc:
            QMessageBox.critical(self, "Dossier error", str(exc))


    def closeEvent(self, event) -> None:
        if self.worker and self.worker.isRunning():
            answer = QMessageBox.question(
                self,
                "Research is running",
                "Stop the current research job and close the application?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.stop()
            if not self.worker.wait(30000):
                QMessageBox.warning(
                    self,
                    "Research still running",
                    "The current numerical candidate has not finished yet. "
                    "The application will remain open; close it again when the job stops.",
                )
                event.ignore()
                return
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    window = LabWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
