#!/usr/bin/env python3
"""
Experiment logger for the AAAI MRS evaluation runs.

The CSV deliberately separates the stages that matter for the paper table:

1. Arena / product construction:
   - Kripke/LTS size
   - GPar product size
2. Equilibrium-safe restriction:
   - the measured restricted acceptance graph hat{H}_W / E_sigma,
     read from a machine-readable [MRS_GRAPH] marker when available
3. Witness extraction:
   - selected witness/lasso graph
   - prefix/cycle/lasso lengths
4. Raw audit trail:
   - stdout/stderr for every run are written next to the CSV

The paper-facing protocol is fixed-winner-set and compact-controlled:
   1. Run EVE once per model to discover the selected winner set W.
   2. Rerun EVE, compact enumerative baseline, and MRS with --winner-set W.
   3. Repeat each reported method three times by default and report medians.
   4. Keep standard-product enumeration as a secondary construction ablation.
"""

import atexit
import os
import re
import csv
import threading
import time
import sys
import signal
import shutil
import tempfile
import subprocess
import traceback
from statistics import median
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# ---------- child-process lifecycle ----------
# Solver subprocesses run in their own process groups (so a per-run timeout
# can hard-kill a whole group without touching the logger). The flip side is
# that terminating the logger does NOT propagate to them, so every live child
# is tracked here and killed on SIGINT/SIGTERM/exit.
_ACTIVE_PROCS = set()
_ACTIVE_PROCS_LOCK = threading.Lock()
_SHUTDOWN = threading.Event()


def _register_proc(proc):
    r"""Track a spawned solver process so it can be killed on interrupt."""
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.add(proc)


def _unregister_proc(proc):
    r"""Stop tracking a finished solver process."""
    with _ACTIVE_PROCS_LOCK:
        _ACTIVE_PROCS.discard(proc)


def _kill_proc_group(proc, sig=signal.SIGKILL):
    r"""Kill a solver's whole process group (PGSolver spawns children)."""
    try:
        if proc.poll() is None:
            if hasattr(os, "getpgid"):
                os.killpg(os.getpgid(proc.pid), sig)
            else:
                proc.kill()
    except Exception:
        pass


def _kill_all_children(sig=signal.SIGKILL):
    r"""Kill every tracked solver process, on timeout or interrupt."""
    with _ACTIVE_PROCS_LOCK:
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _kill_proc_group(proc, sig)


atexit.register(_kill_all_children)

HERE = Path(__file__).resolve().parent
EXAMPLES_DIR = Path(
    os.environ.get(
        "YNOT_EXPERIMENT_EXAMPLES_DIR",
        str((HERE / ".." / "e-test").resolve()),
    )
).resolve()
MAIN_PY = (HERE / "main.py").resolve()
# Override with YNOT_EXPERIMENT_CSV if you want a scratch output file.
CSV_OUT = Path(
    os.environ.get(
        "YNOT_EXPERIMENT_CSV",
        str((HERE / ".." / "results" / "paper" / "experiments-mrs-paper-final.csv").resolve()),
    )
).resolve()
RAW_LOG_DIR = Path(
    os.environ.get(
        "YNOT_EXPERIMENT_LOG_DIR",
        str(CSV_OUT.parent / f"{CSV_OUT.stem}-logs"),
    )
).resolve()
WORK_ROOT = Path(
    os.environ.get(
        "YNOT_EXPERIMENT_WORK_ROOT",
        str(RAW_LOG_DIR.parent / f"{RAW_LOG_DIR.name}-workdirs"),
    )
).resolve()
KEEP_WORKDIRS = os.environ.get("YNOT_EXPERIMENT_KEEP_WORKDIRS", "0") == "1"
ECHO_OUTPUT = os.environ.get("YNOT_EXPERIMENT_ECHO_OUTPUT", "0") == "1"
ALLOW_UNFIXED_ON_DISCOVERY_FAILURE = os.environ.get("YNOT_ALLOW_UNFIXED_ON_DISCOVERY_FAILURE", "0") == "1"

def _default_workers():
    r"""Default worker count: one per CPU."""
    try:
        return max(1, os.cpu_count() or 1)
    except Exception:
        return 1

EXPERIMENT_WORKERS = int(os.environ.get("YNOT_EXPERIMENT_WORKERS", "5"))
EXPERIMENT_REPEATS = int(os.environ.get("YNOT_EXPERIMENT_REPEATS", "7"))
PAPER_TABLE_CSV_OUT = Path(
    os.environ.get(
        "YNOT_EXPERIMENT_TABLE_CSV",
        str(CSV_OUT.with_name(f"{CSV_OUT.stem}-paper-table.csv")),
    )
).resolve()

# ---- Strict caps. Override via env if needed. ----
# Wall-clock cap for an experiment in milliseconds; if exceeded, we record -1.
# Default: 600000 ms = 10 minutes.
WALL_CAP_MS = int(os.environ.get("PBLS_WALL_CAP_MS", "600000"))

# Hard timeout for the subprocess in seconds; if exceeded, we kill the process.K
# Default: 600 s = 10 minutes.
DEFAULT_TIMEOUT_SEC = 10 * 60  # 600 seconds
SUBPROC_TIMEOUT_SEC = float(os.environ.get("PBLS_TIMEOUT", str(DEFAULT_TIMEOUT_SEC)))

# ---------- example discovery ----------
def list_example_targets(root: Path):
    r"""Collect the benchmark models to run, by suffix (``, `.rml`, `.srml`)."""
    if not root.exists():
        return []
    items = []
    model_suffixes = {"", ".rml", ".srml"}
    for p in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if p.name.startswith("."):
            continue
        if p.is_file() and p.suffix.lower() in model_suffixes:
            items.append(p)
    return items

# ---------- regex helpers ----------
VERTEX_BLOCK_RE = re.compile(
    r"######## Vertex List ########\s*(.*?)\s*############################################################",
    re.DOTALL | re.MULTILINE,
)
EDGE_BLOCK_RE = re.compile(  # kept in case needed later, but we no longer report edges
    r"######## Edge List ########\s*(.*?)\s*############################################################",
    re.DOTALL | re.MULTILINE,
)
TRANSITION_BLOCK_RE = re.compile(
    r"######## Transition Profile ########\s*(.*?)\s*############################################################",
    re.DOTALL | re.MULTILINE,
)

KRIPKE_STATES_RE = re.compile(r"Kripke states\s+(\d+)")
KRIPKE_EDGES_RE  = re.compile(r"Kripke edges\s+(\d+)")
GPAR_STATES_RE   = re.compile(r"GPar states\s+(\d+)")
GPAR_EDGES_RE    = re.compile(r"GPar edges\s+(\d+)")
SAT_LINE_RE      = re.compile(r">>>\s*(YES|NO),\s*the property", re.IGNORECASE)
VERDICT_RE       = re.compile(r">>>\s*(YES|NO)\b", re.IGNORECASE)

PREFIX_RE        = re.compile(r"^\s*PREFIX:\s*\[([^\]]*)\]\s*$", re.MULTILINE)
CYCLE_RE         = re.compile(r"^\s*CYCLE PATH:\s*\[([^\]]*)\]\s*$", re.MULTILINE)
LASSO_RE         = re.compile(r"^\s*LASSO:\s*\[([^\]]*)\]\s*$", re.MULTILINE)
LASSO_STATES_RE  = re.compile(r"LASSO LENGTH \(states\):\s+(\d+)")
LASSO_EDGES_RE   = re.compile(r"LASSO LENGTH \(edges\):\s+(\d+)")
WINNING_COAL_RE  = re.compile(r"^Winning Coalition\s+\[(.*?)\]\s*$", re.MULTILINE)
LOSING_PLAYERS_RE = re.compile(r"^Losing Players\s+\[(.*?)\]", re.MULTILINE)
MRS_GRAPH_RE      = re.compile(
    r"^\[MRS_GRAPH\]\s+stage=(\S+)\s+states=(\d+)\s+edges=(\d+)(?:\s+(.*))?$",
    re.MULTILINE,
)
FORMULA_TYPE_RE   = re.compile(
    r"^\[FORMULA_TYPE\]\s+goals_gr1=(\d+)\s+spec_gr1=(\d+)\s+setting=(.+?)\s*$",
    re.MULTILINE,
)
INPUT_MODEL_RE    = re.compile(r"^\[INPUT_MODEL\]\s+model=(\S+)\s*$", re.MULTILINE)
GR1_METHOD_RE     = re.compile(r"^\[GR1 Native/([A-Z0-9_]+)\]\s+lasso stats\b", re.MULTILINE)
LEGACY_METHOD_RE  = re.compile(r"^\[(OPT|PBLS|BF|BRUTE|BRUTE_FORCE)(?:\s+([^\]]+))?\]\s+FOUND\b", re.MULTILINE)
DIRECT_METHOD_RE  = re.compile(r"^\[(DIRECT_[A-Z0-9_]+)\]\s+FOUND\b", re.MULTILINE)
METRIC_RE         = re.compile(r"^\[METRIC\]\s+([A-Za-z0-9_]+)=([0-9.]+)\s*$", re.MULTILINE)

def _all_blocks(pattern: re.Pattern, text: str):
    r"""All matches of a stdout marker pattern."""
    return list(pattern.finditer(text))

def _first_block(pattern: re.Pattern, text: str):
    r"""First match of a stdout marker pattern, or None."""
    m = pattern.search(text)
    return m.group(1) if m else None

def _last_block(pattern: re.Pattern, text: str):
    r"""Last match of a stdout marker pattern, or None.

    Markers are emitted once per winner set tried, so for the reported run it
    is the final occurrence that describes the witness actually returned.
    """
    matches = _all_blocks(pattern, text)
    return matches[-1].group(1) if matches else None

def _parse_int_list(s: str):
    r"""Parse a comma-separated integer list from a marker."""
    s = s.strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def _csv_int(value):
    r"""Coerce a value to int for the CSV, or "" when absent or malformed."""
    try:
        if value is None or value == "":
            return ""
        value = int(value)
        return value
    except Exception:
        return ""

def _safe_delta(a, b):
    r"""Difference of two counts, or "" when either is missing."""
    a = _csv_int(a)
    b = _csv_int(b)
    if a == "" or b == "" or a < 0 or b < 0:
        return ""
    return a - b

def _safe_ratio_pct(part, whole):
    r"""Percentage reduction, or "" when undefined."""
    part = _csv_int(part)
    whole = _csv_int(whole)
    if part == "" or whole == "" or part < 0 or whole <= 0:
        return ""
    return round((100.0 * part) / whole, 2)

def _pair_str(a, b):
    r"""Format an x/y graph-size cell (states/transitions)."""
    a = _csv_int(a)
    b = _csv_int(b)
    if a == "" or b == "" or a < 0 or b < 0:
        return ""
    return f"{a}/{b}"

def _time_seconds(ms):
    r"""Milliseconds to seconds, rounded, as reported in the tables."""
    ms = _csv_int(ms)
    if ms == "" or ms < 0:
        return ""
    return round(ms / 1000.0, 3)

def _count_csv_items(inner: str):
    r"""Count comma-separated items in a marker payload."""
    inner = (inner or "").strip()
    if not inner:
        return 0
    return len([x for x in inner.split(",") if x.strip()])

def _split_winner_names(inner: str):
    r"""Split a winner-set marker into player names."""
    inner = (inner or "").strip()
    if not inner:
        return []
    names = []
    for token in inner.split(","):
        token = token.strip().strip("'\"")
        if token:
            names.append(token)
    return names

def winner_token_from_meta(meta):
    """Return a CLI-ready --winner-set token, preferring numeric indices."""
    idx = str(meta.get("winner_set_indices", "") or "").strip()
    if idx:
        return idx
    names = _split_winner_names(meta.get("winning_coalition", ""))
    if names:
        return ",".join(names)
    return ""

def append_winner_flag(flag_set, winner_set):
    r"""Add `--winner-set W` to a flag set, fixing W for the run."""
    out = dict(flag_set)
    flags = list(out.get("flags", []))
    if winner_set:
        flags.extend(["--winner-set", winner_set])
    out["flags"] = flags
    out["flags_string"] = " ".join(flags)
    out["fixed_winner_set"] = winner_set or ""
    return out

def _run_is_success(row):
    r"""True when a run finished without timing out or erroring."""
    return row.get("run_status") == "ok" and _csv_int(row.get("time_ms", -1)) != "" and _csv_int(row.get("time_ms", -1)) >= 0

# ---------- parsing meta ----------
def parse_meta(stdout: str):
    # Kripke stats
    r"""Extract every measurement from one run's stdout.

    Reads the arena, product, hat{H}_W and witness-graph sizes, the winner
    set, the lasso, and the phase timings from the markers the solver prints
    ([MRS_GRAPH], [METRIC], [FORMULA_TYPE], ...). This is where a raw run
    becomes a table row.
    """
    m_states = KRIPKE_STATES_RE.search(stdout)
    m_edges  = KRIPKE_EDGES_RE.search(stdout)
    kripke_states = int(m_states.group(1)) if m_states else -1
    kripke_edges  = int(m_edges.group(1)) if m_edges else -1
    m_gpar_states = GPAR_STATES_RE.search(stdout)
    m_gpar_edges  = GPAR_EDGES_RE.search(stdout)
    gpar_states = int(m_gpar_states.group(1)) if m_gpar_states else -1
    gpar_edges  = int(m_gpar_edges.group(1)) if m_gpar_edges else -1

    # YES/NO for property queries. Keep the last generic verdict as well,
    # because timeout/failure summaries can contain intermediate lines.
    m_sat = SAT_LINE_RE.search(stdout)
    satisfied = None
    if m_sat:
        satisfied = 1 if m_sat.group(1).upper() == "YES" else 0
    m_verdict = None
    for m in VERDICT_RE.finditer(stdout):
        m_verdict = m
    verdict = m_verdict.group(1).upper() if m_verdict else ""

    # PREFIX / CYCLE PATH / LASSO — take LAST occurrences
    pref_m = cyc_m = las_m = None
    for m in PREFIX_RE.finditer(stdout): pref_m = m
    for m in CYCLE_RE.finditer(stdout):  cyc_m  = m
    for m in LASSO_RE.finditer(stdout):  las_m  = m

    prefix_len = loop_len = lasso_total = -1
    if pref_m:
        # PREFIX prints the states up to and including the loop entry;
        # its edge count (the paper's |mu|) is one less.
        prefix_len = max(0, len(_parse_int_list(pref_m.group(1))) - 1)
    if cyc_m:
        # CYCLE PATH prints the loop without repeating the entry state,
        # so its length is already the loop's edge count |nu|.
        cyc_nodes = _parse_int_list(cyc_m.group(1))
        loop_len = len(cyc_nodes)
    if las_m:
        lasso_total = len(_parse_int_list(las_m.group(1)))

    # Prefer explicit printer lengths if available. They are edge-aware and
    # robust to future formatting changes in PREFIX / CYCLE PATH.
    lasso_states_reported = -1
    lasso_edges_reported = -1
    m_lasso_states = None
    for m in LASSO_STATES_RE.finditer(stdout):
        m_lasso_states = m
    if m_lasso_states:
        lasso_states_reported = int(m_lasso_states.group(1))
        lasso_total = lasso_states_reported

    m_lasso_edges = None
    for m in LASSO_EDGES_RE.finditer(stdout):
        m_lasso_edges = m
    if m_lasso_edges:
        lasso_edges_reported = int(m_lasso_edges.group(1))
    elif lasso_total >= 0:
        lasso_edges_reported = max(0, lasso_total - 1)

    coalition_size = -1
    winning_coalition = ""
    m_coal = WINNING_COAL_RE.search(stdout)
    if m_coal:
        winning_coalition = m_coal.group(1).strip()
        coalition_size = _count_csv_items(winning_coalition)

    losing_players = -1
    losing_players_list = ""
    m_losers = LOSING_PLAYERS_RE.search(stdout)
    if m_losers:
        losing_players_list = m_losers.group(1).strip()
        losing_players = _count_csv_items(losing_players_list)

    formula_setting = ""
    goals_gr1 = ""
    spec_gr1 = ""
    m_formula = FORMULA_TYPE_RE.search(stdout)
    if m_formula:
        goals_gr1 = int(m_formula.group(1))
        spec_gr1 = int(m_formula.group(2))
        formula_setting = m_formula.group(3).strip()

    input_model = ""
    m_model = INPUT_MODEL_RE.search(stdout)
    if m_model:
        input_model = m_model.group(1).strip()

    actual_lasso_method = ""
    for m in GR1_METHOD_RE.finditer(stdout):
        actual_lasso_method = m.group(1).strip()
    for m in DIRECT_METHOD_RE.finditer(stdout):
        actual_lasso_method = m.group(1).strip()
    for m in LEGACY_METHOD_RE.finditer(stdout):
        actual_lasso_method = " ".join(x for x in m.groups() if x).strip()

    backend_fallback_detected = int("Falling back" in stdout or "falling back" in stdout)
    printed_vertex_blocks = len(_all_blocks(VERTEX_BLOCK_RE, stdout))
    printed_transition_blocks = len(_all_blocks(TRANSITION_BLOCK_RE, stdout))
    winner_set_indices = ""
    graph_matches = list(MRS_GRAPH_RE.finditer(stdout))
    if graph_matches:
        extra = graph_matches[-1].group(4) or ""
        m_winners = re.search(r"\bwinners=([^\s]+)", extra)
        if m_winners:
            winner_set_indices = m_winners.group(1).strip()

    metrics = {}
    for m in METRIC_RE.finditer(stdout):
        try:
            metrics[m.group(1)] = float(m.group(2))
        except Exception:
            pass

    return {
        "kripke_states": kripke_states,
        "kripke_edges": kripke_edges,
        "gpar_states": gpar_states,
        "gpar_edges": gpar_edges,
        "satisfied": satisfied,
        "verdict": verdict,
        "formula_setting": formula_setting,
        "goals_gr1": goals_gr1,
        "spec_gr1": spec_gr1,
        "input_model": input_model,
        "actual_lasso_method": actual_lasso_method,
        "backend_fallback_detected": backend_fallback_detected,
        "printed_vertex_blocks": printed_vertex_blocks,
        "printed_transition_blocks": printed_transition_blocks,
        "winning_coalition": winning_coalition,
        "winner_set_indices": winner_set_indices,
        "winning_coalition_size": coalition_size,
        "losing_players_list": losing_players_list,
        "losing_players": losing_players,
        "prefix_len": prefix_len,
        "loop_len": loop_len,
        "lasso_total": lasso_total,
        "lasso_states": lasso_states_reported,
        "lasso_edges": lasso_edges_reported,
        "parser_ms": metrics.get("parser_ms", ""),
        "gpar_build_ms": metrics.get("gpar_build_ms", ""),
        "pgsolver_ms": metrics.get("pgsolver_ms", ""),
        "solve_stage_ms": metrics.get("solve_stage_ms", ""),
        "solver_total_ms": metrics.get("total_ms", ""),
    }

# ---------- graph-stage counts ----------
def parse_hatH_counts(stdout: str):
    """
    Prefer the machine-readable [MRS_GRAPH] marker. Fall back to the FIRST
    printed automaton block for older logs.

    In the CRS driver this is the accepted/restricted witness graph printed
    before the selected lasso. We use it as the measured hat{H}_W/E_sigma
    stage for the experiment table.
    """
    graph_matches = list(MRS_GRAPH_RE.finditer(stdout))
    if graph_matches:
        m = graph_matches[-1]
        return int(m.group(2)), int(m.group(3)), "mrs_graph_marker"

    v_first = _first_block(VERTEX_BLOCK_RE, stdout)
    t_first = _first_block(TRANSITION_BLOCK_RE, stdout)

    if v_first is not None:
        orig_states = len(set(int(x) for x in re.findall(r"state:\s*(\d+)\b", v_first)))
    else:
        orig_states = -1

    if t_first is not None:
        orig_transitions = len(
            re.findall(r"^\s*\d+\s*--\(\s*.*?\s*\)-->\s*\d+\s*$", t_first, flags=re.MULTILINE)
        )
    else:
        orig_transitions = -1

    return orig_states, orig_transitions, "printed_first_block"

def parse_selected_witness_counts(stdout: str):
    """From the LAST printed automaton blocks (selected witness/lasso graph)."""
    v_last = _last_block(VERTEX_BLOCK_RE, stdout)
    t_last = _last_block(TRANSITION_BLOCK_RE, stdout)

    if v_last is not None:
        minimal_states = len(set(int(x) for x in re.findall(r"state:\s*(\d+)\b", v_last)))
    else:
        minimal_states = -1

    if t_last is not None:
        minimal_transitions = len(
            re.findall(r"^\s*\d+\s*--\(\s*.*?\s*\)-->\s*\d+\s*$", t_last, flags=re.MULTILINE)
        )
    else:
        minimal_transitions = -1

    return minimal_states, minimal_transitions

# ---------- runner with hard 10-minute kill ----------
def _link_or_copy(src: Path, dst: Path):
    r"""Symlink a dependency into a worker's sandbox, copying if links fail."""
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src, dst, target_is_directory=src.is_dir())
    except Exception:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

def _prepare_run_cwd(run_id: str):
    """
    Build an isolated cwd that looks enough like eve-py/src for legacy
    relative paths, without sharing flag files, list_lasso.txt, arg/eve.txt,
    or ../temp/ttpg_* across parallel workers.
    """
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix=f"{_safe_filename_part(run_id)}__", dir=str(WORK_ROOT))).resolve()
    run_src = parent / "src"
    run_src.mkdir(parents=True, exist_ok=True)
    (run_src / "arg").mkdir(parents=True, exist_ok=True)
    (parent / "temp").mkdir(parents=True, exist_ok=True)

    # Legacy subprocess calls use paths such as ../ltl2ba/ltl2ba and
    # ../pgsolver/bin/pgsolver relative to cwd.
    _link_or_copy((HERE / ".." / "ltl2ba").resolve(), parent / "ltl2ba")
    _link_or_copy((HERE / ".." / "pgsolver").resolve(), parent / "pgsolver")
    return parent, run_src

def run_pbls(example_path: Path, problem, flags, run_id=None):
    """
    Run: python main.py <problem> <example> <flags>
    Feed 'n\\n n\\n' to skip explanation prompts. Hard kill on timeout
    (default 10 minutes).
    """
    run_id = run_id or f"{Path(example_path).stem}_{'_'.join(flags) or 'eve'}"
    if _SHUTDOWN.is_set():
        return -1, "cancelled", "", {}, (-1, -1, "unavailable"), (-1, -1), "", ""
    run_parent = None
    run_cwd = HERE
    cmd = [sys.executable, str(MAIN_PY), problem, str(example_path), *flags]
    t0 = time.time()
    child_env = {
        **os.environ,
        "YNOT_LOG_GPAR_COUNTS": "1",
        "YNOT_LOG_MRS_GRAPH_COUNTS": "1",
        "YNOT_LOG_PHASES": "1",
        "YNOT_LOG_REDUCTIONS": "1",
        "PYTHONPATH": os.pathsep.join(
            x for x in [
                str(HERE),
                str((HERE / ".." / "..").resolve()),
                os.environ.get("PYTHONPATH", ""),
            ] if x
        ),
    }

    proc = None
    try:
        run_parent, run_cwd = _prepare_run_cwd(run_id)
        proc = subprocess.Popen(
            cmd,
            cwd=str(run_cwd),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=child_env,
            preexec_fn=os.setsid if hasattr(os, "setsid") else None,  # POSIX process group
        )
        _register_proc(proc)
        try:
            stdout, stderr = proc.communicate(input="n\nn\n", timeout=SUBPROC_TIMEOUT_SEC)
            wall_ms = int(round((time.time() - t0) * 1000))
        except subprocess.TimeoutExpired:
            # Hard kill the whole group on timeout
            try:
                if hasattr(os, "getpgid"):
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                else:
                    proc.kill()
            finally:
                stdout, stderr = proc.communicate()
            # Mark timeout with -1s and return whatever output we captured.
            return -1, "timeout", "", {}, (-1, -1, "unavailable"), (-1, -1), stdout or "", stderr or ""

        # Enforce wall cap in ms (also defaults to 10 minutes)
        if wall_ms > WALL_CAP_MS:
            return -1, "wall_cap", proc.returncode, {}, (-1, -1, "unavailable"), (-1, -1), stdout, stderr

        meta = parse_meta(stdout)
        orig_states, orig_transitions, hatH_source = parse_hatH_counts(stdout)
        min_states, min_transitions = parse_selected_witness_counts(stdout)
        run_status = "ok" if proc.returncode == 0 else "nonzero_exit"

        return (
            wall_ms,
            run_status,
            proc.returncode,
            meta,
            (orig_states, orig_transitions, hatH_source),
            (min_states, min_transitions),
            stdout,
            stderr,
        )

    except Exception as e:
        tb = traceback.format_exc()
        return -1, "launcher_error", "", {}, (-1, -1, "unavailable"), (-1, -1), "", f"[launcher error] {e}\n{tb}"
    finally:
        if proc is not None:
            # Never leave a live solver behind, whatever path exited above.
            _kill_proc_group(proc)
            _unregister_proc(proc)
        if run_parent is not None and not KEEP_WORKDIRS:
            shutil.rmtree(run_parent, ignore_errors=True)

def _safe_filename_part(text):
    r"""Sanitise a string for use in a log file name."""
    text = str(text or "")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "run"

def write_run_logs(game, method_label, stdout, stderr):
    r"""Persist one run's stdout and stderr for auditing."""
    RAW_LOG_DIR.mkdir(parents=True, exist_ok=True)
    game_part = _safe_filename_part(Path(game).stem)
    method_part = _safe_filename_part(method_label)
    stdout_path = RAW_LOG_DIR / f"{game_part}__{method_part}.stdout.txt"
    stderr_path = RAW_LOG_DIR / f"{game_part}__{method_part}.stderr.txt"
    stdout_path.write_text(stdout or "", encoding="utf-8")
    stderr_path.write_text(stderr or "", encoding="utf-8")
    return stdout_path, stderr_path

def construction_mode(tight_flag, small_flag):
    r"""Name the automaton construction implied by the `-t` / `-m` flags."""
    if tight_flag and small_flag:
        return "tight+spot-small"
    if tight_flag:
        return "tight"
    if small_flag:
        return "spot-small"
    return "ltl2ba"

def method_label_for(construction, backend):
    r"""Label a run by construction and lasso backend, as used in the tables."""
    if construction == "ltl2ba" and backend["name"] == "legacy_eve":
        return "eve"
    parts = []
    if construction == "tight":
        parts.append("tight")
    elif construction == "spot-small":
        parts.append("minimal")
    elif construction == "tight+spot-small":
        parts.extend(["tight", "minimal"])
    parts.append(backend["name"])
    return "+".join(parts)

def build_flag_sets():
    r"""The set of runs compared for every benchmark.

    EVE's non-optimising extractor, the compact exact-enumeration baseline,
    MRS, and the standard-product enumeration ablation -- all on the same
    EVE-selected winner set, so the comparison isolates the search procedure
    from the construction.
    """
    runs = [
        {
            "method_label": "eve",
            "paper_column": "EVE",
            "run_role": "fixed_w_eve",
            "problem": "s",
            "flags": [],
            "construction_mode": "ltl2ba",
            "search_backend": "legacy_eve",
            "search_claim": "fixed_w_arbitrary_eve_witness",
            "exact_lasso_search": 0,
            "baseline_bruteforce": 0,
            "uses_tight": 0,
            "uses_spot_small": 0,
            "construction_reduction_enabled": 0,
            "full_mrs_mode": 0,
            "paper_mrs_mode": 0,
            "secure_edge_restriction_expected": 0,
            "same_ltl2ba_search_ablation": 1,
            "paper_table_runtime_column": "EVE",
            "paper_table_graph_column": "Std.",
            "paper_table_witness_column": "EVE",
        },
        {
            "method_label": "baseline",
            "paper_column": "Baseline",
            "run_role": "fixed_w_compact_bruteforce",
            "problem": "s",
            "flags": ["-t", "-m", "-b"],
            "construction_mode": "tight+spot-small",
            "search_backend": "brute_force",
            "search_claim": "fixed_w_compact_bounded_bruteforce",
            "exact_lasso_search": 1,
            "baseline_bruteforce": 1,
            "uses_tight": 1,
            "uses_spot_small": 1,
            "construction_reduction_enabled": 1,
            "full_mrs_mode": 0,
            "paper_mrs_mode": 0,
            "secure_edge_restriction_expected": 0,
            "same_ltl2ba_search_ablation": 0,
            "paper_table_runtime_column": "Baseline",
            "paper_table_graph_column": "Compact",
            "paper_table_witness_column": "Baseline",
        },
        {
            "method_label": "mrs",
            "paper_column": "MRS",
            "run_role": "fixed_w_mrs_tight_spot_small",
            "problem": "s",
            "flags": ["-mrs", "-t", "-m"],
            "construction_mode": "tight+spot-small",
            "search_backend": "fragment_mrs",
            "search_claim": "fixed_w_fragment_sensitive_exact_backend",
            "exact_lasso_search": 1,
            "baseline_bruteforce": 0,
            "uses_tight": 1,
            "uses_spot_small": 1,
            "construction_reduction_enabled": 1,
            "full_mrs_mode": 1,
            "paper_mrs_mode": 1,
            "secure_edge_restriction_expected": 1,
            "same_ltl2ba_search_ablation": 0,
            "paper_table_runtime_column": "MRS",
            "paper_table_graph_column": "Compact",
            "paper_table_witness_column": "MRS",
        },
        {
            "method_label": "std-baseline",
            "paper_column": "StdBaseline",
            "run_role": "fixed_w_standard_bruteforce_ablation",
            "problem": "s",
            "flags": ["-b"],
            "construction_mode": "ltl2ba",
            "search_backend": "brute_force",
            "search_claim": "fixed_w_standard_bounded_bruteforce",
            "exact_lasso_search": 1,
            "baseline_bruteforce": 1,
            "uses_tight": 0,
            "uses_spot_small": 0,
            "construction_reduction_enabled": 0,
            "full_mrs_mode": 0,
            "paper_mrs_mode": 0,
            "secure_edge_restriction_expected": 0,
            "same_ltl2ba_search_ablation": 1,
            "paper_table_runtime_column": "StdBaseline",
            "paper_table_graph_column": "Std.",
            "paper_table_witness_column": "StdBaseline",
        },
    ]
    for run in runs:
        run["flags_string"] = " ".join(run["flags"])
    return runs

def enrich_row(row):
    r"""Derive the reduction and delta columns from one row's raw counts."""
    product_states = row.get("product_gpar_states", -1)
    product_edges = row.get("product_gpar_edges", -1)
    hatH_states = row.get("hatH_states", -1)
    hatH_edges = row.get("hatH_transitions", -1)
    witness_states = row.get("selected_witness_states", -1)
    witness_edges = row.get("selected_witness_transitions", -1)
    lasso_states = row.get("lasso_states", row.get("lasso_total", -1))
    lasso_edges = row.get("lasso_edges", -1)

    row["time_sec"] = _time_seconds(row.get("time_ms", -1))
    row["timed_out"] = int(row.get("run_status") in {"timeout", "wall_cap"} or _csv_int(row.get("time_ms", -1)) == -1)
    row["paper_runtime_cell"] = "\\textsc{to}" if row["timed_out"] else row["time_sec"]
    row["paper_arena_cell"] = _pair_str(row.get("arena_states", -1), row.get("arena_edges", -1))
    row["paper_product_graph_cell"] = _pair_str(product_states, product_edges)
    row["paper_hatH_cell"] = _pair_str(hatH_states, hatH_edges)
    row["paper_witness_graph_cell"] = _pair_str(witness_states, witness_edges)
    # Lasso length is |mu| + |nu| in EDGES (paper definition). The per-method
    # printers disagree on whether a self-loop repeats its state in the LASSO
    # state list, so the state count is not comparable across methods.
    row["paper_lasso_cell"] = _csv_int(lasso_edges)
    if row["paper_lasso_cell"] == "":
        row["paper_lasso_cell"] = _csv_int(row.get("lasso_total", -1))
    row["paper_prefix_loop_cell"] = _pair_str(row.get("prefix_len", -1), row.get("loop_len", -1))

    row["hatH_state_delta_from_product"] = _safe_delta(product_states, hatH_states)
    row["hatH_transition_delta_from_product"] = _safe_delta(product_edges, hatH_edges)
    row["hatH_state_pct_of_product"] = _safe_ratio_pct(hatH_states, product_states)
    row["hatH_transition_pct_of_product"] = _safe_ratio_pct(hatH_edges, product_edges)

    row["witness_state_delta_from_hatH"] = _safe_delta(hatH_states, witness_states)
    row["witness_transition_delta_from_hatH"] = _safe_delta(hatH_edges, witness_edges)
    row["witness_state_pct_of_hatH"] = _safe_ratio_pct(witness_states, hatH_states)
    row["witness_transition_pct_of_hatH"] = _safe_ratio_pct(witness_edges, hatH_edges)

    row["lasso_state_delta_from_hatH"] = _safe_delta(hatH_states, lasso_states)
    row["lasso_edge_delta_from_hatH"] = _safe_delta(hatH_edges, lasso_edges)
    row["lasso_state_pct_of_hatH"] = _safe_ratio_pct(lasso_states, hatH_states)
    row["lasso_edge_pct_of_hatH"] = _safe_ratio_pct(lasso_edges, hatH_edges)

    ps = _csv_int(product_states)
    pe = _csv_int(product_edges)
    hs = _csv_int(hatH_states)
    he = _csv_int(hatH_edges)
    if ps != "" and pe != "" and hs != "" and he != "" and ps >= 0 and pe >= 0 and hs >= 0 and he >= 0:
        row["search_space_signature"] = f"gpar={ps}:{pe}|hatH={hs}:{he}"
    else:
        row["search_space_signature"] = ""
    return row

def enrich_against_legacy_eve(rows):
    # Baseline for the reviewer-facing isolation: same baseline ltl2ba
    # construction, normal EVE witness extraction.
    r"""Add the columns comparing each run to plain EVE.

    Same baseline ltl2ba construction, normal EVE witness extraction: this is
    the reference the witness-length claims are stated against.
    """
    baselines = {}
    for row in rows:
        if row.get("construction_mode") == "ltl2ba" and row.get("search_backend") == "legacy_eve":
            baselines[row.get("game")] = row

    for row in rows:
        base = baselines.get(row.get("game"))
        if not base or row.get("construction_mode") != "ltl2ba":
            row["eve_time_ms_same_ltl2ba"] = ""
            row["eve_lasso_total_same_ltl2ba"] = ""
            row["eve_lasso_edges_same_ltl2ba"] = ""
            row["lasso_total_delta_vs_eve_same_ltl2ba"] = ""
            row["lasso_edges_delta_vs_eve_same_ltl2ba"] = ""
            row["time_delta_vs_eve_same_ltl2ba_ms"] = ""
            continue

        row["eve_time_ms_same_ltl2ba"] = base.get("time_ms", "")
        row["eve_lasso_total_same_ltl2ba"] = base.get("lasso_total", "")
        row["eve_lasso_edges_same_ltl2ba"] = base.get("lasso_edges", "")
        row["lasso_total_delta_vs_eve_same_ltl2ba"] = _safe_delta(base.get("lasso_total", -1), row.get("lasso_total", -1))
        row["lasso_edges_delta_vs_eve_same_ltl2ba"] = _safe_delta(base.get("lasso_edges", -1), row.get("lasso_edges", -1))
        row["time_delta_vs_eve_same_ltl2ba_ms"] = _safe_delta(row.get("time_ms", -1), base.get("time_ms", -1))
    return rows

def aggregate_repeated_rows(rows):
    r"""Collapse repeated runs of the same (game, method) into their median."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row.get("game"), row.get("method")), []).append(row)

    out = []
    for _key, group in grouped.items():
        group = sorted(group, key=lambda r: _csv_int(r.get("repeat", 1)) if _csv_int(r.get("repeat", 1)) != "" else 1)
        timed = [r for r in group if _run_is_success(r)]
        if timed:
            med = median([int(r.get("time_ms", -1)) for r in timed])
            rep = min(timed, key=lambda r: abs(int(r.get("time_ms", -1)) - med))
            row = dict(rep)
            row["time_ms"] = int(round(med))
            row["run_status"] = rep.get("run_status", "ok")
            row["return_code"] = rep.get("return_code", "")
        else:
            row = dict(group[0])
            row["time_ms"] = -1
            row["run_status"] = "timeout" if any(r.get("run_status") == "timeout" for r in group) else row.get("run_status", "failed")

        row["repeat"] = ""
        row["repeat_count"] = EXPERIMENT_REPEATS
        row["completed_repeats"] = len(group)
        row["successful_repeats"] = len(timed)
        row["timeout_repeats"] = sum(1 for r in group if r.get("run_status") in {"timeout", "wall_cap"} or _csv_int(r.get("time_ms", -1)) == -1)
        row["median_source_repeat"] = rep.get("repeat", "") if timed else ""
        row["all_time_ms"] = ";".join(str(r.get("time_ms", "")) for r in group)
        row["run_statuses"] = ";".join(str(r.get("run_status", "")) for r in group)
        out.append(row)
    return out

def prepare_rows(rows):
    r"""Aggregate repeats, then derive all comparison columns."""
    enriched = [enrich_row(dict(row)) for row in aggregate_repeated_rows(rows)]
    return enrich_against_legacy_eve(enriched)

def write_rows(csv_path, header, rows):
    r"""Write the full per-run CSV."""
    enriched = prepare_rows(rows)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in enriched:
            writer.writerow(row)

def _row_by_method(rows, method):
    r"""Pick the row for one method from a game's rows."""
    for row in rows:
        if row.get("method") == method:
            return row
    return {}

def _prefer_row(*rows):
    r"""First non-empty row among the candidates."""
    for row in rows:
        if row:
            return row
    return {}

def write_paper_table_rows(csv_path, rows):
    r"""Project the per-run CSV into the paper's table layout, one row per game."""
    enriched = prepare_rows(rows)
    by_game = {}
    for row in enriched:
        by_game.setdefault(row.get("game"), []).append(row)

    header = [
        "game",
        "case",
        "arena",
        "fixed_winner_set",
        "winner_source_method",
        "winner_discovery_status",
        "eve_status",
        "baseline_status",
        "mrs_status",
        "std_baseline_status",
        "eve_time_sec",
        "baseline_time_sec",
        "mrs_time_sec",
        "std_baseline_time_sec",
        "std_product_graph",
        "compact_product_graph",
        "std_hatH",
        "compact_hatH",
        "eve_witness_graph",
        "baseline_witness_graph",
        "mrs_witness_graph",
        "std_baseline_witness_graph",
        "eve_lasso",
        "baseline_lasso",
        "mrs_lasso",
        "std_baseline_lasso",
        "eve_prefix_loop",
        "baseline_prefix_loop",
        "mrs_prefix_loop",
        "std_baseline_prefix_loop",
        "eve_actual_lasso_method",
        "baseline_actual_lasso_method",
        "mrs_actual_lasso_method",
        "std_baseline_actual_lasso_method",
        "repeat_count",
        "eve_successful_repeats",
        "baseline_successful_repeats",
        "mrs_successful_repeats",
        "std_baseline_successful_repeats",
        "winning_coalition",
        "winner_set_indices",
        "mrs_flags",
        "mrs_stdout_log",
        "mrs_stderr_log",
    ]
    out_rows = []
    for game in sorted(by_game):
        group = by_game[game]
        eve = _row_by_method(group, "eve")
        baseline = _row_by_method(group, "baseline")
        mrs = _row_by_method(group, "mrs")
        std_baseline = _row_by_method(group, "std-baseline")
        std_graph_row = _prefer_row(std_baseline, eve)
        compact_graph_row = _prefer_row(baseline, mrs)
        meta_row = _prefer_row(mrs, baseline, eve, std_baseline)
        out_rows.append(
            {
                "game": game,
                "case": meta_row.get("formula_setting", ""),
                "arena": meta_row.get("paper_arena_cell", ""),
                "fixed_winner_set": meta_row.get("fixed_winner_set", ""),
                "winner_source_method": meta_row.get("winner_source_method", ""),
                "winner_discovery_status": meta_row.get("winner_discovery_status", ""),
                "eve_status": eve.get("run_status", ""),
                "baseline_status": baseline.get("run_status", ""),
                "mrs_status": mrs.get("run_status", ""),
                "std_baseline_status": std_baseline.get("run_status", ""),
                "eve_time_sec": eve.get("paper_runtime_cell", ""),
                "baseline_time_sec": baseline.get("paper_runtime_cell", ""),
                "mrs_time_sec": mrs.get("paper_runtime_cell", ""),
                "std_baseline_time_sec": std_baseline.get("paper_runtime_cell", ""),
                "std_product_graph": std_graph_row.get("paper_product_graph_cell", ""),
                "compact_product_graph": compact_graph_row.get("paper_product_graph_cell", ""),
                "std_hatH": std_graph_row.get("paper_hatH_cell", ""),
                "compact_hatH": compact_graph_row.get("paper_hatH_cell", ""),
                "eve_witness_graph": eve.get("paper_witness_graph_cell", ""),
                "baseline_witness_graph": baseline.get("paper_witness_graph_cell", ""),
                "mrs_witness_graph": mrs.get("paper_witness_graph_cell", ""),
                "std_baseline_witness_graph": std_baseline.get("paper_witness_graph_cell", ""),
                "eve_lasso": eve.get("paper_lasso_cell", ""),
                "baseline_lasso": baseline.get("paper_lasso_cell", ""),
                "mrs_lasso": mrs.get("paper_lasso_cell", ""),
                "std_baseline_lasso": std_baseline.get("paper_lasso_cell", ""),
                "eve_prefix_loop": eve.get("paper_prefix_loop_cell", ""),
                "baseline_prefix_loop": baseline.get("paper_prefix_loop_cell", ""),
                "mrs_prefix_loop": mrs.get("paper_prefix_loop_cell", ""),
                "std_baseline_prefix_loop": std_baseline.get("paper_prefix_loop_cell", ""),
                "eve_actual_lasso_method": eve.get("actual_lasso_method", ""),
                "baseline_actual_lasso_method": baseline.get("actual_lasso_method", ""),
                "mrs_actual_lasso_method": mrs.get("actual_lasso_method", ""),
                "std_baseline_actual_lasso_method": std_baseline.get("actual_lasso_method", ""),
                "repeat_count": meta_row.get("repeat_count", ""),
                "eve_successful_repeats": eve.get("successful_repeats", ""),
                "baseline_successful_repeats": baseline.get("successful_repeats", ""),
                "mrs_successful_repeats": mrs.get("successful_repeats", ""),
                "std_baseline_successful_repeats": std_baseline.get("successful_repeats", ""),
                "winning_coalition": meta_row.get("winning_coalition", ""),
                "winner_set_indices": meta_row.get("winner_set_indices", ""),
                "mrs_flags": mrs.get("flags", ""),
                "mrs_stdout_log": mrs.get("stdout_log", ""),
                "mrs_stderr_log": mrs.get("stderr_log", ""),
            }
        )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in out_rows:
            writer.writerow(row)

def build_result_row(game, example_path, flag_set, time_ms, run_status, return_code,
                     meta, orig_states, orig_trans, hatH_source, min_states,
                     min_trans, stdout_log, stderr_log, stdout, stderr,
                     repeat_idx=1, winner_info=None):
    r"""Assemble one CSV row from a completed run and its parsed markers."""
    command = " ".join([sys.executable, str(MAIN_PY), flag_set["problem"], str(example_path), *flag_set["flags"]])
    winner_info = winner_info or {}
    return {
        "game": game,
        "method": flag_set["method_label"],
        "repeat": repeat_idx,
        "repeat_count": EXPERIMENT_REPEATS,
        "completed_repeats": 1,
        "successful_repeats": 1 if time_ms >= 0 else 0,
        "timeout_repeats": 1 if time_ms < 0 or run_status in {"timeout", "wall_cap"} else 0,
        "median_source_repeat": repeat_idx,
        "all_time_ms": time_ms,
        "run_statuses": run_status,
        "fixed_winner_set": flag_set.get("fixed_winner_set", ""),
        "winner_source_method": winner_info.get("source_method", ""),
        "winner_discovery_status": winner_info.get("status", ""),
        "winner_discovery_time_ms": winner_info.get("time_ms", ""),
        "winner_discovery_stdout_log": winner_info.get("stdout_log", ""),
        "winner_discovery_stderr_log": winner_info.get("stderr_log", ""),
        "paper_column": flag_set["paper_column"],
        "run_role": flag_set["run_role"],
        "flags": flag_set["flags_string"],
        "command": command,
        "paper_table_runtime_column": flag_set["paper_table_runtime_column"],
        "paper_table_graph_column": flag_set["paper_table_graph_column"],
        "paper_table_witness_column": flag_set["paper_table_witness_column"],
        "construction_mode": flag_set["construction_mode"],
        "search_backend": flag_set["search_backend"],
        "search_claim": flag_set["search_claim"],
        "actual_lasso_method": meta.get("actual_lasso_method", ""),
        "backend_fallback_detected": meta.get("backend_fallback_detected", ""),
        "same_ltl2ba_search_ablation": flag_set["same_ltl2ba_search_ablation"],
        "uses_tight": flag_set["uses_tight"],
        "uses_spot_small": flag_set["uses_spot_small"],
        "construction_reduction_enabled": flag_set["construction_reduction_enabled"],
        "full_mrs_mode": flag_set["full_mrs_mode"],
        "paper_mrs_mode": flag_set["paper_mrs_mode"],
        "secure_edge_restriction_expected": flag_set["secure_edge_restriction_expected"],
        "exact_lasso_search": flag_set["exact_lasso_search"],
        "baseline_bruteforce": flag_set["baseline_bruteforce"],
        "formula_setting": meta.get("formula_setting", ""),
        "goals_gr1": meta.get("goals_gr1", ""),
        "spec_gr1": meta.get("spec_gr1", ""),
        "input_model": meta.get("input_model", ""),
        "run_status": run_status,
        "return_code": return_code,
        "timeout_sec": SUBPROC_TIMEOUT_SEC,
        "wall_cap_ms": WALL_CAP_MS,
        "time_ms": time_ms,
        "parser_ms": meta.get("parser_ms", ""),
        "gpar_build_ms": meta.get("gpar_build_ms", ""),
        "pgsolver_ms": meta.get("pgsolver_ms", ""),
        "solve_stage_ms": meta.get("solve_stage_ms", ""),
        "solver_total_ms": meta.get("solver_total_ms", ""),
        "stdout_log": str(stdout_log),
        "stderr_log": str(stderr_log),
        "stdout_chars": len(stdout or ""),
        "stderr_chars": len(stderr or ""),
        "stdout_lines": len((stdout or "").splitlines()),
        "stderr_lines": len((stderr or "").splitlines()),
        "arena_states": meta.get("kripke_states", -1),
        "arena_edges": meta.get("kripke_edges", -1),
        "product_gpar_states": meta.get("gpar_states", -1),
        "product_gpar_edges": meta.get("gpar_edges", -1),
        "satisfied": meta.get("satisfied", ""),
        "verdict": meta.get("verdict", ""),
        "winning_coalition": meta.get("winning_coalition", ""),
        "winner_set_indices": meta.get("winner_set_indices", ""),
        "winning_coalition_size": meta.get("winning_coalition_size", -1),
        "losing_players_list": meta.get("losing_players_list", ""),
        "losing_players": meta.get("losing_players", -1),
        "hatH_states": orig_states,
        "hatH_transitions": orig_trans,
        "hatH_source": hatH_source,
        "selected_witness_states": min_states,
        "selected_witness_transitions": min_trans,
        "printed_vertex_blocks": meta.get("printed_vertex_blocks", ""),
        "printed_transition_blocks": meta.get("printed_transition_blocks", ""),
        "lasso_states": meta.get("lasso_states", meta.get("lasso_total", -1)),
        "lasso_edges": meta.get("lasso_edges", -1),
        # Backward-compatible column names used by older tables.
        "original_states": orig_states,
        "original_transitions": orig_trans,
        "minimal_states": min_states,
        "minimal_transitions": min_trans,
        "prefix_len": meta.get("prefix_len", -1),
        "loop_len": meta.get("loop_len", -1),
        "lasso_total": meta.get("lasso_total", -1),
    }

def winner_discovery_flag_set():
    r"""The flag set for the winner-set discovery pass.

    MRS takes W as input, so the harness first runs EVE to select one and
    then pins every compared method to it -- otherwise the methods could
    answer about different payoff vectors.
    """
    run = {
        "method_label": "winner-discovery",
        "paper_column": "WinnerDiscovery",
        "run_role": "eve_winner_set_discovery",
        "problem": "s",
        "flags": [],
        "construction_mode": "ltl2ba",
        "search_backend": "legacy_eve",
        "search_claim": "discover_legacy_first_feasible_winner_set",
        "exact_lasso_search": 0,
        "baseline_bruteforce": 0,
        "uses_tight": 0,
        "uses_spot_small": 0,
        "construction_reduction_enabled": 0,
        "full_mrs_mode": 0,
        "paper_mrs_mode": 0,
        "secure_edge_restriction_expected": 0,
        "same_ltl2ba_search_ablation": 1,
        "paper_table_runtime_column": "",
        "paper_table_graph_column": "",
        "paper_table_witness_column": "",
    }
    run["flags_string"] = ""
    run["fixed_winner_set"] = ""
    return run

def discover_winner_sets(targets):
    r"""Run the discovery pass over all benchmarks, in parallel."""
    discovery = {}
    flag_set = winner_discovery_flag_set()
    workers = max(1, EXPERIMENT_WORKERS)
    print(f"Discovering fixed winner sets with {workers} worker(s)")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_target = {
            executor.submit(run_pbls, p, flag_set["problem"], flag_set["flags"], f"discover_{p.stem}"): p
            for p in targets
        }
        for future in as_completed(future_to_target):
            p = future_to_target[future]
            game = p.name
            try:
                time_ms, run_status, return_code, meta, _hatH, _min, stdout, stderr = future.result()
            except Exception as ex:
                time_ms = -1
                run_status = "launcher_error"
                return_code = ""
                meta = {}
                stdout = ""
                stderr = f"[winner discovery error] {ex}\n{traceback.format_exc()}"

            stdout_log, stderr_log = write_run_logs(game, "winner-discovery", stdout, stderr)
            winner_set = winner_token_from_meta(meta)
            status = run_status if winner_set else f"{run_status}:no_winner_set"
            discovery[game] = {
                "winner_set": winner_set,
                "source_method": "eve",
                "status": status,
                "time_ms": time_ms,
                "return_code": return_code,
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "winning_coalition": meta.get("winning_coalition", ""),
                "winner_set_indices": meta.get("winner_set_indices", ""),
            }
            token = winner_set or "<missing>"
            print(f"[winner] {game} -> {token} ({status})")
    return discovery

def build_tasks(targets, flag_sets, winner_infos):
    r"""Expand benchmarks x flag sets x repeats into the run queue."""
    tasks = []
    seq = 0
    for p in targets:
        winner_info = winner_infos.get(p.name, {})
        winner_set = winner_info.get("winner_set", "")
        if not winner_set and not ALLOW_UNFIXED_ON_DISCOVERY_FAILURE:
            print(f"[skip] {p.name}: no fixed winner set discovered")
            continue
        for flag_set in flag_sets:
            effective_flag_set = append_winner_flag(flag_set, winner_set)
            for repeat_idx in range(1, max(1, EXPERIMENT_REPEATS) + 1):
                seq += 1
                run_id = f"{seq:04d}_{p.stem}_{flag_set['method_label']}_r{repeat_idx}"
                tasks.append((seq, p, effective_flag_set, run_id, repeat_idx, winner_info))
    return tasks

# ---------- main ----------
def main():
    r"""Discover winner sets, run every benchmark and method, write the CSVs."""
    targets = list_example_targets(EXAMPLES_DIR)
    if not targets:
        print(f"No examples found at: {EXAMPLES_DIR}")
        sys.exit(1)

    print(f"Found {len(targets)} example(s) in {EXAMPLES_DIR}")

    flag_sets = build_flag_sets()

    def _handle_stop_signal(signum, frame):
        # Make queued tasks no-ops, kill every live solver process group, and
        # unwind the main loop. Without this, terminating the logger orphans
        # the solvers (they run in their own process groups) and the executor
        # keeps launching the queued runs while shutting down.
        _SHUTDOWN.set()
        _kill_all_children()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _handle_stop_signal)
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    header = [
        "game",
        "method",
        "repeat",
        "repeat_count",
        "completed_repeats",
        "successful_repeats",
        "timeout_repeats",
        "median_source_repeat",
        "all_time_ms",
        "run_statuses",
        "fixed_winner_set",
        "winner_source_method",
        "winner_discovery_status",
        "winner_discovery_time_ms",
        "winner_discovery_stdout_log",
        "winner_discovery_stderr_log",
        "paper_column",
        "run_role",
        "flags",
        "command",
        "paper_table_runtime_column",
        "paper_table_graph_column",
        "paper_table_witness_column",
        "construction_mode",
        "search_backend",
        "search_claim",
        "actual_lasso_method",
        "backend_fallback_detected",
        "same_ltl2ba_search_ablation",
        "uses_tight",
        "uses_spot_small",
        "construction_reduction_enabled",
        "full_mrs_mode",
        "paper_mrs_mode",
        "secure_edge_restriction_expected",
        "exact_lasso_search",
        "baseline_bruteforce",
        "formula_setting",
        "goals_gr1",
        "spec_gr1",
        "input_model",
        "run_status",
        "return_code",
        "timeout_sec",
        "wall_cap_ms",
        "time_ms",
        "time_sec",
        "timed_out",
        "paper_runtime_cell",
        "parser_ms",
        "gpar_build_ms",
        "pgsolver_ms",
        "solve_stage_ms",
        "solver_total_ms",
        "stdout_log",
        "stderr_log",
        "stdout_chars",
        "stderr_chars",
        "stdout_lines",
        "stderr_lines",
        "arena_states",
        "arena_edges",
        "paper_arena_cell",
        "product_gpar_states",
        "product_gpar_edges",
        "paper_product_graph_cell",
        "satisfied",
        "verdict",
        "winning_coalition",
        "winner_set_indices",
        "winning_coalition_size",
        "losing_players_list",
        "losing_players",
        "hatH_states",
        "hatH_transitions",
        "hatH_source",
        "paper_hatH_cell",
        "search_space_signature",
        "selected_witness_states",
        "selected_witness_transitions",
        "paper_witness_graph_cell",
        "printed_vertex_blocks",
        "printed_transition_blocks",
        "lasso_states",
        "lasso_edges",
        "paper_lasso_cell",
        "paper_prefix_loop_cell",
        "original_states",
        "original_transitions",
        "minimal_states",
        "minimal_transitions",
        "prefix_len",
        "loop_len",
        "lasso_total",
        "hatH_state_delta_from_product",
        "hatH_transition_delta_from_product",
        "hatH_state_pct_of_product",
        "hatH_transition_pct_of_product",
        "witness_state_delta_from_hatH",
        "witness_transition_delta_from_hatH",
        "witness_state_pct_of_hatH",
        "witness_transition_pct_of_hatH",
        "lasso_state_delta_from_hatH",
        "lasso_edge_delta_from_hatH",
        "lasso_state_pct_of_hatH",
        "lasso_edge_pct_of_hatH",
        "eve_time_ms_same_ltl2ba",
        "eve_lasso_total_same_ltl2ba",
        "eve_lasso_edges_same_ltl2ba",
        "lasso_total_delta_vs_eve_same_ltl2ba",
        "lasso_edges_delta_vs_eve_same_ltl2ba",
        "time_delta_vs_eve_same_ltl2ba_ms",
    ]
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    PAPER_TABLE_CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    write_rows(CSV_OUT, header, rows)
    write_paper_table_rows(PAPER_TABLE_CSV_OUT, rows)

    try:
        winner_infos = discover_winner_sets(targets)
    except (KeyboardInterrupt, SystemExit):
        print("\nInterrupted during winner-set discovery.", flush=True)
        _SHUTDOWN.set()
        _kill_all_children()
        sys.exit(130)

    tasks = build_tasks(targets, flag_sets, winner_infos)
    workers = max(1, EXPERIMENT_WORKERS)
    print(f"Scheduling {len(tasks)} fixed-W run(s) with {workers} worker(s); repeats={EXPERIMENT_REPEATS}")
    if KEEP_WORKDIRS:
        print(f"Keeping per-run workdirs under: {WORK_ROOT}")

    interrupted = False
    executor = ThreadPoolExecutor(max_workers=workers)
    try:
        future_to_task = {
            executor.submit(run_pbls, p, flag_set["problem"], flag_set["flags"], run_id): (
                seq, p, flag_set, run_id, repeat_idx, winner_info
            )
            for seq, p, flag_set, run_id, repeat_idx, winner_info in tasks
        }
        completed = 0
        total = len(future_to_task)
        for future in as_completed(future_to_task):
            seq, p, flag_set, run_id, repeat_idx, winner_info = future_to_task[future]
            game = p.name
            method_label = flag_set["method_label"]
            try:
                time_ms, run_status, return_code, meta, (orig_states, orig_trans, hatH_source), (min_states, min_trans), stdout, stderr = future.result()
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as ex:
                time_ms = -1
                run_status = "launcher_error"
                return_code = ""
                meta = {}
                orig_states, orig_trans, hatH_source = -1, -1, "unavailable"
                min_states, min_trans = -1, -1
                stdout = ""
                stderr = f"[future error] {ex}\n{traceback.format_exc()}"

            if ECHO_OUTPUT and stdout:
                print(stdout.strip())
            if ECHO_OUTPUT and stderr:
                print(stderr.strip(), file=sys.stderr)

            stdout_log, stderr_log = write_run_logs(game, f"{method_label}_r{repeat_idx}", stdout, stderr)
            row = build_result_row(
                game,
                p,
                flag_set,
                time_ms,
                run_status,
                return_code,
                meta,
                orig_states,
                orig_trans,
                hatH_source,
                min_states,
                min_trans,
                stdout_log,
                stderr_log,
                stdout,
                stderr,
                repeat_idx=repeat_idx,
                winner_info=winner_info,
            )
            rows.append(row)
            rows.sort(key=lambda r: (str(r.get("game", "")), str(r.get("method", "")), int(r.get("repeat", 0) or 0)))
            write_rows(CSV_OUT, header, rows)
            write_paper_table_rows(PAPER_TABLE_CSV_OUT, rows)

            completed += 1
            status = f"{run_status} rc={return_code}"
            time_cell = "timeout" if time_ms == -1 else f"{round(time_ms / 1000.0, 2)}s"
            print(f"[{completed}/{total}] {game} | {method_label} r{repeat_idx} -> {status} in {time_cell}")
    except (KeyboardInterrupt, SystemExit):
        interrupted = True
        print("\nInterrupted: cancelling queued runs and killing active solver processes...", flush=True)
        _SHUTDOWN.set()
        executor.shutdown(wait=False, cancel_futures=True)
        _kill_all_children()
    finally:
        # Children are dead (or dying), so blocked worker threads unblock and
        # this join completes promptly.
        executor.shutdown(wait=True, cancel_futures=True)
        if interrupted:
            _kill_all_children()

    if interrupted:
        print(f"Partial results saved to: {CSV_OUT}")
        sys.exit(130)

    print(f"\nSaved MRS experiment results to: {CSV_OUT}")
    print(f"Saved paper-table summary to: {PAPER_TABLE_CSV_OUT}")
    print(f"Saved raw stdout/stderr logs to: {RAW_LOG_DIR}")

if __name__ == "__main__":
    main()
