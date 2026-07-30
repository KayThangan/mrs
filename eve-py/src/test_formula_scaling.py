#!/usr/bin/env python3
r"""Property-length scaling benchmark runner (formula-scaling suites).

Produces the left-hand panels of the paper's scaling figure: runtime as the
queried specification grows, for EVE and MRS, in each of the three fragment
cases. The companion script `test_scaling.py` drives the other axis (agent
count with the formula shape held fixed).

Inputs are the generated suites under
`eve-py/experiments/client_server_formula_scaling/` and
`eve-py/experiments/gossip_formula_scaling/`. Here the *arena is fixed* and only
the query grows -- one conjunct is appended per instance -- so runtime growth
along this axis is attributable to the query translation rather than to the
size of the game. The trailing number in each filename is the number of
property terms, not an agent count, which is why this script uses `scale` where
`test_scaling.py` uses `agents`.

Protocol, per input -- identical to `test_scaling.py`:

  1. Run EVE's standard, non-optimising route and record it.
  2. Read the winner set W that EVE selected out of that run's output.
  3. Run MRS pinned to the *same* W via `--winner-set`, so both methods answer
     about the same payoff vector. MRS takes W as an input (Definition 3 in the
     paper), so without this step the two rows could describe different
     equilibria and the runtimes would not be comparable.

Because the arena is fixed across a client-server sweep, the winner set is too;
`default_winner_set_for_case` supplies it directly for those inputs so that a
positive instance never has to pay for a separate discovery run.

Two conventions worth knowing when reading the CSV:

  * `time_ms == -1` marks a row that produced no measurement -- a timeout, an
    error, or a case skipped after an earlier timeout. Plotting code treats
    these as non-points rather than as fast runs.
  * Once a (method, family) times out at some property size, every larger size
    in that family is recorded as `status=skipped` instead of being run.

The script is "batteries included": edit CONFIG below and run it with no
arguments; CLI flags override CONFIG. Runs are resumable -- an existing CSV is
read back and already-recorded rows are not repeated unless `--restart` is
given. Structural counts (`Kripke`, `GPar`) come from `main.py` via the
`YNOT_LOG_GPAR_COUNTS=1` and `YNOT_LOG_PHASES=1` environment markers.
"""

import argparse
import csv
import os
import re
import sys
import time
import subprocess
from datetime import datetime, timezone
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO_ROOT = (HERE / ".." / "..").resolve()
DEFAULT_EXAMPLES_DIR = (HERE / ".." / "experiments" / "client_server_formula_scaling").resolve()
MAIN_PY = (HERE / "main.py").resolve()
DEFAULT_CSV_OUT = (HERE / ".." / "results"  / "paper" / "fig" / "client-server-formula-scaling-MRS.csv").resolve()
DEFAULT_TIMEOUT_S = 10 * 60

DEFAULT_SOLVER_PY = (
    REPO_ROOT
    / ".venv"
    / ("Scripts" if os.name == "nt" else "bin")
    / ("python.exe" if os.name == "nt" else "python")
)

# ---------------- user config (edit me) ----------------
# Run with: `python3 eve-py/src/test_formula_scaling.py`
CONFIG = {
    # Which benchmarks to run
    "root": DEFAULT_EXAMPLES_DIR,
    "problem": "s",  # one of: e, a, n, s
    "include": "",  # substring filter (e.g., "gr1_ltl" or "ltl_ltl")
    "limit": 0,  # 0 = all
    "scale_label": "property_terms",  # label used in progress logs for the trailing numeric parameter

    # Output / logging
    "out": DEFAULT_CSV_OUT,
    "restart": False,  # overwrite CSV instead of resuming
    "show_output": False,  # print solver stdout/stderr per case

    # Solver flags (passed through to main.py)
    "tight": False,  # -t
    "small": False,  # -m
    "bruteforce": False,  # -b

    # Timeouts
    "timeout": DEFAULT_TIMEOUT_S,  # seconds per case

    # Python used for running `main.py` (leave as-is to use repo .venv if present)
    "solver_python": str(DEFAULT_SOLVER_PY) if DEFAULT_SOLVER_PY.exists() else sys.executable,
}


KRIPKE_STATES_RE = re.compile(r"Kripke states\s+(\d+)")
KRIPKE_EDGES_RE = re.compile(r"Kripke edges\s+(\d+)")
GPAR_STATES_RE = re.compile(r"GPar states\s+(\d+)")
GPAR_EDGES_RE = re.compile(r"GPar edges\s+(\d+)")
SAT_LINE_RE = re.compile(r">>>\s*(YES|NO),\s*the property", re.IGNORECASE)
VERDICT_RE = re.compile(r">>>\s*(YES|NO)\b", re.IGNORECASE)
METRIC_RE = re.compile(r"^\[METRIC\]\s+([A-Za-z0-9_.-]+)=(.+?)\s*$", re.MULTILINE)
LASSO_STATES_RE = re.compile(r"LASSO LENGTH \(states\):\s+(\d+)")
LASSO_EDGES_RE = re.compile(r"LASSO LENGTH \(edges\):\s+(\d+)")
GR1_LASSO_STATS_RE = re.compile(r"lasso stats\s+\|\s+total_edges=(\d+)\s+prefix_states=(\d+)\s+loop_edges=(\d+)")
WINNING_COAL_RE = re.compile(r"^Winning Coalition\s+\[(.*?)\]\s*$", re.MULTILINE)
CLIENT_SERVER_DEFAULT_WINNER_SET = "p1,p2"


def _split_winner_names(inner: str):
    r"""Split a `Winning Coalition [a, b]` payload into player names.

    Strips quoting so the result can be handed straight back to `main.py` as
    the `--winner-set` argument.
    """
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
    r"""The winner set EVE selected, as a comma-separated `--winner-set` token.

    Empty when the run reported no coalition -- typically a NO verdict or a
    timeout, in which case there is nothing for MRS to be pinned to.
    """
    names = _split_winner_names(meta.get("winning_coalition", ""))
    return ",".join(names) if names else ""


def default_winner_set_for_case(path: Path, verdict: str):
    r"""The known winner set for client-server formula-scaling inputs.

    The arena is fixed across one of these sweeps, so the winner set is fixed
    too; supplying it directly saves a separate discovery run per instance.
    Returns empty for a negative or unmeasured verdict, where there is no
    coalition to pin.
    """
    if verdict and verdict != "-1" and path.name.startswith("client_server_"):
        return CLIENT_SERVER_DEFAULT_WINNER_SET
    return ""


def format_flags(flags):
    r"""Render a flag list for the CSV's `flags` column."""
    return " ".join(flags)


def mrs_flags_for_family(family: str):
    r"""The MRS flags for a fragment case, following the paper's defaults.

    GR(1)--GR(1) gets `-o` (RC2 OPT-MaxSAT), the exact procedure for that
    setting. Every other case gets the compact construction `-t -m`: the
    reported witness lengths are relative to the constructed product
    (Remark 1), and the compact automaton is the one the evaluation uses, so
    this is part of the measurement rather than an optional speed-up.

    `--mrs` itself is required for `--winner-set` to take effect.
    """
    if (family or "").strip().lower() == "gr1_gr1":
        return ["--mrs", "-o"]
    return ["--mrs", "-t", "-m"]


def list_example_targets(root: Path):
    r"""List the `.rml` models in a suite directory, in stable name order."""
    if not root.exists():
        return []
    items = []
    for p in sorted(root.iterdir(), key=lambda x: x.name.lower()):
        if p.name.startswith("."):
            continue
        if p.is_file() and p.suffix.lower() == ".rml":
            items.append(p)
    return items


def parse_scale_value(name: str):
    r"""The number of property terms encoded in a filename's trailing number.

    The formula-scaling counterpart of `test_scaling.parse_agent_count`: here
    the trailing number counts query conjuncts, not agents, since the arena is
    held fixed across the sweep. Returns -1 when the name does not match.
    """
    m = re.search(r"_(\d+)\.rml$", name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else -1


def parse_experiment_family(name: str):
    """
    Extract the "family" label from a scaling benchmark filename.

    Expected naming convention is: <prefix>_<family>_<scale>.rml
    where family itself is two underscore-separated tokens, e.g. gr1_gr1.

    Examples:
      - gossip_gr1_gr1_02.rml        -> gr1_gr1
      - client_server_gr1_ltl_10.rml -> gr1_ltl
    """
    m = re.search(r"_(\d+)\.rml$", name, flags=re.IGNORECASE)
    if not m:
        return ""
    stem = name[: m.start()]
    parts = stem.split("_")
    if len(parts) < 3:
        return ""
    return f"{parts[-2]}_{parts[-1]}".lower()


def parse_meta(stdout: str):
    r"""Extract every measurement from one solver run's stdout.

    Reads the arena and product sizes, the verdict, the lasso length, the
    winning coalition, and the `[METRIC]` phase timings that `main.py` prints
    under `YNOT_LOG_PHASES=1`.

    Two details matter for correctness. Verdict and coalition are taken from
    the *last* matching line, because a run may print intermediate `>>>` lines
    while enumerating winner sets and only the final one describes the answer.
    And the lasso length falls back to the GR(1)-native `lasso stats` marker
    when the generic `LASSO LENGTH (edges)` line is absent, since the two
    routes report it differently.

    Absent values are recorded as -1 rather than omitted, so every CSV row has
    the same shape.
    """
    def _m_int(rx):
        r"""First integer captured by `rx` in the stdout, or -1 if absent."""
        m = rx.search(stdout)
        return int(m.group(1)) if m else -1

    # Take the LAST verdict line (some runs may print intermediate >>> lines).
    m_sat = None
    for m in SAT_LINE_RE.finditer(stdout):
        m_sat = m
    satisfied = ""
    if m_sat:
        satisfied = 1 if m_sat.group(1).upper() == "YES" else 0

    m_verdict = None
    for m in VERDICT_RE.finditer(stdout):
        m_verdict = m
    verdict = m_verdict.group(1).upper() if m_verdict else ""

    lasso_states = _m_int(LASSO_STATES_RE)
    lasso_edges = _m_int(LASSO_EDGES_RE)
    if lasso_edges < 0:
        m_gr1_lasso = None
        for m in GR1_LASSO_STATS_RE.finditer(stdout):
            m_gr1_lasso = m
        if m_gr1_lasso:
            lasso_edges = int(m_gr1_lasso.group(1))

    coalition_size = -1
    winning_coalition = ""
    m_coal = WINNING_COAL_RE.search(stdout)
    if m_coal:
        winning_coalition = m_coal.group(1).strip()
        coalition_size = 0 if not winning_coalition else len([x for x in winning_coalition.split(",") if x.strip()])

    metrics = {}
    for key, raw in METRIC_RE.findall(stdout):
        raw = raw.strip()
        try:
            val = int(raw)
        except ValueError:
            try:
                val = float(raw)
            except ValueError:
                val = raw
        metrics[key] = val

    out = {
        "kripke_states": _m_int(KRIPKE_STATES_RE),
        "kripke_edges": _m_int(KRIPKE_EDGES_RE),
        "gpar_states": _m_int(GPAR_STATES_RE),
        "gpar_edges": _m_int(GPAR_EDGES_RE),
        "satisfied": satisfied,
        "verdict": verdict,
        "lasso_len_states": lasso_states,
        "lasso_len_edges": lasso_edges,
        "winning_coalition_size": coalition_size,
        "winning_coalition": winning_coalition,
    }
    return out


def load_completed_games(csv_path: Path, problem: str, timeout_cutoffs=None):
    """
    Read existing CSV output and return completed (game, method) pairs.
    """
    timeout_cutoffs = timeout_cutoffs or {}
    done = set()
    if not csv_path.exists():
        return done

    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                game = (row.get("game") or "").strip()
                row_problem = (row.get("problem") or "").strip()
                method = (row.get("method") or "").strip().lower()
                if not game:
                    continue
                if row_problem and row_problem != problem:
                    continue
                family = (row.get("family") or "").strip().lower()
                status = (row.get("status") or "").strip().lower()
                verdict = (row.get("verdict") or "").strip().upper()

                try:
                    scale = int(((row.get("scale") or row.get("agents") or "")).strip())
                except ValueError:
                    scale = -1
                method_timeout_cutoff = timeout_cutoffs.get((method, family))
                skipped_after_method_timeout = (
                    status == "skipped"
                    and method_timeout_cutoff is not None
                    and scale >= 0
                    and scale > method_timeout_cutoff
                )
                terminal_without_winner = (
                    status in {"timeout", "no_winner_set"}
                    or skipped_after_method_timeout
                    or verdict == "NO"
                    or ((row.get("time_ms") or "").strip() == "-1" and status != "skipped")
                )
                if method == "eve":
                    token = (row.get("fixed_winner_set") or "").strip()
                    if not token:
                        token = winner_token_from_meta({"winning_coalition": row.get("winning_coalition", "")})
                    if not token and not terminal_without_winner:
                        continue
                if (
                    method == "mrs"
                    and not (row.get("fixed_winner_set") or "").strip()
                    and not terminal_without_winner
                ):
                    continue
                if method:
                    done.add((game, method))
    except Exception as exc:
        print(f"Warning: could not read resume data from {csv_path}: {exc}", file=sys.stderr)

    return done


def load_existing_winner_sets(csv_path: Path, problem: str):
    r"""Recover each game's winner set from a previous CSV, for resumed runs.

    Lets a resumed run pin MRS to the same W as the original EVE row without
    re-running EVE.
    """
    winners = {}
    if not csv_path.exists():
        return winners
    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                game = (row.get("game") or "").strip()
                row_problem = (row.get("problem") or "").strip()
                if not game or (row_problem and row_problem != problem):
                    continue
                token = (row.get("fixed_winner_set") or "").strip()
                if not token:
                    token = winner_token_from_meta({"winning_coalition": row.get("winning_coalition", "")})
                if token:
                    winners[game] = token
    except Exception as exc:
        print(f"Warning: could not read winner sets from {csv_path}: {exc}", file=sys.stderr)
    return winners


def load_existing_eve_verdicts(csv_path: Path, problem: str):
    r"""Recover each game's EVE verdict from a previous CSV, for resumed runs.

    A recorded NO means there is no equilibrium outcome to minimise, so the
    MRS row can be filled in without running the solver at all.
    """
    verdicts = {}
    if not csv_path.exists():
        return verdicts
    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if (row.get("method") or "").strip() != "eve":
                    continue
                game = (row.get("game") or "").strip()
                row_problem = (row.get("problem") or "").strip()
                verdict = (row.get("verdict") or "").strip().upper()
                if game and verdict and not (row_problem and row_problem != problem):
                    verdicts[game] = verdict
    except Exception as exc:
        print(f"Warning: could not read EVE verdicts from {csv_path}: {exc}", file=sys.stderr)
    return verdicts


def load_family_timeouts(csv_path: Path, problem: str, limit_ms: int):
    """
    Read existing CSV output and return {(method, family): smallest_scale_timed_out_or_over_limit}.

    A real status=timeout row at scale k means remaining experiments with
    larger scales for that method/family should be skipped. Missing rows below
    that timeout scale can still be rerun.
    """
    cutoffs = {}
    if not csv_path.exists():
        return cutoffs

    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                row_problem = (row.get("problem") or "").strip()
                if row_problem and row_problem != problem:
                    continue

                family = (row.get("family") or "").strip().lower()
                if not family:
                    continue
                method = (row.get("method") or "eve").strip().lower()

                try:
                    scale = int(((row.get("scale") or row.get("agents") or "")).strip())
                except ValueError:
                    continue
                if scale < 0:
                    continue

                raw_time = (row.get("time_ms") or "").strip()
                try:
                    time_ms = int(raw_time)
                except ValueError:
                    continue

                status = (row.get("status") or "").strip().lower()
                key = (method, family)
                if status == "timeout":
                    prev = cutoffs.get(key)
                    cutoffs[key] = scale if prev is None else min(prev, scale)
                    continue

                real_timeout = time_ms >= limit_ms and status not in {"skipped", "no_winner_set", "error"}
                if real_timeout:
                    prev = cutoffs.get(key)
                    cutoffs[key] = scale if prev is None else min(prev, scale)
    except Exception as exc:
        print(f"Warning: could not read family cutoffs from {csv_path}: {exc}", file=sys.stderr)

    return cutoffs


def write_row(csv_path: Path, header, row):
    r"""Append one result row to the CSV."""
    with open(csv_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=header).writerow(row)


def row_from_run(p, family, scale, scale_label, problem, method, flags, winner_set, run, meta=None):
    r"""Assemble one CSV row from a completed run and its parsed markers.

    Records the scale value together with its label (`property_terms`), so a
    reader can tell which axis the row belongs to. Missing measurements become
    -1 so that every row has the same columns.
    """
    meta = meta or {}
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "game": p.name,
        "family": family,
        "scale": scale,
        "scale_label": scale_label,
        "problem": problem,
        "method": method,
        "flags": format_flags(flags),
        "fixed_winner_set": winner_set or "",
        "time_ms": run.get("time_ms", -1),
        "status": run.get("status", ""),
        "returncode": run.get("returncode", ""),
        "verdict": meta.get("verdict", ""),
        "kripke_states": meta.get("kripke_states", -1),
        "kripke_edges": meta.get("kripke_edges", -1),
        "gpar_states": meta.get("gpar_states", -1),
        "gpar_edges": meta.get("gpar_edges", -1),
        "satisfied": meta.get("satisfied", ""),
        "lasso_len_states": meta.get("lasso_len_states", -1),
        "lasso_len_edges": meta.get("lasso_len_edges", -1),
        "winning_coalition_size": meta.get("winning_coalition_size", -1),
        "winning_coalition": meta.get("winning_coalition", ""),
    }


def run_case(example_path: Path, problem: str, extra_flags, timeout_s=None, solver_python=None):
    """
    Run `python main.py <problem> <example> [flags...]` with lightweight GPar logging.
    """
    py = solver_python or sys.executable
    cmd = [py, str(MAIN_PY), problem, str(example_path), *extra_flags]
    env = os.environ.copy()
    env["YNOT_LOG_GPAR_COUNTS"] = "1"
    env["YNOT_LOG_PHASES"] = "1"
    # Keep the repo root on PYTHONPATH so vendored dependencies like `ply/` are visible.
    current_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(REPO_ROOT)
        if not current_pythonpath
        else os.pathsep.join([str(REPO_ROOT), current_pythonpath])
    )

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=str(HERE),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )

    # Only CRS (`s`) asks interactive follow-up prompts in normal runs.
    user_input = "n\nn\n" if problem == "s" else None
    try:
        stdout, stderr = proc.communicate(input=user_input, timeout=timeout_s)
        wall_ms = int(round((time.time() - t0) * 1000))
        status = "ok" if proc.returncode == 0 else "error"
        return {
            "status": status,
            "timed_out": 0,
            "returncode": proc.returncode,
            "time_ms": wall_ms,
            "stdout": stdout,
            "stderr": stderr,
        }
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        stdout, stderr = proc.communicate()
        wall_ms = int(round((time.time() - t0) * 1000))
        return {
            "status": "timeout",
            "timed_out": 1,
            "returncode": "",
            "time_ms": wall_ms,
            "stdout": stdout or "",
            "stderr": stderr or "",
        }


def build_arg_parser():
    r"""Build the CLI, defaulting every option to the corresponding CONFIG entry.

    Running the script with no arguments therefore reproduces whatever CONFIG
    says, and any flag overrides just that one setting.
    """
    ap = argparse.ArgumentParser(description="Fairer scaling benchmark runner")
    ap.add_argument("--root", type=Path, default=CONFIG["root"], help="Directory with .rml files")
    ap.add_argument("--out", type=Path, default=CONFIG["out"], help="CSV output path")
    ap.add_argument("--problem", choices=["e", "a", "n", "s"], default=CONFIG["problem"],
                    help="Problem to benchmark (default: e for E-Nash decision)")
    ap.add_argument("--limit", type=int, default=CONFIG["limit"], help="Run only first N files (0 = all)")
    ap.add_argument("--include", default=CONFIG["include"], help="Substring filter on filename (e.g. gr1_gr1)")
    ap.add_argument(
        "--scale-label",
        default=CONFIG["scale_label"],
        help="Label used in progress logs for the trailing numeric scale parameter",
    )
    ap.add_argument("--show-output", action="store_true", default=CONFIG["show_output"],
                    help="Print solver stdout/stderr per case")
    ap.add_argument(
        "--timeout",
        type=float,
        default=CONFIG["timeout"],
        help=f"Per-case wall-clock timeout in seconds (default: {DEFAULT_TIMEOUT_S} = 10 minutes)",
    )
    ap.add_argument(
        "--restart",
        action="store_true",
        default=CONFIG["restart"],
        help="Start fresh by overwriting --out (default: resume if --out already exists)",
    )
    ap.add_argument(
        "--python",
        dest="solver_python",
        default=CONFIG["solver_python"],
        help="Python executable used to run main.py (defaults to repo .venv if present)",
    )

    # Flags forwarded to main.py
    ap.add_argument("--tight", dest="tight", action="store_true", default=CONFIG["tight"], help="Pass -t")
    ap.add_argument("--no-tight", dest="tight", action="store_false", help="Do not pass -t")
    ap.add_argument("--small", dest="small", action="store_true", default=CONFIG["small"], help="Pass -m")
    ap.add_argument("--no-small", dest="small", action="store_false", help="Do not pass -m")
    ap.add_argument("--bruteforce", dest="bruteforce", action="store_true", default=CONFIG["bruteforce"],
                    help="Pass -b (CRS witness baseline)")
    ap.add_argument("--no-bruteforce", dest="bruteforce", action="store_false", help="Do not pass -b")
    return ap


def main():
    r"""Run the sweep: for each model, EVE first, then MRS pinned to EVE's W.

    Per input the loop does, in order: skip anything already recorded (resume
    mode); skip sizes beyond a recorded timeout cutoff for that method and
    family; run EVE and read its winner set; then run MRS on the same W. Every
    outcome writes exactly one row per method, including the skipped and
    timed-out ones, so the CSV stays a complete record of what was attempted.
    """
    args = build_arg_parser().parse_args()

    targets = list_example_targets(args.root.resolve())
    if args.include:
        targets = [p for p in targets if args.include.lower() in p.name.lower()]
    targets = sorted(
        targets,
        key=lambda p: (
            parse_experiment_family(p.name),
            parse_scale_value(p.name),
            p.name.lower(),
        ),
    )
    if args.limit and args.limit > 0:
        targets = targets[:args.limit]

    if not targets:
        print(f"No examples found for root={args.root}")
        sys.exit(1)

    eve_flags = []
    if args.tight:
        eve_flags.append("-t")
    if args.small:
        eve_flags.append("-m")
    if args.bruteforce:
        eve_flags.append("-b")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "timestamp_utc",
        "game",
        "family",
        "scale",
        "scale_label",
        "problem",
        "method",
        "flags",
        "fixed_winner_set",
        "time_ms",
        "status",
        "returncode",
        "verdict",
        "kripke_states",
        "kripke_edges",
        "gpar_states",
        "gpar_edges",
        "satisfied",
        "lasso_len_states",
        "lasso_len_edges",
        "winning_coalition_size",
        "winning_coalition",
    ]
    resume_mode = args.out.exists() and not args.restart
    skipped = 0
    done = set()
    existing_winners = {}
    existing_eve_verdicts = {}
    limit_ms = int(round(float(args.timeout) * 1000))
    family_cutoffs = {}
    if resume_mode:
        family_cutoffs = load_family_timeouts(args.out, args.problem, limit_ms=limit_ms)
        done = load_completed_games(args.out, args.problem, family_cutoffs)
        existing_winners = load_existing_winner_sets(args.out, args.problem)
        existing_eve_verdicts = load_existing_eve_verdicts(args.out, args.problem)
        skipped = len(done)
        if skipped:
            print(f"Resume mode: found {skipped} already recorded method row(s) in {args.out}")

    if resume_mode and args.out.stat().st_size > 0:
        with open(args.out, "r", newline="") as f:
            existing_header = next(csv.reader(f), [])
        missing = [name for name in header if name not in existing_header]
        if missing:
            print(
                f"Existing CSV lacks new columns {missing}; use --restart or choose a new --out.",
                file=sys.stderr,
            )
            sys.exit(2)
    else:
        with open(args.out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=header).writeheader()

    if not targets:
        print("No remaining cases to run.")
        return

    pending_method_rows = sum(
        1 for p in targets for method in ("eve", "mrs") if (p.name, method) not in done
    )
    print(
        f"Scanning {len(targets)} case(s) | pending_method_rows={pending_method_rows} | "
        f"problem={args.problem} | "
        f"eve_flags={format_flags(eve_flags) or '(none)'} | "
        "mrs_flags=--mrs -o for GR(1)-GR(1), --mrs -t -m otherwise, plus --winner-set W"
    )
    print(f"Results -> {args.out}")

    for idx, p in enumerate(targets, start=1):
        family = parse_experiment_family(p.name)
        scale = parse_scale_value(p.name)
        scale_label = args.scale_label or "scale"
        mrs_flags_base = mrs_flags_for_family(family)
        winner_set = existing_winners.get(p.name, "")
        eve_verdict = existing_eve_verdicts.get(p.name, "")

        # Step 1 of the protocol: record EVE's standard run, and read the winner
        # set W out of it. MRS is pinned to that same W below, so both rows
        # describe the same payoff vector.
        if (p.name, "eve") not in done:
            # Skip sizes past this family's recorded timeout: the runtime curves
            # are monotone in practice, so a larger instance would only spend the
            # timeout again. The row is still written, as status=skipped, to keep
            # the CSV a complete record of what was attempted.
            cutoff_scale = family_cutoffs.get(("eve", family)) if family else None
            if family and cutoff_scale is not None and scale >= 0 and scale > cutoff_scale:
                row = row_from_run(
                    p, family, scale, scale_label, args.problem, "eve", eve_flags, "",
                    {"status": "skipped", "returncode": "", "time_ms": -1},
                    {
                        "verdict": -1,
                        "kripke_states": -1,
                        "kripke_edges": -1,
                        "gpar_states": -1,
                        "gpar_edges": -1,
                        "satisfied": -1,
                    },
                )
                write_row(args.out, header, row)

                fam = row["family"] or "?"
                print(
                    f"[{idx}/{len(targets)}] eve {p.name} | {fam} | {scale_label}={row['scale']} | "
                    f"t=-1ms | verdict=-1 | GPar=-1/-1 | "
                    f"status=skipped (timeout cutoff {scale_label}>{cutoff_scale})"
                )
            else:
                run = run_case(p, args.problem, eve_flags, timeout_s=args.timeout, solver_python=args.solver_python)
                stdout = run["stdout"]
                stderr = run["stderr"]
                # A run that reached the limit counts as a timeout even if the
                # subprocess happened to exit first: its measurement is not a
                # usable data point either way.
                over_limit = (
                    run.get("timed_out", 0) == 1
                    or run.get("status") == "timeout"
                    or run.get("time_ms", 0) >= limit_ms
                )
                if over_limit and family and scale >= 0:
                    key = ("eve", family)
                    prev = family_cutoffs.get(key)
                    family_cutoffs[key] = scale if prev is None else min(prev, scale)

                # Only a clean, in-budget run yields measurements; everything
                # else is recorded with the -1 sentinel throughout, so a reader
                # cannot mistake a timeout for a fast run.
                meta = parse_meta(stdout) if run.get("status") == "ok" and not over_limit else {}
                if over_limit:
                    run["status"] = "timeout"
                    run["time_ms"] = -1
                    meta = {
                        "verdict": -1,
                        "kripke_states": -1,
                        "kripke_edges": -1,
                        "gpar_states": -1,
                        "gpar_edges": -1,
                        "satisfied": -1,
                    }
                elif run.get("status") == "error":
                    run["time_ms"] = -1
                    meta.update(
                        {
                            "verdict": "ERROR",
                            "kripke_states": -1,
                            "kripke_edges": -1,
                            "gpar_states": -1,
                            "gpar_edges": -1,
                            "satisfied": -1,
                        }
                    )
                else:
                    eve_winner_set = winner_token_from_meta(meta)
                    if eve_winner_set:
                        winner_set = eve_winner_set
                        existing_winners[p.name] = winner_set
                    elif not winner_set:
                        fallback_winner_set = default_winner_set_for_case(
                            p, str(meta.get("verdict", "")).upper()
                        )
                        if fallback_winner_set:
                            winner_set = fallback_winner_set
                            existing_winners[p.name] = winner_set

                row = row_from_run(
                    p, family, scale, scale_label, args.problem, "eve", eve_flags, winner_set, run, meta
                )
                eve_verdict = str(row["verdict"] or "").upper()
                if eve_verdict:
                    existing_eve_verdicts[p.name] = eve_verdict
                write_row(args.out, header, row)

                fam = row["family"] or "?"
                print(
                    f"[{idx}/{len(targets)}] eve {p.name} | {fam} | {scale_label}={row['scale']} | "
                    f"W={row['fixed_winner_set'] or '?'} | t={row['time_ms']}ms | "
                    f"verdict={row['verdict'] or '?'} | GPar={row['gpar_states']}/{row['gpar_edges']} | "
                    f"status={run['status']} rc={run['returncode']}"
                )

                if args.show_output:
                    if stdout:
                        print(stdout.strip())
                    if stderr:
                        print(stderr.strip(), file=sys.stderr)
        else:
            if not winner_set:
                winner_set = existing_winners.get(p.name, "")
            if not winner_set:
                fallback_winner_set = default_winner_set_for_case(p, eve_verdict)
                if fallback_winner_set:
                    winner_set = fallback_winner_set
                    existing_winners[p.name] = winner_set

        if (p.name, "mrs") in done:
            continue

        cutoff_scale = family_cutoffs.get(("mrs", family)) if family else None
        if family and cutoff_scale is not None and scale >= 0 and scale > cutoff_scale:
            skip_flags = [*mrs_flags_base]
            if winner_set:
                skip_flags.extend(["--winner-set", winner_set])
            row = row_from_run(
                p, family, scale, scale_label, args.problem, "mrs", skip_flags, winner_set,
                {"status": "skipped", "returncode": "", "time_ms": -1},
                {
                    "verdict": -1,
                    "kripke_states": -1,
                    "kripke_edges": -1,
                    "gpar_states": -1,
                    "gpar_edges": -1,
                    "satisfied": -1,
                },
            )
            write_row(args.out, header, row)
            fam = row["family"] or "?"
            print(
                f"[{idx}/{len(targets)}] mrs {p.name} | {fam} | {scale_label}={row['scale']} | "
                f"W={winner_set or '?'} | t=-1ms | verdict=-1 | GPar=-1/-1 | "
                f"status=skipped (timeout cutoff {scale_label}>{cutoff_scale})"
            )
            continue

        # EVE answered NO: no equilibrium outcome satisfies the query, so there
        # is no witness for MRS to minimise. Record the row and move on rather
        # than paying for a run whose answer is already known.
        if not winner_set and eve_verdict == "NO":
            run = {"status": "no_winner_set", "returncode": "", "time_ms": -1}
            meta = {
                "verdict": "NO",
                "kripke_states": -1,
                "kripke_edges": -1,
                "gpar_states": -1,
                "gpar_edges": -1,
                "satisfied": 0,
            }
            row = row_from_run(
                p, family, scale, scale_label, args.problem, "mrs", mrs_flags_base, "", run, meta
            )
            write_row(args.out, header, row)
            print(f"[{idx}/{len(targets)}] mrs {p.name} | EVE verdict=NO; skipped")
            continue

        # Fallback discovery. The EVE row above normally supplies W, but it may
        # not have run in this session (resume mode), and default_winner_set_for_case
        # only covers the client-server inputs. A plain CRS run -- no --mrs, so
        # EVE's own selection policy applies -- provides one.
        if not winner_set:
            discovery = run_case(p, "s", [], timeout_s=args.timeout, solver_python=args.solver_python)
            discovery_meta = parse_meta(discovery["stdout"]) if discovery.get("status") == "ok" else {}
            winner_set = winner_token_from_meta(discovery_meta)
            if winner_set:
                existing_winners[p.name] = winner_set
            print(
                f"[{idx}/{len(targets)}] winner {p.name} | "
                f"W={winner_set or '?'} | status={discovery.get('status')} rc={discovery.get('returncode')}"
            )
            if args.show_output:
                if discovery.get("stdout"):
                    print(discovery["stdout"].strip())
                if discovery.get("stderr"):
                    print(discovery["stderr"].strip(), file=sys.stderr)

        if not winner_set:
            run = {"status": "no_winner_set", "returncode": "", "time_ms": -1}
            meta = {
                "verdict": -1,
                "kripke_states": -1,
                "kripke_edges": -1,
                "gpar_states": -1,
                "gpar_edges": -1,
                "satisfied": -1,
            }
            row = row_from_run(
                p, family, scale, scale_label, args.problem, "mrs", mrs_flags_base, "", run, meta
            )
            write_row(args.out, header, row)
            print(f"[{idx}/{len(targets)}] mrs {p.name} | no winner set discovered; skipped")
            continue

        # Step 3: run MRS pinned to EVE's winner set.
        mrs_flags = [*mrs_flags_base, "--winner-set", winner_set]
        run = run_case(p, args.problem, mrs_flags, timeout_s=args.timeout, solver_python=args.solver_python)
        stdout = run["stdout"]
        stderr = run["stderr"]
        over_limit = (
            run.get("timed_out", 0) == 1
            or run.get("status") == "timeout"
            or run.get("time_ms", 0) >= limit_ms
        )
        if over_limit and family and scale >= 0:
            key = ("mrs", family)
            prev = family_cutoffs.get(key)
            family_cutoffs[key] = scale if prev is None else min(prev, scale)

        meta = parse_meta(stdout) if run.get("status") == "ok" and not over_limit else {}
        if over_limit:
            run["status"] = "timeout"
            run["time_ms"] = -1
            meta = {
                "verdict": -1,
                "kripke_states": -1,
                "kripke_edges": -1,
                "gpar_states": -1,
                "gpar_edges": -1,
                "satisfied": -1,
            }
        elif run.get("status") == "error":
            run["time_ms"] = -1
            meta.update(
                {
                    "verdict": "ERROR",
                    "kripke_states": -1,
                    "kripke_edges": -1,
                    "gpar_states": -1,
                    "gpar_edges": -1,
                    "satisfied": -1,
                }
            )

        row = row_from_run(
            p, family, scale, scale_label, args.problem, "mrs", mrs_flags, winner_set, run, meta
        )
        write_row(args.out, header, row)

        fam = row["family"] or "?"
        print(
            f"[{idx}/{len(targets)}] mrs {p.name} | {fam} | {scale_label}={row['scale']} | "
            f"W={winner_set} | t={row['time_ms']}ms | verdict={row['verdict'] or '?'} | "
            f"GPar={row['gpar_states']}/{row['gpar_edges']} | status={run['status']} rc={run['returncode']}"
        )

        if args.show_output:
            if stdout:
                print(stdout.strip())
            if stderr:
                print(stderr.strip(), file=sys.stderr)


if __name__ == "__main__":
    main()
