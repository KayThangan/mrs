# Minimal Rational Synthesis

**Minimal Rational Synthesis (MRS)** is built as an extension of EVE for
temporal equilibrium analysis. The tool reads SRML/RML game models, decides
E-Nash and Cooperative Rational Synthesis (CRS), and — in MRS mode — returns a
*shortest* lasso witness for a selected winner set.

MRS is not a new equilibrium notion. It optimises the finite lasso certificate
`u v^omega`: for a fixed winner set `W` it builds the temporal equilibrium
product, removes the states and transitions from which a losing player would no
longer be punishable, and searches the restricted graph for a shortest accepting
lasso. The witness is minimal *relative to the constructed product*, so a
compact automaton can preserve correctness while changing the optimum
product-lasso length (Remark 1 in the paper). This is why the compact
construction is part of the reproduction command, not an optional speed-up.

---

## INSTALLATION

The tool runs on Linux/UNIX platforms and macOS. Windows users can use
[WSL Ubuntu](https://ubuntu.com/tutorials/install-ubuntu-on-wsl2-on-windows-10#1-overview).

### Prerequisites

1. Python 3.x
2. [OPAM](https://opam.ocaml.org/doc/Install.html) + [OCaml](https://ocaml.org/docs/install.html)
   4.03.0 or later (check with `ocaml --version`). To initialise OPAM:
   - `echo "y" | opam init`
   - ``eval `opam config env` ``
3. The [Cairo](https://cairographics.org/download/) system library, which
   `pycairo` builds against — only needed for `-d` (drawing)

Items 1 and 2 are system-level. The Python packages — including
[python-igraph](http://igraph.org/python/), `pycairo`, `networkx`, `lark`, and
[PySAT](https://pysathq.github.io/), which the `-p` and `-o` lasso backends and
therefore the GR(1)–GR(1) default require — come from `requirements.txt` below.

### Python environment

The Python dependencies are pinned in [`requirements.txt`](requirements.txt).
From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Spot and its `buddy` bindings are deliberately **not** in `requirements.txt` —
they are not distributed on PyPI and are installed separately (see *Compact
automata* below). This is also why `-t` and `-m` fall back rather than fail when
they are absent.

If you install Spot through Conda, create the Conda environment first and
install `requirements.txt` inside it instead of using `venv`.

### Configuration steps

1. Ensure all prerequisites are installed.
2. Navigate to the `eve-py` folder.
3. Run `./config.sh` (you may need `chmod +x config.sh` first).

`config.sh` rebuilds `ltl2ba`, unpacks `pgsolver.zip`, installs the OCaml
packages PGSolver needs, and builds `eve-py/pgsolver/bin/pgsolver`. Note that it
**deletes and rebuilds** any existing `eve-py/pgsolver/` and `eve-py/temp/`
directories. `deconfig.sh` reverses it.

To build PGSolver by hand instead:

```bash
cd eve-py
unzip pgsolver.zip
opam install ocamlbuild ocamlfind ounit TCSLib extlib ocaml-sat-solvers minisat
eval $(opam env)
cd pgsolver
ocaml setup.ml -configure
ocaml setup.ml -build
```

PGSolver 4.3 builds cleanly on an OCaml 4.14 switch; the `Stdlib.Stream`
deprecation warnings during the build are expected. PGSolver is only needed when
a player goal is in full LTL, because punishment is then solved as a parity
game — models whose goals are all GR(1) use the native Streett/Rabin solver
instead. If it is missing, the tool says so explicitly rather than failing with
a bare `FileNotFoundError`.

### Compact automata

- `-m` uses Spot "small" Büchi automata.
- `-t` uses the Tightener construction for tight Büchi automata.
- `-t -m` uses Spot's small automata plus the tight product-graph reduction.

Install Spot from the [official project](https://spot.lre.epita.fr) or Conda
Forge, and check the Python bindings are visible:

```bash
conda install -c conda-forge spot
python -c "import spot, buddy; print(spot.version())"
```

The `-t` route additionally uses the [Tightener](https://gitlab.com/mjankola/tightener)
of Jankola & Strejcek (2024), which this repository expects under
`eve-py/tightener_artifact/Tightener_project`. It is **not** bundled: it is
AGPL-3.0 and its artefact archive carries two ~2 GB Docker images, so
`eve-py/tightener_artifact/` is gitignored. Only `Tightener_project/` is needed
(~750 KB), so fetch it without the archives:

```bash
cd eve-py
git clone --depth 1 --filter=blob:none --no-checkout \
    https://gitlab.com/mjankola/tightener.git tightener_artifact
cd tightener_artifact
git sparse-checkout init --no-cone
git sparse-checkout set '/Tightener_project/*' '/LICENSE'
git checkout
```

The Tightener sources are used **unmodified**. Everything needed to drive them
from this pipeline lives in
[`eve-py/src/ltl2nbw_tight.py`](eve-py/src/ltl2nbw_tight.py), which imports
`Tighten_TBA` and `create_spot` as a library instead of invoking `Tightener.py`
on the command line, and then adapts the result:

- `copy_ap_of` restores the atomic propositions, because `create_spot` returns a
  fresh `twa_graph` that does not carry the source automaton's APs;
- `_merge_initial_states_spot` collapses the several initial states the tight
  construction can produce into the single initial state the rest of the
  pipeline assumes;
- `postprocess("BA", "SBAcc")` and `spot.reduce_direct_sim_sba` put the
  automaton into state-based acceptance and reduce it;
- `_spot_to_igraph_nbw` expands the symbolic BDD edge conditions into the
  explicit-word igraph automaton the product construction consumes.

If Spot or the Tightener is unavailable, both flags fall back to `ltl2ba` plus
the in-tree tightening pass in the same module (`tighten_nbw`: trim, then merge
simulation-equivalent states), so the pipeline still runs.

---

## Modelling Language

The tool uses the Simple Reactive Modules Language (SRML). The syntax guide is
available online at
[eve.cs.ox.ac.uk/pubs/srml_syntax_guide.pdf](https://eve.cs.ox.ac.uk/pubs/srml_syntax_guide.pdf).

A model is a list of `module` blocks — each declaring the variables it controls,
its `init` and `update` guarded commands (`guard ~> assignment`), and its
temporal `goal` — followed by a `property` block holding the queried
specification. Comments run from `--` to the end of the line. Every benchmark in
`eve-py/experiments/` carries a header comment describing its scenario, arena,
player goals, and what it is meant to test;
[`eve-py/experiments/README.md`](eve-py/experiments/README.md) is the index.

---

## How to use

From inside the `eve-py/src` folder:

```bash
python main.py [problem] [path/name of the file] [options]
```

### Problems

| | |
|---|---|
| `e` | Solve E-Nash |
| `a` | Solve A-Nash |
| `n` | Solve Non-Emptiness |
| `s` | Solve Cooperative Rational Synthesis |

### Options

| | |
|---|---|
| `-mrs` | Enable Minimal Rational Synthesis for `e` and `s` |
| `--winner-set W` | Fix the winner set (requires `-mrs`); module names, e.g. `p1,p2`, or the equivalent indices `0,1` |
| `-m` | Spot "small" automata |
| `-t` | Tight Büchi automata / tight product reduction |
| `-p` | PBLS SAT lasso backend |
| `-o` | OPT-MaxSAT lasso backend |
| `-b` | Brute-force lasso search (baseline) |
| `-c` | Emit a constructive strategy certificate |
| `-d` | Draw the structures |
| `-v` | Verbose output |

MRS is defined for the *existential* queries only, so `-mrs` and `--winner-set`
apply to `e` and `s`. A-Nash quantifies universally over equilibrium outcomes
and non-emptiness asks whether any winner set is realisable, so both determine
the winner sets themselves — as do `e` and `s` when run without `-mrs`. Passing
`--winner-set` outside MRS mode prints a warning and is ignored rather than
silently changing the question being answered.

With `-mrs` and no explicit backend flag, the exact search procedure is chosen
by fragment:

| Player goals | Query | Default MRS procedure |
|---|---|---|
| LTL | LTL | shortest Büchi-lasso graph search |
| GR(1) | LTL | native fair-lasso search with obligation masks |
| GR(1) | GR(1) | RC2 OPT-MaxSAT |

The fragment is decided by the *shape* of the stored formulas, not by the file
name: a query such as `(G F s1) and (G F s2)` is a conjunction of recurrences
rather than a GR(1) implication, so it is handled as an LTL query.

### Explanation queries

Run **without** `-mrs`, the `s` query keeps EVE's interactive explanation
prompts after reporting a witness:

1. `Investigate the new lasso (Y/N):` — the Dialogical Explanation.
2. `Ask WHY_NOT query (Y/N):` — the Contrastive Explanation.

Answering `Y` to the first asks for an LTL formula and reports whether the
current lasso satisfies it (grammar in `dialog.pdf`). Answering `Y` to the
second lets you edit `dfa_lasso.txt` in the `src` folder and press Enter; the
tool then reports whether your strategy profile is a valid CRS solution and, if
not, why — either it is not a Nash equilibrium, or it does not satisfy the
property.

In `-mrs` mode the tool reports the minimal witness and returns without
prompting, so batch runs need no piped input.

---

## Running the Client-Server Example

The SRML model is `eve-py/experiments/client-server`: two clients each either
request service or stay silent, the dispatcher grants a lone request, denies
simultaneous requests, and commits to an absorbing indefinite-service state if
one client requests twice in a row. The query is `! G s0` — the dispatcher must
not stay idle forever.

### Example 1 — EVE's standard witness

```bash
cd eve-py/src
python main.py s ../experiments/client-server
```

EVE reports that the property is satisfiable and returns a witness:

```
######## Transition Profile ########

0  --( ['a1'] )-->  1
1  --( ['a2'] )-->  5
5  --( ['a1'] )-->  7
7  --( ['a2'] )-->  5
############################################################

LASSO: [0, 1, 5, 7, 5]
LASSO LENGTH (edges): 4
PREFIX: [0, 1, 5]
CYCLE PATH: [5, 7, 5]
```

The lasso carries a superfluous state: it is a certificate of existence, not a
shortest certificate.

### Example 2 — the MRS witness

```bash
cd eve-py/src
python main.py s ../experiments/client-server -mrs -m --winner-set p1,p2
```

For the same winner set `W = {p1, p2}`, MRS returns:

```
>>> YES, the property  !  G s0 is satisfied in some NE <<<
Winning Coalition ['p1', 'p2']

######## Vertex List ########

state: 0 | val: ['s0']
state: 1 | val: ['s1']
state: 2 | val: ['s2']
state: 1 | val: ['s1']
############################################################


######## Transition Profile ########

0  --( ['a1'] )-->  1
1  --( ['a2'] )-->  2
2  --( ['a1'] )-->  1
############################################################

LASSO: [0, 1, 2, 1]
LASSO LENGTH (edges): 3
[DIRECT_BUCHI] FOUND fixed-W minimal lasso | prefix=2 loop=2
PREFIX: [0, 1]
CYCLE PATH: [1, 2]
```

The projection is `s0 (s1 s2)^omega` — exactly the length-3 witness of Example 1
in the paper, against EVE's length-4 lasso for the same winner set.

**The `-m` matters.** Without a compact construction the plain `ltl2ba`
automaton induces a larger product-lasso space, and MRS returns an optimum of 4
edges: genuinely optimal for *that* product, but not the number in the paper's
tables. This is Remark 1, and it is the difference between the `Std.` and
`Compact` columns of the results tables.

### Other fragments

```bash
# GR(1) goals, LTL query
python main.py s ../experiments/client-server-gr1-goals-ltl-spec.rml -mrs -t -m --winner-set p1,p2

# GR(1) goals, GR(1) query (native route, OPT-MaxSAT)
python main.py s ../experiments/data_center_gr1_gr1.rml -mrs -o
```

---

## Reproducing the Experiments

The fixed benchmark inputs are under `eve-py/experiments/`. The paper's protocol
is fixed-winner-set, which is what makes the comparison fair:

1. Run EVE once to discover the winner set `W`.
2. Rerun EVE, the compact exact-enumeration baseline, and MRS with that same
   `--winner-set W`.
3. Compare witness length `|u| + |v|` in edges, graph sizes, and median runtime.

The experiment logger runs the full comparison over the fixed benchmarks:

```bash
python eve-py/src/log_ynot_experiments.py
```

The scaling sweeps behind the runtime figure are:

```bash
# agent-count axis
python eve-py/src/test_scaling.py --root ../experiments/client_server_scaling

# property-length axis
python eve-py/src/test_formula_scaling.py --root ../experiments/client_server_formula_scaling
```

Both are "batteries included": edit the `CONFIG` block at the top of either
script and run it with no arguments, or override any setting with a CLI flag.
Both are resumable — an existing CSV is read back and already-recorded rows are
not repeated unless `--restart` is given. In the CSV, `time_ms == -1` marks a row
that produced no measurement: a timeout, an error, or a case skipped after an
earlier timeout in the same family.

Runtime is machine-sensitive; graph sizes and lasso lengths are the better
structural checks.

---

## Repository Layout

| Path | Contents |
|---|---|
| `eve-py/src/` | Implementation and command-line entry point |
| `eve-py/src/implementation.md` | Map from the paper's definitions, Algorithm 1, and complexity cases to code modules |
| `eve-py/experiments/` | Benchmark models and generated scaling suites |
| `eve-py/experiments/README.md` | Catalogue of the benchmark inputs |
| `eve-py/ltl2ba/` | Bundled LTL-to-Büchi translator used by the baseline route |
| `eve-py/pgsolver.zip` | Bundled PGSolver archive; build output is not tracked |
| `eve-py/tightener_artifact/` | Tight Büchi construction used by `-t`; not tracked — fetched separately, see above |
| `eve-py/src/ltl2nbw_tight.py` | Adapter from the Tightener/Spot output to this pipeline's automaton form |
| `dialog.md` / `dialog.pdf` | EVE explanation-query syntax notes |

Every module in `eve-py/src/` carries a docstring stating its role and citing
the construction it implements; `implementation.md` is the index into those.

## License

This repository is shared under the terms in `LICENSE`. External tools keep
their own licences; check Spot, PGSolver, ltl2ba, and Tightener before
redistributing bundled or locally downloaded copies.
