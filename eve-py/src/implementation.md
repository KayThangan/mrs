# Source map (`eve-py/src/`)

Where each part of the *Minimal Rational Synthesis* paper lives in the code. Every
module carries a docstring explaining its role and citing the construction it
implements; this file is the index into those docstrings.

## Algorithm 1, line by line

```
Input:  game G, E-Nash/CRS objective phi, winner set W
1: construct the product graph H_W
2: compute punishing regions Pun_l for all l in N \ W
3: restrict H_W to the punishing-secure graph  hat{H}_W
4: eta <- shortest accepting lasso of hat{H}_W, or _|_ if none
5: return eta
```

| Line | Automata route (LTL--LTL, GR(1)--LTL) | Native route (GR(1) goals) |
|---|---|---|
| 1 | `gltl2gpar.convertG` / `convertG_cgs` | `gr1_native_solver.build_native_gr1_product` |
| 2 | `generatepun.compute_pun` (PGSolver parity game) | `generatepun.compute_pun_gr1` (Streett/Rabin, polynomial) |
| 3 | `utils.compute_secure_edge_set_for_loser` + `utils.build_GPar_L_from_intersections` | `gr1_native_solver._compute_secure_edge_set_for_loser` + `build_native_GPar_L_from_intersections` |
| 4 | `direct_lasso` / `pbls` / `pbls_opt` / `bruteforce_lasso_bfs` | same, driven by `_solve_existence_on_candidate` |
| loop | `crs.crs`, `enash.enash` | `gr1_native_solver._run_native_gr1_core` |

## Paper section to module

| Paper | Module |
|---|---|
| Preliminaries — arenas, RMG/CGS inputs | `parsrml`, `srmlutil`, `arena2kripke` (RMG), `srml2lts` (CGS) |
| Preliminaries — GR(1) fragment | `gr1` (`is_gr1` fixes the Case of every run) |
| The MRS Problem — product H_W | `gltl2gpar`, `gr1_native_solver`, `utils.graph_product` |
| Definition 2 — Pun_l, Sec_l, hat{H}_W | `generatepun`, `streett_game`, `gr1_game`, `utils` |
| Definition 3 / 4 — MRS-Out, MRS-D | `crs.crs`, `gr1_native_solver.crs_gr1_native` |
| Theorem 1 — correctness, product-relative minimality | punishment payload in `generatepun`, `utils.write_strategy_certificate` |
| Theorem 2 — LTL--LTL, theta_W and 2EXPTIME | `crs._theta_formula_for_winner_set`, `nbw2dpw`, `ltl2nbw`, `ltl2nbw_tight` |
| Theorem 3 — GR(1)--LTL, PSPACE | `gr1_native_solver._product_with_nbw`, `_shortest_gr1_ltl_fair_lasso*` |
| Theorem 4 — GR(1)--GR(1), NP | `gr1_native_solver._product_with_spec_gr1`, `pbls_opt` |
| Remark 1 — minimality is product-relative | `ltl2nbw_tight`, `_streett_graph_reduce_quotient`, `_minimise_lasso_by_valuation` |
| Implementation — exact lasso procedures | `direct_lasso` (Büchi, fair), `pbls_opt` (OPT-MaxSAT), `pbls` (SAT), `bruteforce_lasso_bfs` (baseline) |
| Evaluation — tables and figures | `log_ynot_experiments`, `plot_scaling` |

## Exact procedure per fragment

Selected automatically under `-mrs` when no backend flag is given
(`-p`/`-o`/`-b` override; `-t`/`-m` only change automaton construction):

| Case | Backend | Why |
|---|---|---|
| `LTL-LTL` | shortest Büchi-lasso search, `direct_lasso.shortest_fair_lasso` | theta_W gives one Büchi condition, so the search is polynomial |
| `GR(1)-LTL` | fair-lasso search with obligation masks, `direct_lasso` / on-the-fly arrays | players stay native, only the query is translated and never determinised |
| `GR(1)-GR(1)` | RC2 OPT-MaxSAT, `pbls_opt.opt_maxsat_min_lasso` | graph is polynomial, but covering several recurrence obligations is NP-hard |

### Reproducing the reported witness lengths

The evaluation runs MRS on the **compact** product construction, so `-m` (Spot
"small") or `-t` (tight Büchi) is part of the reproduction command, not an
optional extra:

```bash
python main.py s ../experiments/client-server -mrs -m --winner-set 0,1
```

Without it the plain `ltl2ba` automaton induces a larger product-lasso space and
a longer optimum — 4 edges rather than 3 on the client-server example. That is
Remark 1 in the paper (minimality is relative to the chosen product
construction), and it is the difference between the `Std.` and `Compact` columns
of the results tables.

## Not part of MRS

`ynot` and `arg/` implement the WHY-NOT and dialogical explanation facilities;
`ply/` is the vendored parser generator and `parsetab.py` is generated from it.
None of the reported measurements go through these.

## Runtime dependencies

`ltl2ba` (`../ltl2ba/ltl2ba`) and PGSolver (`../pgsolver/bin/pgsolver`) are invoked
as external binaries. PGSolver is needed for punishment whenever a player goal is
in full LTL; models whose goals are all GR(1) use the native Streett/Rabin solver
instead and do not need it. `generatepun` writes its PGSolver input into
`../temp/`, which is scratch space and is created on demand.

Spot and the vendored Tightener under `../tightener_artifact/` are optional, used
only by `-m` / `-t`, and fall back to `ltl2ba` when unavailable.

### Building PGSolver

`eve-py/pgsolver/` is gitignored, so a fresh checkout has only `pgsolver.zip`;
unpack it in `eve-py/` and build with OPAM (PGSolver 4.3 builds fine on the
OCaml 4.14 switch):

```bash
opam install ocamlbuild ocamlfind ounit TCSLib extlib ocaml-sat-solvers minisat
eval $(opam env)
cd eve-py/pgsolver && ocaml setup.ml -configure && ocaml setup.ml -build
```

This produces `bin/pgsolver` (a symlink into `_build/`). The deprecation warnings
about `Stdlib.Stream` during the build are expected and harmless.

## Winner sets

`--winner-set` fixes the input W of MRS (Definition 3) and therefore requires
`-mrs`, which in turn applies only to the existential queries `e` and `s`. Every
other configuration determines the winner sets itself: `a` quantifies universally
over them, `n` asks whether any is realisable, and `e`/`s` without `-mrs` enumerate
them largest-first. Passing `--winner-set` outside MRS mode prints a warning and is
ignored rather than silently changing the question being answered.
