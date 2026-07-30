# -*- coding: utf-8 -*-
r"""Command-line entry point and pipeline driver for EVE + Minimal Rational Synthesis.

This module wires together the five stages described under "Implementation and
Reproduction / Recreating MRS" in the paper's supplementary material:

  1. Parse the SRML/RML model into a finite concurrent arena
     (`parsrml` -> `arena2kripke` for RMGs, `srml2lts` for CGSs).
  2. Syntactically classify the player goals and the queried specification as
     LTL--LTL, GR(1)--LTL or GR(1)--GR(1) (`gr1.is_gr1`). This class is the
     "Case" column of the paper's evaluation tables and it selects both the
     product construction and the exact lasso procedure.
  3. Build the temporal equilibrium product for theta_W
     (`gltl2gpar.convertG`/`convertG_cgs` on the automata route, or
     `gr1_native_solver.build_native_gr1_product` on the native GR(1) route).
  4. Solve, per loser, that loser's own sequentialised unilateral-deviation
     game and keep only punishing-secure transitions (`generatepun`, `utils`).
  5. Search the restricted graph with the fragment-specific exact procedure
     (`direct_lasso`, `pbls`, `pbls_opt`, `bruteforce_lasso_bfs`).

Queries (Definition 1 in the paper): 'e' = E-Nash, 'a' = A-Nash,
'n' = non-emptiness, 's' = Cooperative Rational Synthesis. Passing `-mrs`
turns E-Nash and CRS from decision procedures into the MRS output problem
(Definition 3): return a *shortest* equilibrium-outcome witness rather than
an arbitrary one.

Backend defaults follow the "Implementation" section's table of exact lasso
procedures. With `-mrs` and no explicit backend flag:

    LTL--LTL     -> direct shortest Buchi-lasso search      (`direct_lasso`)
    GR(1)--LTL   -> native fair-lasso search, obligation masks (`direct_lasso`)
    GR(1)--GR(1) -> RC2 OPT-MaxSAT                          (`pbls_opt`)

`-p`, `-o` and `-b` override this and are also how the paper's baseline
columns are produced; `-t`/`-m` only change automaton construction.

Inter-module flags are passed through single-character files in the working
directory (`mrs_flag`, `direct_lasso_flag`, ...) rather than globals, because
the solver modules are imported by several different entry points.
"""

from parsrml import *
from igraph import Graph
from arena2kripke import *
from srml2lts import *
import time, sys, getopt, os
from ltl2nbw import *
from ltl2nbw_tight import ltl2nbw_tight
from nbw2dpw import *
from gltl2gpar import convertG, drawGPar, convertG_cgs
from utils import *
from nonemptiness import *
from enash import *
from anash import *
from crs import *
from gr1 import is_gr1, strengthen_gr1
from gr1_streett import build_gr1_streett_game
from gr1_game import build_gr1_product_game
from streett_game import owners_from_itd, streett1_winning
from gltl2gpar import sequencer_cgs_single, sequencer_rmg_single
from gr1_native_solver import (
    build_native_gr1_product,
    enash_gr1_native,
    anash_gr1_native,
    nonemptiness_gr1_native,
    crs_gr1_native,
)


def print_performance(perfConstruction, perfParser, perfPGSolver, empCheck, GPar_v, GPar_e, TTPG_vmax, TTPG_emax,
                      q_flag):
    r"""Print the per-phase timing and size breakdown used by the paper's tables.

    The phases correspond to the columns of Table 2: parser, product-graph
    construction, punishment (PGSolver) time, and the solve stage that
    contains the restriction and the lasso search. `GPar_v`/`GPar_e` are the
    Product Graph column; `TTPG_vmax`/`TTPG_emax` are the largest
    sequentialised deviation game built for any single loser.
    """
    problem = ["E-Nash", "A-Nash", "Membership", "Non-Emptiness", "CRS"]
    print('Parser Performance (milisecond)', perfParser)
    print('GPar Construction Performance (milisecond)', perfConstruction)
    print('PGSolver Performance (milisecond)', perfPGSolver)
    print(problem[q_flag - 1] + ' performance (milisecond)', empCheck)
    print('Total performance (milisecond)', perfParser + perfConstruction + perfPGSolver + empCheck)
    print('GPar states', GPar_v)
    print('GPar edges', GPar_e)
    print('Max TTPG states', TTPG_vmax)
    print('Max TTPG edges', TTPG_emax)


def printhelp():
    r"""Usage text for the CLI, including the MRS flags.

    The backend defaults documented here are the fragment-sensitive exact
    procedures of the paper's "Implementation" section: direct Buchi search
    for LTL--LTL, native fair-lasso search for GR(1)--LTL, and OPT-MaxSAT for
    GR(1)--GR(1).
    """
    print("usage: main.py [problem] [path/name of the file] [options]\n")
    print("List of problems:")
    print("a \t Solve A-Nash")
    print("e \t Solve E-Nash")
    print("n \t Solve Non-Emptiness")
    print("s \t Solve Cooperative Rational Synthesis")
    print("\nList of optional arguments:")
    print("-d \t Draw the structures")
    print("-v \t verbose mode")
    print("-p \t use PBLS (SAT-based minimal lasso)")
    print("-o \t use OPT-MAXSAT (incremental lexicographic shortest lasso)")
    print("-b \t use brute-force minimal lasso (base case)")
    print("-c \t output constructive strategy certificate (on-lasso actions + punishment strategies)")
    print("-t \t use deterministic tight NBW construction")
    print("-m \t use Spot \"small\" automata (smaller, correct; tightness not guaranteed)")
    print("-t -m \t use tight product reduction with Spot \"small\" automata")
    print("-mrs \t enable Minimal Rational Synthesis mode for E-Nash/CRS")
    print("--winner-set W \t fix the MRS winner set (requires -mrs; indices or module names, e.g. 0,2 or alice,bob)")
    print("--no-small \t disable Spot \"small\" automata (use ltl2ba baseline)")
    print("\nMRS mode (E-Nash/CRS):")
    print("  For E-Nash ('e') and CRS ('s'), '-mrs' enables the full Minimal Rational Synthesis")
    print("  pipeline (secure-edge restriction + global shortest-lasso search). If no lasso")
    print("  backend is selected, MRS uses the fragment-sensitive default: direct search for")
    print("  LTL--LTL and GR(1)--LTL, OPT-MaxSAT/SAT-RC2 for GR(1)--GR(1).")
    print("  MRS is defined for the existential queries only, so '-mrs' and '--winner-set'")
    print("  do not apply to 'a' or 'n'; those always determine the winner sets themselves,")
    print("  as do 'e' and 's' when run without '-mrs'.")
    print("  For native GR(1)--GR(1), '-t'/'-m' can reduce the GR(1) products,")
    print("  but the lasso backend remains OPT-MaxSAT unless another backend is explicit.")
    print("  For 'a' and 'n', '-t'/'-m' only affect automaton construction unless you also")
    print("  select a lasso backend (-p/-o/-b).")
    print("\n")
    sys.exit()


def main(argv):
    r"""Run one query on one model: parse, classify, construct, restrict, search.

    Stages, in the order they execute (see the module docstring for how they
    map onto "Recreating MRS" in the supplementary material):

      * flags -> single-character files, so that solver modules imported from
        several entry points observe the same configuration;
      * `yacc.parse` fills `modules` / `environment` / `propFormula`, and the
        presence of an `environment` module decides CGS (LTS arena) vs RMG
        (Kripke arena);
      * `is_gr1` on each goal and on the query fixes the fragment case, which
        selects `use_native_gr1` and, under `-mrs`, the default exact backend;
      * the query automaton is built only where it is needed -- skipped
        entirely for native GR(1) queries, and left nondeterministic (no
        `nbw2dpw` call) whenever a direct Buchi backend will consume it;
      * the arena is built before the query automaton so that the automaton's
        explicit alphabet can be restricted to valuations that actually occur
        in the arena rather than all 2^|AP| letters;
      * the query is dispatched to `enash` / `anash` / `nonemptiness` / `crs`,
        or to their `*_gr1_native` counterparts.
    """
    args_list = list(sys.argv)
    file_name = args_list[2]
    prob = str(args_list[1])
    q_flag = 0

    with open("verbose_flag", "w") as f:
        f.write("0")
    verbose = False

    with open("draw_flag", "w") as f:
        f.write("0")
    draw_flag = False

    with open("pbls_flag", "w") as f:
        f.write("0")
    pbls_flag = False

    with open("optmaxsat_flag", "w") as f:
        f.write("0")
    optmaxsat_flag = False

    with open("bruteforce_flag", "w") as f:
        f.write("0")
    bruteforce_flag = False

    with open("direct_lasso_flag", "w") as f:
        f.write("0")
    direct_lasso_flag = False

    with open("strategy_flag", "w") as f:
        f.write("0")
    strategy_flag = False

    with open("mrs_flag", "w") as f:
        f.write("0")
    mrs_flag = False

    fixed_winner_raw = ""

    tight_flag = False
    small_flag = False
    explicit_lasso_backend = False
    NBW_prop = None
    DPW_prop = None
    log_gpar_counts = os.environ.get("YNOT_LOG_GPAR_COUNTS", "0") == "1"
    log_phases = os.environ.get("YNOT_LOG_PHASES", "0") == "1"
    log_reductions = os.environ.get("YNOT_LOG_REDUCTIONS", "0") == "1"
    mrs_cli_flag = False

    # Python getopt treats "-mrs" as "-m -r -s"; accept the historical-looking
    # single-dash spelling explicitly and normalize it to a long option.
    argv = ["--mrs" if arg == "-mrs" else arg for arg in argv]

    try:
        opts, args = getopt.getopt(
            argv,
            "vdpbotmc",
            ["small", "no-small", "strategy", "mrs", "winner-set=", "fixed-winner-set="],
        )
    except getopt.GetoptError:
        printhelp()

    for o, a in opts:
        if o == "-d":
            with open("draw_flag", "w") as f:
                f.write("1")
                draw_flag = True
        elif o == "-v":
            with open("verbose_flag", "w") as f:
                f.write("1")
            verbose = True
        elif o == "-p":
            with open("pbls_flag", "w") as f:
                f.write("1")
            pbls_flag = True
            explicit_lasso_backend = True
        elif o == "-o":
            with open("optmaxsat_flag", "w") as f:
                f.write("1")
            optmaxsat_flag = True
            explicit_lasso_backend = True
        elif o == "-b":
            with open("bruteforce_flag", "w") as f:
                f.write("1")
            bruteforce_flag = True
            explicit_lasso_backend = True
        elif o in ("-c", "--strategy"):
            with open("strategy_flag", "w") as f:
                f.write("1")
            strategy_flag = True
        elif o == "-t":
            tight_flag = True
        elif o in ("-m", "--small"):
            small_flag = True
        elif o == "--mrs":
            mrs_cli_flag = True
        elif o in ("--winner-set", "--fixed-winner-set"):
            fixed_winner_raw = a
        elif o == "--no-small":
            small_flag = False
        else:
            print("ERROR: Undefined option")
            printhelp()

    # Full Minimal Rational Synthesis mode (secure-edge restriction + global shortest-lasso search)
    # applies to the existential queries: E-Nash ("e") and CRS ("s").
    # Keep -t/-m as automaton construction flags only.
    mrs_flag = bool(mrs_cli_flag and prob in ("e", "s"))
    with open("mrs_flag", "w") as f:
        f.write("1" if mrs_flag else "0")

    '''read and parse the file'''
    perfParser = 0.0
    start = time.time() * 1000
    if (yacc.parse(open(str(file_name)).read()) != False):
        perfParser = time.time() * 1000 - start
    if len(environment) != 0:
        cgsFlag = True
    else:
        cgsFlag = False

    perfConstruction = 0.0
    start = time.time() * 1000

    '''get the property formula for E/A-Nash'''
    try:
        pf = str(propFormula[0])
    except IndexError:
        pf = None

    # The parser records one alphabet entry per proposition *occurrence*;
    # deduplicate so downstream word-set enumerations are 2^|AP|, not 2^|occurrences|.
    for _i in range(len(PFAlphabets)):
        PFAlphabets[_i] = sorted(set(PFAlphabets[_i]))

    goal_formulas = [list(m[5])[0] for m in modules]
    goals_are_gr1 = all(is_gr1(g) for g in goal_formulas)
    spec_is_gr1 = (pf is not None) and is_gr1(pf)
    # The winner set is an *input* only to Minimal Rational Synthesis
    # (Definition 3): MRS is asked for a shortest witness realising a given W.
    # Every other query decides over all winner sets itself -- E-Nash and CRS
    # without -mrs enumerate them, A-Nash quantifies universally over them, and
    # non-emptiness asks whether any of them is realisable -- so fixing W there
    # would change the question being answered. Accept --winner-set only in MRS
    # mode and say so plainly when it is ignored.
    forced_winner_set = None
    try:
        forced_winner_set = parse_forced_winner_set(modules, fixed_winner_raw)
    except ValueError as ex:
        print(f"ERROR: {ex}")
        sys.exit(2)
    if forced_winner_set is not None and not mrs_flag:
        if prob in ("e", "s"):
            reason = "it applies to MRS mode only; add -mrs to fix the winner set"
        else:
            reason = f"MRS (and hence a fixed winner set) does not apply to '{prob}'"
        print(f"WARNING: ignoring --winner-set: {reason}.")
        forced_winner_set = None
    # Keep the legacy LTL-LTL path untouched; enable the native GR(1) path only for GR(1)-labelled workloads
    # (and always for GR(1)-GR(1)).
    # Preserve the existing LTL-LTL pipeline even if a benchmark instance happens to fall inside the GR(1) fragment.
    use_native_gr1 = goals_are_gr1 and ("ltl_ltl" not in str(file_name).lower())
    native_streett_mode = None
    if use_native_gr1:
        if small_flag:
            native_streett_mode = "small"
        elif tight_flag:
            native_streett_mode = "tight"

    if verbose:
        if goals_are_gr1 and spec_is_gr1:
            print("Detected formula type: GR(1) goals / GR(1) specification")
        elif goals_are_gr1 and not spec_is_gr1:
            print("Detected formula type: GR(1) goals / LTL specification")
        else:
            print("Detected formula type: LTL goals / LTL specification")
        if forced_winner_set is not None:
            print(f"Fixed winner set: {num2name(forced_winner_set, modules)} ({list(forced_winner_set)})")

    # In CRS+MRS mode, choose the complexity-aligned exact backend by default.
    # Explicit -o/-p/-b selections are preserved as validation/baseline backends.
    if mrs_flag and not explicit_lasso_backend:
        if (not goals_are_gr1) or (goals_are_gr1 and not spec_is_gr1):
            with open("direct_lasso_flag", "w") as f:
                f.write("1")
            direct_lasso_flag = True
        else:
            with open("optmaxsat_flag", "w") as f:
                f.write("1")
            optmaxsat_flag = True

    if log_gpar_counts:
        if goals_are_gr1 and spec_is_gr1:
            formula_setting = "GR(1)--GR(1)"
        elif goals_are_gr1:
            formula_setting = "GR(1)--LTL"
        else:
            formula_setting = "LTL--LTL"
        input_model = "CGS" if cgsFlag else "RMG"
        print(
            f"[FORMULA_TYPE] goals_gr1={int(goals_are_gr1)} "
            f"spec_gr1={int(spec_is_gr1)} setting={formula_setting}"
        )
        print(f"[INPUT_MODEL] model={input_model}")

    '''Build the arena first, so direct (non-determinising) query automata can
    restrict their explicit word sets to the valuation letters that occur in it.'''
    if cgsFlag:
        '''Concurrent Game uses LTS instead of KS'''
        M = (Arena2LTS(modules))
    else:
        '''RMG uses Kripke structure'''
        M = (Arena2Kripke(modules))

    updateLabM(M)
    print("Kripke states", M.vcount())
    print("Kripke edges", M.ecount())

    def _arena_letter_words(alph):
        r"""The valuation letters that actually occur in the arena.

        A query automaton consumed directly (never determinised) only ever sees
        these, so its explicit alphabet can be restricted to them instead of
        enumerating all 2^|AP| words. `nbw2dpw` needs the complete set, so this
        is applied only on the direct-backend paths.
        """
        alph_set = set(alph or [])
        words = set()
        for v in M.vs:
            try:
                val = v["label"][1]
            except Exception:
                val = []
            items = set(list(val) if val is not None else []) & alph_set
            words.add(tuple(sorted(items)))
        return words

    # Only restrict the query NBW's alphabet when it is used directly for
    # acceptance (never determinised): nbw2dpw needs the complete word set.
    nbw_words = None
    if direct_lasso_flag and (use_native_gr1 or mrs_flag) and len(PFAlphabets) > 0:
        nbw_words = _arena_letter_words(PFAlphabets[0])

    if prob == "e":
        if pf == None:
            print("No property formula input...")
        else:
            print("Checking E-Nash property formula: " + replace_symbols(pf))
        r'''need to add two players playing matching pennies with goal: \lnot \phi or (matching pennies goal)'''
        '''we can directly modify list modules by adding two players, can we?'''
        '''but the kripke structure will obviously change, is it a problem?'''
        q_flag = 1

        r'''convert \phi to NBW'''
        if use_native_gr1 and spec_is_gr1:
            DPW_prop = None
        else:
            if direct_lasso_flag and (use_native_gr1 or mrs_flag):
                # Direct Buchi backends never determinise the query.
                if small_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=True, words=nbw_words)
                elif tight_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=False, words=nbw_words)
                else:
                    NBW_prop = ltl2nbw(propFormula[0], PFAlphabets[0], words=nbw_words)
                DPW_prop = None
            else:
                if small_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=True)
                elif tight_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=False)
                else:
                    NBW_prop = ltl2nbw(propFormula[0], PFAlphabets[0])
                DPW_prop = nbw2dpw(NBW_prop, PFAlphabets[0])

        '''NEED TO BUILD DSW FROM DPW_prop'''

        '''add 2 MP players'''
    elif prob == "a":
        if pf == None:
            print("No property formula input...")
        else:
            print("Checking A-Nash property formula: " + replace_symbols(pf))

        r'''convert \phi to NBW'''
        if use_native_gr1 and spec_is_gr1:
            DPW_prop = None
        else:
            if small_flag:
                NBW_prop = ltl2nbw_tight('!(' + propFormula[0] + ')', PFAlphabets[0], use_small=True)
            elif tight_flag:
                NBW_prop = ltl2nbw_tight('!(' + propFormula[0] + ')', PFAlphabets[0], use_small=False)
            else:
                NBW_prop = ltl2nbw('!(' + propFormula[0] + ')', PFAlphabets[0])
            if use_native_gr1 and direct_lasso_flag:
                DPW_prop = None
            else:
                DPW_prop = nbw2dpw(NBW_prop, PFAlphabets[0])
        q_flag = 2
    elif prob == "n":
        print("Solving Non-Emptiness of " + file_name)
        DPW_prop = None
        q_flag = 4
    elif prob == "s":
        if pf == None:
            print("No property formula input...")
        else:
            print("Synthesising NE satisfying the formula: " + replace_symbols(pf))

        r'''convert \phi to NBW'''
        if use_native_gr1 and spec_is_gr1:
            DPW_prop = None
        else:
            if direct_lasso_flag and (use_native_gr1 or mrs_flag):
                # Direct Buchi backends never determinise the query.
                if small_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=True, words=nbw_words)
                elif tight_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=False, words=nbw_words)
                else:
                    NBW_prop = ltl2nbw(propFormula[0], PFAlphabets[0], words=nbw_words)
                DPW_prop = None
            else:
                if small_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=True)
                elif tight_flag:
                    NBW_prop = ltl2nbw_tight(propFormula[0], PFAlphabets[0], use_small=False)
                else:
                    NBW_prop = ltl2nbw(propFormula[0], PFAlphabets[0])
                DPW_prop = nbw2dpw(NBW_prop, PFAlphabets[0])
        q_flag = 5
    else:
        print("ERROR: Undefined problem")
        printhelp()

    if verbose and (goals_are_gr1 or spec_is_gr1) and not use_native_gr1:
        if goals_are_gr1:
            for idx, g in enumerate(goal_formulas):
                alph = list(modules[idx][6])
                g_strict = strengthen_gr1(g)
                sg, (E, C) = build_gr1_streett_game(M, g_strict, alph)
                print(f"GR(1) Streett game (goal {idx}) states {sg.vcount()} edges {sg.ecount()} E {len(E)} C {len(C)}")
        if spec_is_gr1 and pf is not None:
            alph = PFAlphabets[0] if len(PFAlphabets) > 0 else []
            sg, (E, C) = build_gr1_streett_game(M, pf, alph)
            print(f"GR(1) Streett game (spec) states {sg.vcount()} edges {sg.ecount()} E {len(E)} C {len(C)}")


    # for v in M.vs:
    #     print(v)
    # for e in M.es:
    #     print(M.vs[e.source], " --(", (e['direction']), ")--> ", M.vs[e.target])

    '''Draw the game arena and print the details'''
    if draw_flag:
        printArena(M, cgsFlag)
        drawM(M, cgsFlag)

    '''Don't need to do LTL2DPW conversion for native GR(1) goal pipeline'''
    if q_flag in [1, 2, 4, 5]:
        if use_native_gr1:
            if verbose:
                print("\n Build native GR(1) product arena (Streett monitors)...\n")
            GPar, _goal_infos_native = build_native_gr1_product(
                modules, M, cgsFlag, streett_mode=native_streett_mode, verbose=verbose
            )
            GPar_v = GPar.vcount()
            GPar_e = GPar.ecount()
            perfConstruction = time.time() * 1000 - start
        else:
            NBWs = Graph(directed=True)
            DPWs = Graph(directed=True)

            '''Convert NBWs to DPWs'''
            for m in modules:
                #        states = []
                goal_raw = list(m[5])[0]
                goal_for_dpw = strengthen_gr1(goal_raw) if is_gr1(goal_raw) else goal_raw
                if small_flag:
                    NBWs[list(m[1])[0]] = ltl2nbw_tight(goal_for_dpw, list(m[6]), use_small=True)
                elif tight_flag:
                    NBWs[list(m[1])[0]] = ltl2nbw_tight(goal_for_dpw, list(m[6]), use_small=False)
                else:
                    NBWs[list(m[1])[0]] = ltl2nbw(goal_for_dpw, list(m[6]))
                #           print list(m[5])[0],list(m[1])[0]
                NBWs[list(m[1])[0]]['goal'] = goal_for_dpw
                goal = goal_raw
                goal = replace_symbols(goal)
                print(list(m[1])[0], goal)
                #        print list(m[1])[0]
                DPWs[list(m[1])[0]] = nbw2dpw(NBWs[list(m[1])[0]], list(m[6]))
            #        for v in DPWs[list(m[1])[0]].vs:
            #            states.append(list(m[1])[0]+'-'+str(v.index))
            #        print states
            #        dpw_states[list(m[1])[0]]=states
            #    st_prod = stateprod(dpw_states,M)

            if not cgsFlag:
                if verbose:
                    print("\n Convert G_{LTL} to G_{PAR}...\n")
                GPar = convertG(modules, DPWs, M)

            else:
                if verbose:
                    print("\n Convert G_{LTL} to G_{PAR}...\n")
                GPar = convertG_cgs(modules, DPWs, M)

            # Tight product-graph reduction only in -t mode
            if tight_flag:
                before_v = GPar.vcount()
                before_e = GPar.ecount()
                start_reduction = time.time() * 1000
                GPar = reduce_product_game_graph(GPar)
                if verbose or log_reductions:
                    reduction_ms = time.time() * 1000 - start_reduction
                    print(
                        f"[Reduction/LTL] reduced GPar: "
                        f"states {before_v}->{GPar.vcount()}, edges {before_e}->{GPar.ecount()} "
                        f"({reduction_ms:.1f} ms)"
                    )

            GPar_v = GPar.vcount()
            GPar_e = GPar.ecount()

            # for v in GPar.vs:
            #     print(v)

            perfConstruction = time.time() * 1000 - start
    else:
        print("ERROR: Undefined problem")
        printhelp()

    # Add-on: solve 2-player Streett game (single pair) for GR(1) goals
    if goals_are_gr1 and verbose and not use_native_gr1:
        TTPG = Graph(directed=True)
        for idx, g in enumerate(goal_formulas):
            pl_name = list(modules[idx][1])[0]
            if cgsFlag:
                sequencer_cgs_single(idx, GPar, TTPG, modules)
            else:
                sequencer_rmg_single(idx, GPar, TTPG, modules)

            game = TTPG[pl_name]
            owners = owners_from_itd(game)

            def _base_idx_from_label(label):
                r"""Base product index carried in a sequentialised vertex label."""
                for x in label:
                    if isinstance(x, int):
                        return x
                return None

            def _action_profile_from_label(label):
                r"""Coalition action profile carried in an intermediate vertex label."""
                for x in label:
                    if isinstance(x, (set, frozenset, tuple, list)) and not isinstance(x, str):
                        return list(x)
                return []

            def _m_label_from_gpar(base_idx):
                r"""Arena valuation behind a product vertex, via its 'M-<index>' token."""
                if base_idx is None:
                    return []
                for item in GPar.vs[base_idx]["label"]:
                    if isinstance(item, str) and item.startswith("M-"):
                        midx = int(item.split("-")[1])
                        return list(M.vs[midx]["label"])
                return []

            def valuation_fn(v_idx):
                r"""Valuation of a game vertex, for the GR(1) monitor.

                Needed because the label layout differs between CGS and RMG products and
                between base and intermediate (deviation) vertices; the GR(1) product
                game takes this as a callback rather than assuming one layout.
                """
                v = game.vs[v_idx]
                if v["itd"]:
                    base_idx = _base_idx_from_label(v["label"])
                    if cgsFlag:
                        env_label = list(GPar.vs[base_idx]["val"]) if base_idx is not None else []
                        actions = _action_profile_from_label(v["label"])
                        return list(set(env_label).union(set(actions)))
                    return _m_label_from_gpar(base_idx)
                if cgsFlag:
                    if "val" in v.attributes() and v["val"] is not None:
                        return list(v["val"])
                    return []
                return _m_label_from_gpar(v_idx)

            alph = list(modules[idx][6])
            prod, (E, C) = build_gr1_product_game(game, g, alph, valuation_fn)
            owners_prod = [owners[v["game_state"]] for v in prod.vs]
            win_p1 = streett1_winning(prod, E, C, owners_prod, player=1)
            pun = set(range(prod.vcount())) - win_p1
            print(f"[GR1 Streett] {pl_name}: win_p1={len(win_p1)} pun={len(pun)}")

    if q_flag == 1:
        '''E-Nash'''
        empCheck = 0.0
        perfPGSolver = 0.0
        TTPG_vmax = 0
        TTPG_emax = 0
        start = time.time() * 1000
        if use_native_gr1:
            perfPGSolver, TTPG_vmax, TTPG_emax = enash_gr1_native(
                modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets, M,
                streett_mode=native_streett_mode, NBW_prop=NBW_prop,
                forced_winner_set=forced_winner_set,
            )
        else:
            theta_nbw_builder = None
            if small_flag:
                theta_nbw_builder = lambda formula, alph, words=None: ltl2nbw_tight(formula, alph, use_small=True, words=words)
            elif tight_flag:
                theta_nbw_builder = lambda formula, alph, words=None: ltl2nbw_tight(formula, alph, use_small=False, words=words)
            perfPGSolver, TTPG_vmax, TTPG_emax = enash(
                modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets[0], M,
                theta_nbw_builder=theta_nbw_builder,
                forced_winner_set=forced_winner_set,
            )
        empCheck = time.time() * 1000 - start
    elif q_flag == 2:
        '''A-Nash'''
        empCheck = 0.0
        perfPGSolver = 0.0
        TTPG_vmax = 0
        TTPG_emax = 0
        start = time.time() * 1000
        # A-Nash quantifies over every equilibrium outcome, so the winner set is
        # never supplied from outside: the solver enumerates the candidates
        # itself (smallest-first, since more losers means a smaller candidate
        # graph to search for a counterexample).
        if use_native_gr1:
            perfPGSolver, TTPG_vmax, TTPG_emax = anash_gr1_native(
                modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets, M,
                streett_mode=native_streett_mode, NBW_prop=NBW_prop,
            )
        else:
            perfPGSolver, TTPG_vmax, TTPG_emax = anash(
                modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets[0], M,
            )
        empCheck = time.time() * 1000 - start
    elif q_flag == 4:
        '''Solving Non-Emptiness'''
        empCheck = 0.0
        perfPGSolver = 0.0
        TTPG_vmax = 0
        TTPG_emax = 0
        start = time.time() * 1000
        if use_native_gr1:
            perfPGSolver, TTPG_vmax, TTPG_emax = nonemptiness_gr1_native(
                modules, GPar, draw_flag, cgsFlag, M, streett_mode=native_streett_mode
            )
        else:
            perfPGSolver, TTPG_vmax, TTPG_emax = nonemptiness(modules, GPar, draw_flag, cgsFlag, M)
        empCheck = time.time() * 1000 - start
    elif q_flag == 5:
        '''Solving Coop Rational Verification'''
        empCheck = 0.0
        perfPGSolver = 0.0
        TTPG_vmax = 0
        TTPG_emax = 0
        start = time.time() * 1000
        if use_native_gr1:
            perfPGSolver, TTPG_vmax, TTPG_emax = crs_gr1_native(
                modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets, M,
                streett_mode=native_streett_mode, NBW_prop=NBW_prop,
                forced_winner_set=forced_winner_set,
            )
        else:
            theta_nbw_builder = None
            if small_flag:
                theta_nbw_builder = lambda formula, alph, words=None: ltl2nbw_tight(formula, alph, use_small=True, words=words)
            elif tight_flag:
                theta_nbw_builder = lambda formula, alph, words=None: ltl2nbw_tight(formula, alph, use_small=False, words=words)
            perfPGSolver, TTPG_vmax, TTPG_emax = crs(
                modules,
                GPar,
                draw_flag,
                cgsFlag,
                pf,
                DPW_prop,
                PFAlphabets[0],
                M,
                theta_nbw_builder=theta_nbw_builder,
                forced_winner_set=forced_winner_set,
            )
        empCheck = time.time() * 1000 - start
    else:
        print("Undefined Problem!")
        printhelp()
        return True

    if log_gpar_counts:
        print('GPar states', GPar_v)
        print('GPar edges', GPar_e)

    if log_phases:
        print(f"[METRIC] parser_ms={perfParser}")
        print(f"[METRIC] gpar_build_ms={perfConstruction}")
        print(f"[METRIC] pgsolver_ms={perfPGSolver}")
        print(f"[METRIC] solve_stage_ms={empCheck}")
        print(f"[METRIC] total_ms={perfParser + perfConstruction + perfPGSolver + empCheck}")

    if (q_flag not in [6, 7, 8]) and verbose:
        print_performance(perfConstruction, perfParser, perfPGSolver, empCheck, GPar_v, GPar_e, TTPG_vmax, TTPG_emax,
                          q_flag)


if __name__ == "__main__":
    main(sys.argv[3:])
