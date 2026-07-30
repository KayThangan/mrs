# -*- coding: utf-8 -*-
r"""E-Nash: does *some* Nash equilibrium outcome satisfy the queried formula?

This is the existential rational-verification query of Definition 1, and it
shares its construction with CRS -- the two differ only in how the query
formula is read (a property to verify vs. a specification to synthesise
against). The MRS pipeline is identical to `crs.crs`: fix a winner set W,
compute each loser's punishing region, keep only punishing-secure edges, and
search the restricted graph for a shortest accepted lasso (Algorithm 1).

The theta_W Buchi route is shared with `crs` via
`_solve_ltl_ltl_theta_candidate`; see `crs` for the construction and its
justification.
"""

from utils import *
from gltl2gpar import drawGPar,sequencer_rmg_single,sequencer_cgs_single
from generatepun import compute_pun, compute_pun_gr1
from gr1 import is_gr1
import time
from ynot import *
from arg.arg import dialog
from crs import _solve_ltl_ltl_theta_candidate, log_mrs_graph_counts

def enash(modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, alphabets, M,
          theta_nbw_builder=None, forced_winner_set=None):
    r"""Decide E-Nash: does some Nash equilibrium outcome satisfy the query?

    Same construction as `crs.crs` -- per winner set, punishing regions,
    punishing-secure restriction, then an acceptance check on the restricted
    graph. Under `-mrs` the check becomes a shortest-accepted-lasso search
    (Algorithm 1 line 4) and the shortest witness across the winner sets
    considered is reported.

    Returns (PGSolver time in ms, max TTPG vertices, max TTPG edges).
    """
    TTPG_vmax=0 #count the max number of vertices in TTPG/GPar sequentialisation
    TTPG_emax=0 #count the max number of edges in TTPG/GPar sequentialisation
    TTPG = Graph(directed=True) #init GPar sequentialisation
    perfPGSolver = 0.0

    '''
    generate W (winning coalitions)
    reverse the list to generate from big to small
    hence always gets pareto optimal if NE exists    
    '''
    W, fixed_winner_set = fixed_or_enumerated_winner_sets(
        modules, descending=True, forced=forced_winner_set
    )

    '''default filename'''
    filename = 'dfa_lasso.txt'

    '''Compute G^{-L}_{PAR}'''
    GPar_L = Graph(directed=True)
    NE_flag=False
    PUN = {}
    PUN_STRAT = {}
    SECURE = {}
    want_strategy = False
    try:
        want_strategy = check_strategy_flag()
    except Exception:
        want_strategy = False
    mrs_full = False
    try:
        mrs_full = check_mrs_flag()
    except Exception:
        mrs_full = False

    exact_witness_flags = False
    try:
        exact_witness_flags = (
            check_pbls_flag()
            or check_optmaxsat_flag()
            or check_bruteforce_flag()
            or check_direct_lasso_flag()
        )
    except Exception:
        exact_witness_flags = False

    # Direct theta_W path (single Buchi acceptance over the punishment-restricted
    # product): the complexity-aligned E-Nash/CRS backend for LTL goals.
    direct_ltl_ltl = False
    try:
        direct_ltl_ltl = mrs_full and check_direct_lasso_flag()
    except Exception:
        direct_ltl_ltl = False

    global_minimise = bool(mrs_full and (exact_witness_flags or direct_ltl_ltl))
    best_edges = None
    best_w = None
    best_E_sigma = None
    best_res = None
    found_any = False
    if global_minimise and check_verbose_flag():
        if fixed_winner_set is None:
            print("[MRS] Global minimisation enabled: searching all winner sets for the shortest accepted lasso.")
        else:
            print(f"[MRS] Fixed winner-set mode: searching W={list(fixed_winner_set)} for the shortest accepted lasso.")
    # print(modules)
    for w in W:

        if global_minimise and best_edges is not None and best_edges <= 1:
            break

        if len(w)==len(modules):
            if direct_ltl_ltl:
                max_total_len = None if best_edges is None else max(1, best_edges - 1)
                E_sigma, res = _solve_ltl_ltl_theta_candidate(
                    GPar,
                    w,
                    modules,
                    pf,
                    alphabets,
                    cgsFlag,
                    M=M,
                    max_total_len=max_total_len,
                    theta_nbw_builder=theta_nbw_builder,
                )
                if res is not None and E_sigma is not None:
                    found_any = True
                    cur_edges = lasso_edge_length(res)
                    if cur_edges is not None and (best_edges is None or cur_edges < best_edges):
                        best_edges = cur_edges
                        best_w = w
                        best_E_sigma = E_sigma
                        best_res = res
                continue

            '''trivial cases all win/lose'''
            s_Alpha = build_streett_prod(GPar,w,modules)
            L,L_sigma = Streett_emptyness(GPar,s_Alpha,modules)

            '''if not empty'''
            if L.vcount()!= 0:
                DPW_product = graph_product(GPar, DPW_prop, alphabets,cgsFlag)

                '''this flag is for E/A-Nash RMG to correct vertex labels after calling graph_product method above'''
                graph_prod_for_rmgFlag = cgsFlag

                e_Alpha = build_streett_prod(DPW_product, w+(len(modules),), modules+[{1:set(['environment'])}])
                E, E_sigma = Streett_emptyness(DPW_product, e_Alpha, modules+[{1:set(['environment'])}])

                if E.vcount() != 0:
                    found_any = True
                    players = num2name(w, modules) + ['environment']

                    if global_minimise:
                        max_total_len = None if best_edges is None else max(1, best_edges - 1)
                        try:
                            res = compute_min_lasso(E_sigma, players, max_total_len=max_total_len)
                        except Exception:
                            continue
                        cur_edges = lasso_edge_length(res)
                        if cur_edges is None:
                            continue
                        if best_edges is None or cur_edges < best_edges:
                            best_edges = cur_edges
                            best_w = w
                            best_E_sigma = E_sigma
                            best_res = res
                        continue

                    # legacy behaviour: first feasible winner set (Pareto-biased enumeration)
                    print('>>> YES, the property '+ replace_symbols(pf) +' is satisfied in some NE <<<')

                    NE_flag=True
                    if draw_flag:
                        drawGPar(E_sigma)
                        printSynthSigmaDetails(E_sigma)

                    if exact_witness_flags:
                        try:
                            res = compute_min_lasso(E_sigma, players)
                            if res is not None:
                                lasso = res["lasso"]
                                pref = res.get("prefix_names", [])
                                cyc = res.get("cycle_names", [])

                                if draw_flag or check_verbose_flag():
                                    printSynthSigmaDetails_crs(E_sigma, lasso)

                                print(f"PREFIX: {pref}")
                                cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
                                print(f"CYCLE PATH: {cycle_path}")

                                with open('list_lasso.txt', 'w') as f:
                                    for v in lasso:
                                        f.write(f"{v}\n")
                                save_lasso_to_file(E_sigma, lasso)

                                if want_strategy:
                                    try:
                                        out = write_strategy_certificate(
                                            E_sigma,
                                            lasso,
                                            modules,
                                            winner_set=w,
                                            TTPG=TTPG,
                                            PUN_STRAT=PUN_STRAT,
                                            out_path="arg/mrs_strategy_certificate_enash.json",
                                            query="enash",
                                            property_formula=pf,
                                        )
                                        print(f"[STRAT] Wrote strategy certificate to {out}")
                                    except Exception as ex:
                                        print(f"[STRAT] {ex}")

                                print(
                                    f"[{res.get('used','MIN')}] FOUND minimal lasso | prefix={res.get('prefix_len')} loop={res.get('loop_len')}"
                                )
                        except Exception as ex:
                            print(f"[MIN] {ex}")
                    else:
                        synth_lasso(
                            E_sigma,
                            e_Alpha,
                            graph_prod_for_rmgFlag,
                            players,
                            quiet=not (draw_flag or check_verbose_flag()),
                        )
                    break
        else:
            l = get_l(list(w),modules)
            allowed_states = set([v.index for v in GPar.vs])
            allowed_secure_edges = None
            for pl in l:
                pl_name = list(modules[pl][1])[0]
                # print("MODULES: ", modules)
                # print("PL: ", pl)
                # print("PL_NAME: ",pl_name)
                try:
                    if TTPG[pl_name]:
                        pass
                except KeyError:
                    if check_verbose_flag():
                        print("\n Sequentialising GPar for punishing <"+pl_name+">")
                    if not cgsFlag:
                        startPGSolver = time.time()*1000
                        sequencer_rmg_single(pl,GPar,TTPG,modules)
                        perfPGSolver = perfPGSolver + time.time()*1000 - startPGSolver
                        if TTPG_vmax<TTPG[pl_name].vcount():
                            TTPG_vmax=TTPG[pl_name].vcount()
                        if TTPG_emax<TTPG[pl_name].ecount():
                            TTPG_emax=TTPG[pl_name].ecount()
                    else:
                        startPGSolver = time.time()*1000
                        sequencer_cgs_single(pl,GPar,TTPG,modules)
                        perfPGSolver = perfPGSolver + time.time()*1000 - startPGSolver
                        if TTPG_vmax<TTPG[pl_name].vcount():
                            TTPG_vmax=TTPG[pl_name].vcount()
                        if TTPG_emax<TTPG[pl_name].ecount():
                            TTPG_emax=TTPG[pl_name].ecount()
                            
                '''compute pl_name pun region'''
                # print(pl_name,PUN)
                if pl_name not in PUN:
                    if check_verbose_flag():
                        print("\n Computing punishing region for <"+pl_name+">")
                    if is_gr1(list(modules[pl][5])[0]):
                        if want_strategy:
                            PUN = compute_pun_gr1(
                                pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag, PUN_STRAT=PUN_STRAT
                            )
                        else:
                            PUN = compute_pun_gr1(pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag)
                    else:
                        if want_strategy:
                            PUN = compute_pun(pl_name, PUN, TTPG, PUN_STRAT=PUN_STRAT)
                        else:
                            PUN = compute_pun(pl_name, PUN, TTPG)
                    # print(f"PUN[{pl_name}]", PUN[pl_name])
                if mrs_full and pl_name not in SECURE:
                    try:
                        SECURE[pl_name] = compute_secure_edge_set_for_loser(
                            GPar, TTPG[pl_name], PUN.get(pl_name, []), pl, modules
                        )
                    except Exception:
                        SECURE[pl_name] = set()
#                print 'pl_name',pl_name
                allowed_states = allowed_states.intersection(set(PUN.get(pl_name, [])))
                if mrs_full:
                    se = set(SECURE.get(pl_name, set()))
                    allowed_secure_edges = se if allowed_secure_edges is None else (allowed_secure_edges & se)

            '''init state s0 not included in allowed_states'''
            if 0 in allowed_states:
                if mrs_full:
                    GPar_L[frozenset(l)] = build_GPar_L_from_intersections(GPar, allowed_states, allowed_secure_edges)
                else:
                    GPar_L[frozenset(l)]=build_GPar_L(GPar,w,l,allowed_states)
            else:
                GPar_L[frozenset(l)] = Graph(directed=True)

            if GPar_L[frozenset(l)].vcount()!=0:
                if direct_ltl_ltl:
                    max_total_len = None if best_edges is None else max(1, best_edges - 1)
                    E_sigma, res = _solve_ltl_ltl_theta_candidate(
                        GPar_L[frozenset(l)],
                        w,
                        modules,
                        pf,
                        alphabets,
                        cgsFlag,
                        M=M,
                        max_total_len=max_total_len,
                        theta_nbw_builder=theta_nbw_builder,
                    )
                    if res is not None and E_sigma is not None:
                        found_any = True
                        cur_edges = lasso_edge_length(res)
                        if cur_edges is not None and (best_edges is None or cur_edges < best_edges):
                            best_edges = cur_edges
                            best_w = w
                            best_E_sigma = E_sigma
                            best_res = res
                    continue

                '''build the product of streett automata'''
                s_Alpha = build_streett_prod(GPar_L[frozenset(l)],w,modules)

                '''check street automaton emptiness'''
                L,L_sigma = Streett_emptyness(GPar_L[frozenset(l)],s_Alpha,modules)

                '''if not empty'''
                if L.vcount() != 0:
                    DPW_product = graph_product(L_sigma, DPW_prop, alphabets, cgsFlag)

                    '''this flag is for E/A-Nash RMG to correct vertex labels after calling graph_product method above'''
                    graph_prod_for_rmgFlag = cgsFlag

                    e_Alpha = build_streett_prod(DPW_product, w + (len(modules),), modules + [{1: set(['environment'])}])
                    E, E_sigma = Streett_emptyness(DPW_product, e_Alpha, modules + [{1: set(['environment'])}])

                    if E.vcount() != 0:
                        found_any = True
                        players = num2name(w, modules) + ['environment']

                        if global_minimise:
                            max_total_len = None if best_edges is None else max(1, best_edges - 1)
                            try:
                                res = compute_min_lasso(E_sigma, players, max_total_len=max_total_len)
                            except Exception:
                                continue
                            cur_edges = lasso_edge_length(res)
                            if cur_edges is None:
                                continue
                            if best_edges is None or cur_edges < best_edges:
                                best_edges = cur_edges
                                best_w = w
                                best_E_sigma = E_sigma
                                best_res = res
                            continue

                        print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')

                        NE_flag = True
                        if draw_flag:
                            drawGPar(E_sigma)
                            printSynthSigmaDetails(E_sigma)

                        if exact_witness_flags:
                            try:
                                res = compute_min_lasso(E_sigma, players)
                                if res is not None:
                                    lasso = res["lasso"]
                                    pref = res.get("prefix_names", [])
                                    cyc = res.get("cycle_names", [])

                                    if draw_flag or check_verbose_flag():
                                        printSynthSigmaDetails_crs(E_sigma, lasso)

                                    print(f"PREFIX: {pref}")
                                    cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
                                    print(f"CYCLE PATH: {cycle_path}")

                                    with open('list_lasso.txt', 'w') as f:
                                        for v in lasso:
                                            f.write(f"{v}\n")
                                    save_lasso_to_file(E_sigma, lasso)

                                    if want_strategy:
                                        try:
                                            out = write_strategy_certificate(
                                                E_sigma,
                                                lasso,
                                                modules,
                                                winner_set=w,
                                                TTPG=TTPG,
                                                PUN_STRAT=PUN_STRAT,
                                                out_path="arg/mrs_strategy_certificate_enash.json",
                                                query="enash",
                                                property_formula=pf,
                                            )
                                            print(f"[STRAT] Wrote strategy certificate to {out}")
                                        except Exception as ex:
                                            print(f"[STRAT] {ex}")

                                    print(
                                        f"[{res.get('used','MIN')}] FOUND minimal lasso | prefix={res.get('prefix_len')} loop={res.get('loop_len')}"
                                    )
                            except Exception as ex:
                                print(f"[MIN] {ex}")
                        else:
                            synth_lasso(
                                E_sigma,
                                e_Alpha,
                                graph_prod_for_rmgFlag,
                                players,
                                quiet=not (draw_flag or check_verbose_flag()),
                            )
                        break

    if global_minimise:
        if best_w is not None and best_E_sigma is not None and best_res is not None:
            print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')
            print('Winning Coalition', num2name(best_w, modules))
            log_mrs_graph_counts(best_E_sigma)

            if draw_flag:
                drawGPar(best_E_sigma)
                printSynthSigmaDetails(best_E_sigma)

            lasso = best_res["lasso"]
            pref = best_res.get("prefix_names", [])
            cyc = best_res.get("cycle_names", [])
            if draw_flag or check_verbose_flag():
                printSynthSigmaDetails_crs(best_E_sigma, lasso)
            print(f"PREFIX: {pref}")
            cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
            print(f"CYCLE PATH: {cycle_path}")

            with open('list_lasso.txt', 'w') as f:
                for v in lasso:
                    f.write(f"{v}\n")
            save_lasso_to_file(best_E_sigma, lasso)

            if want_strategy:
                try:
                    out = write_strategy_certificate(
                        best_E_sigma,
                        lasso,
                        modules,
                        winner_set=best_w,
                        TTPG=TTPG,
                        PUN_STRAT=PUN_STRAT,
                        out_path="arg/mrs_strategy_certificate_enash.json",
                        query="enash",
                        property_formula=pf,
                    )
                    print(f"[STRAT] Wrote strategy certificate to {out}")
                except Exception as ex:
                    print(f"[STRAT] {ex}")

            min_scope = "fixed-W minimal" if fixed_winner_set is not None else "global minimal"
            print(
                f"[{best_res.get('used','MIN')}] FOUND {min_scope} lasso | prefix={best_res.get('prefix_len')} loop={best_res.get('loop_len')}"
            )
            NE_flag = True
        elif found_any:
            print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')
            print('[MRS] Warning: could not compute a minimal lasso witness (backend failure).')
            NE_flag = True

    if not NE_flag:
        print('>>> NO, the property '+ replace_symbols(pf) +' is not satisfied in any NE <<<')
    return perfPGSolver,TTPG_vmax,TTPG_emax
