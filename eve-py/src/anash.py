# -*- coding: utf-8 -*-
r"""A-Nash: does *every* Nash equilibrium outcome satisfy the queried formula?

The universal rational-verification query. It is decided by searching for a
counterexample -- an equilibrium outcome violating the formula -- so the
query automaton is built for the negated specification in `main`, and winner
sets are enumerated smallest-first, since more losers means a more heavily
restricted (and therefore smaller) candidate graph.

A-Nash is a decision query and is not part of the MRS output problem: there
is no single witness to minimise, so `-mrs` does not apply to it. The
punishment and restriction machinery is nevertheless the same as in `crs`.
"""

from utils import *
from gltl2gpar import drawGPar, sequencer_rmg_single, sequencer_cgs_single
from generatepun import compute_pun, compute_pun_gr1
from gr1 import is_gr1
import time


def anash(modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, alphabets, M, forced_winner_set=None):
    r"""Decide A-Nash: does every Nash equilibrium outcome satisfy the query?

    Decided by searching for a counterexample, so `main` supplies the
    automaton for the negated specification and winner sets are enumerated
    smallest-first (more losers => a more heavily restricted, smaller
    candidate graph). A-Nash is a decision query, so there is no witness to
    minimise and MRS does not apply.

    Returns (PGSolver time in ms, max TTPG vertices, max TTPG edges).
    """
    TTPG_vmax = 0  # count the max number of vertices in TTPG/GPar sequentialisation
    TTPG_emax = 0  # count the max number of edges in TTPG/GPar sequentialisation
    TTPG = Graph(directed=True)  # init GPar sequentialisation
    perfPGSolver = 0.0
    '''
    generate W (winning coalitions)
    reverse the list to generate from big to small
    hence always gets pareto optimal if NE exists    
    '''
    W, fixed_winner_set = fixed_or_enumerated_winner_sets(
        modules, descending=True, forced=forced_winner_set
    )

    '''Compute G^{-L}_{PAR}'''
    GPar_L = Graph(directed=True)
    NE_flag = False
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

    global_minimise = bool(mrs_full and exact_witness_flags)
    best_edges = None
    best_w = None
    best_E_sigma = None
    best_res = None
    found_any = False
    if global_minimise and check_verbose_flag():
        if fixed_winner_set is None:
            print("[MRS] Global minimisation enabled: searching all winner sets for the shortest counterexample lasso.")
        else:
            print(f"[MRS] Fixed winner-set mode: searching W={list(fixed_winner_set)} for the shortest counterexample lasso.")
    for w in W:

        if global_minimise and best_edges is not None and best_edges <= 1:
            break

        if len(w) == len(modules):
            '''trivial cases all win/lose'''
            s_Alpha = build_streett_prod(GPar, w, modules)

            L, L_sigma = Streett_emptyness(GPar, s_Alpha, modules)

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

                    print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in ALL NE <<<')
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
                                            out_path="arg/mrs_strategy_certificate_anash.json",
                                            query="anash",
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
                        synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, players)
                    break

        else:
            l = get_l(list(w), modules)
            allowed_states = set([v.index for v in GPar.vs])
            allowed_secure_edges = None
            for pl in l:
                pl_name = list(modules[pl][1])[0]
                try:
                    if TTPG[pl_name]:
                        pass
                except KeyError:
                    if check_verbose_flag():
                        print("\n Sequentialising GPar for punishing <" + pl_name + ">")
                    if not cgsFlag:
                        sequencer_rmg_single(pl, GPar, TTPG, modules)
                        if TTPG_vmax < TTPG[pl_name].vcount():
                            TTPG_vmax = TTPG[pl_name].vcount()
                        if TTPG_emax < TTPG[pl_name].ecount():
                            TTPG_emax = TTPG[pl_name].ecount()
                    else:
                        sequencer_cgs_single(pl, GPar, TTPG, modules)
                        if TTPG_vmax < TTPG[pl_name].vcount():
                            TTPG_vmax = TTPG[pl_name].vcount()
                        if TTPG_emax < TTPG[pl_name].ecount():
                            TTPG_emax = TTPG[pl_name].ecount()

                '''compute pl_name pun region'''
                if pl_name not in PUN:
                    if check_verbose_flag():
                        print("\n Computing punishing region for <" + pl_name + ">")
                    startPGSolver = time.time() * 1000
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
                    perfPGSolver = perfPGSolver + time.time() * 1000 - startPGSolver
                if mrs_full and pl_name not in SECURE:
                    try:
                        SECURE[pl_name] = compute_secure_edge_set_for_loser(
                            GPar, TTPG[pl_name], PUN.get(pl_name, []), pl, modules
                        )
                    except Exception:
                        SECURE[pl_name] = set()

                allowed_states = allowed_states.intersection(set(PUN.get(pl_name, [])))
                if mrs_full:
                    se = set(SECURE.get(pl_name, set()))
                    allowed_secure_edges = se if allowed_secure_edges is None else (allowed_secure_edges & se)

            '''init state s0 not included in allowed_states'''
            if 0 in allowed_states:
                if mrs_full:
                    GPar_L[frozenset(l)] = build_GPar_L_from_intersections(GPar, allowed_states, allowed_secure_edges)
                else:
                    GPar_L[frozenset(l)] = build_GPar_L(GPar, w, l, allowed_states)
            else:
                GPar_L[frozenset(l)] = Graph(directed=True)

            if GPar_L[frozenset(l)].vcount() != 0:
                '''build the product of streett automata'''
                s_Alpha = build_streett_prod(GPar_L[frozenset(l)], w, modules)

                '''this flag is for E/A-Nash RMG to correct vertex labels after calling graph_product method above'''
                graph_prod_for_rmgFlag = cgsFlag

                '''check street automaton emptiness'''
                L, L_sigma = Streett_emptyness(GPar_L[frozenset(l)], s_Alpha, modules)

                '''if not empty'''
                if L.vcount() != 0:
                    DPW_product = graph_product(L_sigma, DPW_prop, alphabets, cgsFlag)

                    e_Alpha = build_streett_prod(DPW_product, w + (len(modules),),
                                                 modules + [{1: set(['environment'])}])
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

                        print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in ALL NE <<<')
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
                                                out_path="arg/mrs_strategy_certificate_anash.json",
                                                query="anash",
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
                            synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, players)
                        break

    if global_minimise:
        if best_w is not None and best_E_sigma is not None and best_res is not None:
            print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in ALL NE <<<')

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
                        out_path="arg/mrs_strategy_certificate_anash.json",
                        query="anash",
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
            print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in ALL NE <<<')
            print('[MRS] Warning: could not compute a minimal lasso witness (backend failure).')
            NE_flag = True

    if not NE_flag:
        print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in ALL NE <<<')
        if draw_flag:
            drawGPar(L_sigma)
            printSynthSigmaDetails(L_sigma)

    return perfPGSolver, TTPG_vmax, TTPG_emax
