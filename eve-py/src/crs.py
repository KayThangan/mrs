# -*- coding: utf-8 -*-
from utils import *
from gltl2gpar import drawGPar, sequencer_rmg_single, sequencer_cgs_single
from generatepun import compute_pun, compute_pun_gr1
from gr1 import is_gr1
import os
import time
import copy
from ynot import *
from arg.arg import dialog
from ltl2nbw import ltl2nbw
from direct_lasso import shortest_fair_lasso


def log_mrs_graph_counts(graph, stage="restricted_acceptance"):
    if os.environ.get("YNOT_LOG_MRS_GRAPH_COUNTS", "0") != "1":
        return
    try:
        print(f"[MRS_GRAPH] stage={stage} states={graph.vcount()} edges={graph.ecount()}")
    except Exception:
        pass


def _graph_count_only_enabled():
    return os.environ.get("YNOT_GRAPH_COUNT_ONLY", "0") == "1"


def print_crs_witness_context(w, modules, want_strategy=False):
    winners = num2name(w, modules)
    print('Winning Coalition', winners)

    losers = [list(modules[i][1])[0] for i in get_l(list(w), modules)]
    if losers:
        if want_strategy:
            print('Losing Players', losers, '(off-path punishments are included in the strategy certificate)')
        else:
            print('Losing Players', losers,
                  '(printed lasso is only the on-path outcome; use -c for off-path punishment strategy)')


def _ltl_conjunction(parts):
    parts = [p for p in parts if p and str(p).strip()]
    if not parts:
        return "true"
    return " && ".join(f"( {p} )" for p in parts)


def _theta_formula_for_winner_set(w, modules, pf):
    winners = set(w)
    conjuncts = [pf or "true"]
    for idx, m in enumerate(modules):
        goal = list(m[5])[0]
        if idx in winners:
            conjuncts.append(goal)
        else:
            conjuncts.append(f"! ( {goal} )")
    return _ltl_conjunction(conjuncts)


def _theta_alphabets(modules, alphabets):
    out = set(alphabets or [])
    for m in modules:
        try:
            out.update(list(m[6]))
        except Exception:
            pass
    return sorted(out)


def _arena_valuation_for_product_vertex(v, M, cgsFlag):
    if cgsFlag or M is None:
        try:
            return v["val"]
        except Exception:
            return []
    try:
        for item in v["label"]:
            if isinstance(item, str) and item.startswith("M-"):
                midx = int(item.split("-")[1])
                m_label = M.vs[midx]["label"]
                if isinstance(m_label, (tuple, list)) and len(m_label) > 1:
                    return list(m_label[1])
                return list(m_label)
    except Exception:
        pass
    try:
        return v["val"]
    except Exception:
        return []


def _theta_eval_graph(G_candidate, M, cgsFlag):
    G_eval = copy.copy(G_candidate)
    vals = []
    for v in G_eval.vs:
        vals.append(_arena_valuation_for_product_vertex(v, M, cgsFlag))
    G_eval.vs["val"] = vals
    return G_eval


def _nbw_has_word_transitions(NBW):
    if NBW is None or NBW.vcount() == 0 or NBW.ecount() == 0:
        return False
    return "word" in NBW.es.attributes()


def _normalise_valuation_word(vals, alphabets):
    word = set(alphabets or []).intersection(set(vals or []))
    if not word:
        return set([""])
    return word


def _nbw_edge_matches(edge_word, valuation_word):
    word = set(edge_word or [])
    if word == set(["True"]):
        return True
    return word == set(valuation_word)


def _nbw_init_index(NBW):
    """The initial NBW state is identified by label 'init' (ltl2ba and the
    Spot-based builders both mark it); it is not necessarily vertex 0."""
    try:
        return NBW.vs.find(label="init").index
    except (KeyError, ValueError):
        return 0


def _matching_nbw_targets(NBW, source, valuation_word, cache):
    key = (source, frozenset(valuation_word))
    if key in cache:
        return cache[key]
    targets = []
    seen_targets = set()
    for e in NBW.es.select(_source=source):
        if e.target in seen_targets:
            continue
        if _nbw_edge_matches(e["word"], valuation_word):
            seen_targets.add(e.target)
            targets.append(e.target)
    cache[key] = targets
    return targets


def _copy_colour_with_buchi(G_candidate, g_idx, accepting):
    try:
        colour = copy.copy(G_candidate.vs[g_idx]["colour"])
    except Exception:
        colour = {}
    colour["environment"] = 0 if accepting else 1
    return colour


def _add_nbw_product_vertex(product, seen, G_candidate, g_idx, q_idx, NBW):
    """Returns (vertex_index, is_new)."""
    key = (g_idx, q_idx)
    if key in seen:
        return seen[key], False
    try:
        gpar_name = G_candidate.vs[g_idx]["name"]
    except Exception:
        gpar_name = g_idx
    product.add_vertex(
        label=key,
        colour=_copy_colour_with_buchi(G_candidate, g_idx, bool(NBW.vs[q_idx]["accepting"])),
        val=G_candidate.vs[g_idx]["val"],
        gpar_name=gpar_name,
        accepting=bool(NBW.vs[q_idx]["accepting"]),
    )
    idx = product.vcount() - 1
    seen[key] = idx
    return idx, True


def _graph_product_nbw(G_candidate, NBW, alphabets, cgsFlag):
    product = Graph(directed=True)
    if G_candidate.vcount() == 0 or NBW.vcount() == 0:
        return product

    seen = {}
    target_cache = {}
    frontier = []
    q_init = _nbw_init_index(NBW)

    # Precompute per-source adjacency and per-target valuation words once:
    # igraph's es.select(_source=...) scans all edges on every call.
    out_edges = [[] for _ in range(G_candidate.vcount())]
    for e in G_candidate.es:
        out_edges[e.source].append((e.target, e["word"]))
    word_of_target = [
        _normalise_valuation_word(G_candidate.vs[t]["val"], alphabets)
        for t in range(G_candidate.vcount())
    ]

    if cgsFlag:
        init_word = _normalise_valuation_word(G_candidate.vs[0]["val"], alphabets)
        for q in _matching_nbw_targets(NBW, q_init, init_word, target_cache):
            idx, is_new = _add_nbw_product_vertex(product, seen, G_candidate, 0, q, NBW)
            if is_new:
                frontier.append(idx)
    else:
        idx, is_new = _add_nbw_product_vertex(product, seen, G_candidate, 0, q_init, NBW)
        if is_new:
            frontier.append(idx)

    head = 0
    edge_seen = set()
    edge_pairs = []
    edge_words = []
    while head < len(frontier):
        p_idx = frontier[head]
        head += 1
        g_idx, q_idx = product.vs[p_idx]["label"]
        for t, action_word in out_edges[g_idx]:
            word = word_of_target[t]
            for r in _matching_nbw_targets(NBW, q_idx, word, target_cache):
                tr_idx, is_new = _add_nbw_product_vertex(product, seen, G_candidate, t, r, NBW)
                if is_new:
                    frontier.append(tr_idx)
                edge_key = (p_idx, tr_idx, frozenset(action_word))
                if edge_key in edge_seen:
                    continue
                edge_seen.add(edge_key)
                edge_pairs.append((p_idx, tr_idx))
                edge_words.append(action_word)

    if edge_pairs:
        product.add_edges(edge_pairs)
        product.es["word"] = edge_words

    for v in product.vs:
        v["name"] = v.index
    return product


def _arena_words_for_theta(G_eval, theta_alph):
    """Valuation letters that actually occur in the candidate arena. The theta
    NBW is only ever synchronised against these, so its explicit transitions
    can be restricted to them instead of the full 2^|AP| word set."""
    words = set()
    for v in G_eval.vs:
        word = _normalise_valuation_word(v["val"], theta_alph)
        words.add(tuple(sorted(word - set([""]))))
    return words


def _build_ltl_ltl_theta_graph(
    G_candidate,
    w,
    modules,
    pf,
    alphabets,
    cgsFlag,
    M=None,
    theta_nbw_builder=None,
):
    if G_candidate.vcount() == 0:
        return None
    theta = _theta_formula_for_winner_set(w, modules, pf)
    theta_alph = _theta_alphabets(modules, alphabets)
    G_eval = _theta_eval_graph(G_candidate, M, cgsFlag)
    words = _arena_words_for_theta(G_eval, theta_alph)
    if theta_nbw_builder is None:
        NBW_theta = ltl2nbw(theta, theta_alph, words=words)
    else:
        NBW_theta = theta_nbw_builder(theta, theta_alph, words)
    # Some theta_W formulas are contradictory for a winner set. In that case
    # the compiled NBW has no labelled transition and this candidate has no
    # accepted witness.
    if not _nbw_has_word_transitions(NBW_theta):
        return None
    return _graph_product_nbw(G_eval, NBW_theta, theta_alph, cgsFlag)


def _solve_ltl_ltl_theta_candidate(
    G_candidate,
    w,
    modules,
    pf,
    alphabets,
    cgsFlag,
    M=None,
    max_total_len=None,
    theta_nbw_builder=None,
):
    H_theta = _build_ltl_ltl_theta_graph(
        G_candidate,
        w,
        modules,
        pf,
        alphabets,
        cgsFlag,
        M=M,
        theta_nbw_builder=theta_nbw_builder,
    )
    if H_theta is None:
        return None, None
    accepting = {v.index for v in H_theta.vs if bool(v["accepting"])}
    res = shortest_fair_lasso(H_theta, [accepting], max_total_len=max_total_len)
    if res is None:
        return H_theta, None
    res["used"] = "DIRECT_BUCHI"
    return H_theta, res


def crs(modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, alphabets, M,
        theta_nbw_builder=None, forced_winner_set=None):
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

    '''default filename'''
    filename = 'dfa_lasso.txt'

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
    # The theta_W construction is valid for any LTL goals, including goals that
    # happen to fall in the GR(1) fragment (punishment for those is computed
    # natively against the raw implication by compute_pun_gr1).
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
    best_DPW_product = None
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

        if len(w) == len(modules):
            if direct_ltl_ltl:
                if _graph_count_only_enabled():
                    H_full = _build_ltl_ltl_theta_graph(
                        GPar,
                        w,
                        modules,
                        pf,
                        alphabets,
                        cgsFlag,
                        M=M,
                        theta_nbw_builder=theta_nbw_builder,
                    ) or Graph(directed=True)
                    log_mrs_graph_counts(H_full, stage="full_acceptance")
                    log_mrs_graph_counts(H_full, stage="restricted_acceptance")
                    NE_flag = H_full.vcount() != 0
                    break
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
                        best_DPW_product = E_sigma
                continue

            '''trivial cases all win/lose'''
            s_Alpha = build_streett_prod(GPar, w, modules)
            L, L_sigma = Streett_emptyness(GPar, s_Alpha, modules)

            '''if not empty'''
            if L.vcount() != 0:
                DPW_product = graph_product(GPar, DPW_prop, alphabets, cgsFlag)

                '''this flag is for E/A-Nash RMG to correct vertex labels after calling graph_product method above'''
                graph_prod_for_rmgFlag = cgsFlag

                e_Alpha = build_streett_prod(DPW_product, w + (len(modules),), modules + [{1: set(['environment'])}])
                E, E_sigma = Streett_emptyness(DPW_product, e_Alpha, modules + [{1: set(['environment'])}])

                if E.vcount() != 0:
                    if global_minimise:
                        found_any = True
                        players = num2name(w, modules) + ['environment']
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
                            best_DPW_product = DPW_product
                        continue

                    print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')

                    # the winning coalition depends on the property checked, need to check phi against players' goals
                    print_crs_witness_context(w, modules, want_strategy)

                    NE_flag = True
                    # if draw_flag:
                    '''draw & printout strategy progile \vec{sigma}'''
                    drawGPar(E_sigma)

                    from utils import printSynthSigmaDetails, printSynthSigmaDetails_crs, save_lasso_to_file, \
                        check_optmaxsat_flag, check_pbls_flag, check_bruteforce_flag

                    from utils import printSynthSigmaDetails, printSynthSigmaDetails_crs, save_lasso_to_file, \
                        check_optmaxsat_flag, check_pbls_flag, check_bruteforce_flag

                    log_mrs_graph_counts(E_sigma)
                    printSynthSigmaDetails(E_sigma)

                    opt_done = False
                    try_pbls_after_opt = False
                    if check_optmaxsat_flag():
                        try:
                            from pbls_opt import opt_maxsat_min_lasso
                            players = num2name(w, modules) + ['environment']
                            res = opt_maxsat_min_lasso(E_sigma, players, prefer_maxsat=True)
                            lasso = res["lasso"]
                            pref = res["prefix_names"]
                            cyc = res["cycle_names"]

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
                                        out_path="arg/mrs_strategy_certificate_crs.json",
                                        query="crs",
                                        property_formula=pf,
                                    )
                                    print(f"[STRAT] Wrote strategy certificate to {out}")
                                except Exception as ex:
                                    print(f"[STRAT] {ex}")

                            print(
                                f"[OPT {res['used']}] FOUND minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                            )
                            opt_done = True
                        except Exception as ex:
                            print(f"[OPT] {ex}")
                            print("[OPT] Falling back to PBLS (-p).")
                            try_pbls_after_opt = True

                    if (not opt_done) and (check_pbls_flag() or try_pbls_after_opt):
                        try:
                            from pbls import pbls_min_lasso
                            players = num2name(w, modules) + ['environment']
                            try:
                                res = pbls_min_lasso(E_sigma, players, prefer_sat=True)
                            except RuntimeError as ex:
                                msg = str(ex)
                                if "No accepting lasso" in msg:
                                    retry_bound = max(4 * E_sigma.vcount(), 1)
                                    print(f"[PBLS] Retrying with max_total_len={retry_bound}.")
                                    res = pbls_min_lasso(E_sigma, players, max_total_len=retry_bound, prefer_sat=True)
                                else:
                                    raise
                            lasso = res["lasso"]
                            pref = res["prefix_names"]  # includes the meet state x_P
                            cyc = res["cycle_names"]  # includes x_P and x_{P+L}=x_P

                            printSynthSigmaDetails_crs(E_sigma, lasso)

                            print(f"PREFIX: {pref}")
                            cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
                            print(f"CYCLE PATH: {cycle_path}")

                            # Persist lasso for ynot & arg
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
                                        out_path="arg/mrs_strategy_certificate_crs.json",
                                        query="crs",
                                        property_formula=pf,
                                    )
                                    print(f"[STRAT] Wrote strategy certificate to {out}")
                                except Exception as ex:
                                    print(f"[STRAT] {ex}")

                            print(
                                f"[PBLS {res['used']}] FOUND minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                            )

                        except Exception as ex:
                            print(f"[PBLS] {ex}")
                            print("[PBLS] Falling back to brute-force lasso (-b).")
                            try:
                                from bruteforce_lasso_bfs import bruteforce_min_lasso
                                players = num2name(w, modules) + ['environment']
                                res = bruteforce_min_lasso(E_sigma, players)
                                lasso = res["lasso"]
                                pref = res["prefix_names"]
                                cyc = res["cycle_names"]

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
                                            out_path="arg/mrs_strategy_certificate_crs.json",
                                            query="crs",
                                            property_formula=pf,
                                        )
                                        print(f"[STRAT] Wrote strategy certificate to {out}")
                                    except Exception as ex:
                                        print(f"[STRAT] {ex}")

                                print(
                                    f"[BRUTE {res['used']}] FOUND baseline minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                                )
                            except Exception as ex2:
                                print(f"[BRUTE] {ex2}")
                                print("[BRUTE] Falling back to legacy lasso synthesiser.")
                                synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))

                    # elif check_bruteforce_flag():
                    #     try:
                    #         from bruteforce_lasso_bfs import bruteforce_min_lasso
                    #         players = [list(m[1])[0] for m in modules] + ['environment']
                    #         res = bruteforce_min_lasso(E_sigma, players)
                    #         lasso = res["lasso"]
                    #         pref = res["prefix_names"]
                    #         cyc = res["cycle_names"]
                    #
                    #         printSynthSigmaDetails_crs(E_sigma, lasso)
                    #
                    #         print(f"PREFIX: {pref}")
                    #         cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
                    #         print(f"CYCLE PATH: {cycle_path}")
                    #
                    #         with open('list_lasso.txt', 'w') as f:
                    #             for v in lasso:
                    #                 f.write(f"{v}\n")
                    #
                    #         save_lasso_to_file(E_sigma, lasso)
                    #
                    #         print(
                    #             f"[BF {res['used']}] FOUND minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                    #         )
                    #
                    #     except Exception as ex:
                    #         print(f"[BF] {ex}")
                    #         print("[BF] Falling back to legacy lasso synthesiser.")
                    #         synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))
                    elif (not opt_done) and check_bruteforce_flag():
                        # NEW: brute-force baseline minimal lasso (BFS + bounded cycle search)
                        try:
                            from bruteforce_lasso_bfs import bruteforce_min_lasso
                            players = num2name(w, modules) + ['environment']
                            res = bruteforce_min_lasso(E_sigma, players)
                            lasso = res["lasso"]
                            pref = res["prefix_names"]
                            cyc = res["cycle_names"]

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
                                        out_path="arg/mrs_strategy_certificate_crs.json",
                                        query="crs",
                                        property_formula=pf,
                                    )
                                    print(f"[STRAT] Wrote strategy certificate to {out}")
                                except Exception as ex:
                                    print(f"[STRAT] {ex}")

                            print(
                                f"[BRUTE {res['used']}] FOUND baseline minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                            )
                        except Exception as ex:
                            print(f"[BRUTE] {ex}")
                            print("[BRUTE] Falling back to legacy lasso synthesiser.")
                            synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))


                    elif not opt_done:
                        # legacy behaviour
                        synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))

                    # dialogical explanation for \sigma
                    if argue():
                        # print("ADD ARGUMENTATION DIALOG HERE...")
                        dialog()

                    'Ask WHY_NOT'
                    while whynot():
                        # for v in DPW_product.vs:
                        #     print(f"DPW {v}")

                        PUN, TTPG_vmax, TTPG_emax = compute_whynot(E_sigma, filename, DPW_product, PUN, modules, TTPG,
                                                                   cgsFlag, TTPG_vmax, TTPG_emax, pf)

                        # # dialogical explanation for \sigma'' (BECAUSE...)
                        # if argue():
                        #     # print("ADD ARGUMENTATION DIALOG HERE...")
                        #     dialog()

                    break
        else:
            l = get_l(list(w), modules)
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
                        print("\n Sequentialising GPar for punishing <" + pl_name + ">")
                    if not cgsFlag:
                        startPGSolver = time.time() * 1000
                        sequencer_rmg_single(pl, GPar, TTPG, modules)
                        perfPGSolver = perfPGSolver + time.time() * 1000 - startPGSolver
                        if TTPG_vmax < TTPG[pl_name].vcount():
                            TTPG_vmax = TTPG[pl_name].vcount()
                        if TTPG_emax < TTPG[pl_name].ecount():
                            TTPG_emax = TTPG[pl_name].ecount()
                    else:
                        startPGSolver = time.time() * 1000
                        sequencer_cgs_single(pl, GPar, TTPG, modules)
                        perfPGSolver = perfPGSolver + time.time() * 1000 - startPGSolver
                        if TTPG_vmax < TTPG[pl_name].vcount():
                            TTPG_vmax = TTPG[pl_name].vcount()
                        if TTPG_emax < TTPG[pl_name].ecount():
                            TTPG_emax = TTPG[pl_name].ecount()

                '''compute pl_name pun region'''
                # print(pl_name,PUN)
                if pl_name not in PUN:
                    if check_verbose_flag():
                        print("\n Computing punishing region for <" + pl_name + ">")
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
                    GPar_L[frozenset(l)] = build_GPar_L(GPar, w, l, allowed_states)
            else:
                GPar_L[frozenset(l)] = Graph(directed=True)

            if direct_ltl_ltl and _graph_count_only_enabled():
                H_full = _build_ltl_ltl_theta_graph(
                    GPar,
                    w,
                    modules,
                    pf,
                    alphabets,
                    cgsFlag,
                    M=M,
                    theta_nbw_builder=theta_nbw_builder,
                ) or Graph(directed=True)
                H_restricted = _build_ltl_ltl_theta_graph(
                    GPar_L[frozenset(l)],
                    w,
                    modules,
                    pf,
                    alphabets,
                    cgsFlag,
                    M=M,
                    theta_nbw_builder=theta_nbw_builder,
                ) or Graph(directed=True)
                log_mrs_graph_counts(H_full, stage="full_acceptance")
                log_mrs_graph_counts(H_restricted, stage="restricted_acceptance")
                NE_flag = H_restricted.vcount() != 0
                break

            if GPar_L[frozenset(l)].vcount() != 0:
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
                            best_DPW_product = E_sigma
                    continue

                '''build the product of streett automata'''
                s_Alpha = build_streett_prod(GPar_L[frozenset(l)], w, modules)

                '''check street automaton emptiness'''
                L, L_sigma = Streett_emptyness(GPar_L[frozenset(l)], s_Alpha, modules)

                '''if not empty'''
                if L.vcount() != 0:
                    DPW_product = graph_product(L_sigma, DPW_prop, alphabets, cgsFlag)

                    '''this flag is for E/A-Nash RMG to correct vertex labels after calling graph_product method above'''
                    graph_prod_for_rmgFlag = cgsFlag

                    e_Alpha = build_streett_prod(DPW_product, w + (len(modules),),
                                                 modules + [{1: set(['environment'])}])
                    E, E_sigma = Streett_emptyness(DPW_product, e_Alpha, modules + [{1: set(['environment'])}])

                    if E.vcount() != 0:
                        if global_minimise:
                            found_any = True
                            players = num2name(w, modules) + ['environment']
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
                                best_DPW_product = DPW_product
                            continue

                        print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')

                        # the winning coalition depends on the property checked, need to check phi against players' goals
                        print_crs_witness_context(w, modules, want_strategy)

                        NE_flag = True
                        # if draw_flag:
                        '''draw & printout strategy progile \vec{sigma}'''
                        drawGPar(E_sigma)

                        from utils import printSynthSigmaDetails, printSynthSigmaDetails_crs, save_lasso_to_file, \
                            check_optmaxsat_flag, check_pbls_flag, check_bruteforce_flag

                        from utils import printSynthSigmaDetails, printSynthSigmaDetails_crs, save_lasso_to_file, \
                            check_optmaxsat_flag, check_pbls_flag, check_bruteforce_flag

                        log_mrs_graph_counts(E_sigma)
                        printSynthSigmaDetails(E_sigma)

                        opt_done = False
                        try_pbls_after_opt = False
                        if check_optmaxsat_flag():
                            try:
                                from pbls_opt import opt_maxsat_min_lasso
                                players = num2name(w, modules) + ['environment']
                                res = opt_maxsat_min_lasso(E_sigma, players, prefer_maxsat=True)
                                lasso = res["lasso"]
                                pref = res["prefix_names"]
                                cyc = res["cycle_names"]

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
                                            out_path="arg/mrs_strategy_certificate_crs.json",
                                            query="crs",
                                            property_formula=pf,
                                        )
                                        print(f"[STRAT] Wrote strategy certificate to {out}")
                                    except Exception as ex:
                                        print(f"[STRAT] {ex}")

                                print(
                                    f"[OPT {res['used']}] FOUND minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                                )
                                opt_done = True
                            except Exception as ex:
                                print(f"[OPT] {ex}")
                                print("[OPT] Falling back to PBLS (-p).")
                                try_pbls_after_opt = True

                        if (not opt_done) and (check_pbls_flag() or try_pbls_after_opt):
                            try:
                                from pbls import pbls_min_lasso
                                players = num2name(w, modules) + ['environment']
                                try:
                                    res = pbls_min_lasso(E_sigma, players, prefer_sat=True)
                                except RuntimeError as ex:
                                    msg = str(ex)
                                    if "No accepting lasso" in msg:
                                        retry_bound = max(4 * E_sigma.vcount(), 1)
                                        print(f"[PBLS] Retrying with max_total_len={retry_bound}.")
                                        res = pbls_min_lasso(E_sigma, players, max_total_len=retry_bound,
                                                             prefer_sat=True)
                                    else:
                                        raise
                                lasso = res["lasso"]
                                pref = res["prefix_names"]  # includes the meet state x_P
                                cyc = res["cycle_names"]  # includes x_P and x_{P+L}=x_P

                                printSynthSigmaDetails_crs(E_sigma, lasso)

                                print(f"PREFIX: {pref}")
                                cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
                                print(f"CYCLE PATH: {cycle_path}")

                                # Persist lasso for ynot & arg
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
                                            out_path="arg/mrs_strategy_certificate_crs.json",
                                            query="crs",
                                            property_formula=pf,
                                        )
                                        print(f"[STRAT] Wrote strategy certificate to {out}")
                                    except Exception as ex:
                                        print(f"[STRAT] {ex}")

                                print(
                                    f"[PBLS {res['used']}] FOUND minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                                )

                            except Exception as ex:
                                print(f"[PBLS] {ex}")
                                print("[PBLS] Falling back to brute-force lasso (-b).")
                                try:
                                    from bruteforce_lasso_bfs import bruteforce_min_lasso
                                    players = num2name(w, modules) + ['environment']
                                    res = bruteforce_min_lasso(E_sigma, players)
                                    lasso = res["lasso"]
                                    pref = res["prefix_names"]
                                    cyc = res["cycle_names"]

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
                                                out_path="arg/mrs_strategy_certificate_crs.json",
                                                query="crs",
                                                property_formula=pf,
                                            )
                                            print(f"[STRAT] Wrote strategy certificate to {out}")
                                        except Exception as ex:
                                            print(f"[STRAT] {ex}")

                                    print(
                                        f"[BRUTE {res['used']}] FOUND baseline minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                                    )
                                except Exception as ex2:
                                    print(f"[BRUTE] {ex2}")
                                    print("[BRUTE] Falling back to legacy lasso synthesiser.")
                                    synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))

                        # elif check_bruteforce_flag():
                        #     try:
                        #         from bruteforce_lasso_bfs import bruteforce_min_lasso
                        #         players = [list(m[1])[0] for m in modules] + ['environment']
                        #         res = bruteforce_min_lasso(E_sigma, players)
                        #         lasso = res["lasso"]
                        #         pref = res["prefix_names"]
                        #         cyc = res["cycle_names"]
                        #
                        #         printSynthSigmaDetails_crs(E_sigma, lasso)
                        #
                        #         print(f"PREFIX: {pref}")
                        #         cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
                        #         print(f"CYCLE PATH: {cycle_path}")
                        #
                        #         with open('list_lasso.txt', 'w') as f:
                        #             for v in lasso:
                        #                 f.write(f"{v}\n")
                        #
                        #         save_lasso_to_file(E_sigma, lasso)
                        #
                        #         print(
                        #             f"[BF {res['used']}] FOUND minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                        #         )
                        #
                        #     except Exception as ex:
                        #         print(f"[BF] {ex}")
                        #         print("[BF] Falling back to legacy lasso synthesiser.")
                        #         synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))

                        elif (not opt_done) and check_bruteforce_flag():
                            # NEW: brute-force baseline minimal lasso (BFS + bounded cycle search)
                            try:
                                from bruteforce_lasso_bfs import bruteforce_min_lasso
                                players = num2name(w, modules) + ['environment']
                                res = bruteforce_min_lasso(E_sigma, players)
                                lasso = res["lasso"]
                                pref = res["prefix_names"]
                                cyc = res["cycle_names"]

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
                                            out_path="arg/mrs_strategy_certificate_crs.json",
                                            query="crs",
                                            property_formula=pf,
                                        )
                                        print(f"[STRAT] Wrote strategy certificate to {out}")
                                    except Exception as ex:
                                        print(f"[STRAT] {ex}")

                                print(
                                    f"[BRUTE {res['used']}] FOUND baseline minimal lasso | prefix={res['prefix_len']} loop={res['loop_len']}"
                                )
                            except Exception as ex:
                                print(f"[BRUTE] {ex}")
                                print("[BRUTE] Falling back to legacy lasso synthesiser.")
                                synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))


                        elif not opt_done:
                            # legacy behaviour
                            synth_lasso(E_sigma, e_Alpha, graph_prod_for_rmgFlag, num2name(w, modules))

                        # dialogical explanation for \sigma
                        if argue():
                            # print("ADD ARGUMENTATION DIALOG HERE...")
                            dialog()

                            'Ask WHY_NOT'
                        while whynot():
                            PUN, TTPG_vmax, TTPG_emax = compute_whynot(E_sigma, filename, DPW_product, PUN, modules,
                                                                       TTPG, cgsFlag, TTPG_vmax, TTPG_emax, pf)

                            # if argue():
                            #     # print("ADD ARGUMENTATION DIALOG HERE...")
                            #     dialog()
                        break

    if global_minimise:
        if best_w is not None and best_E_sigma is not None and best_res is not None:
            print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')
            print_crs_witness_context(best_w, modules, want_strategy)
            log_mrs_graph_counts(best_E_sigma)

            if draw_flag:
                drawGPar(best_E_sigma)
                globals()["printSynthSigmaDetails"](best_E_sigma)

            lasso = best_res["lasso"]
            pref = best_res.get("prefix_names", [])
            cyc = best_res.get("cycle_names", [])
            globals()["printSynthSigmaDetails_crs"](best_E_sigma, lasso)
            min_scope = "fixed-W minimal" if fixed_winner_set is not None else "global minimal"
            print(
                f"[{best_res.get('used', 'MIN')}] FOUND {min_scope} lasso | prefix={best_res.get('prefix_len')} loop={best_res.get('loop_len')}"
            )
            print(f"PREFIX: {pref}")
            cycle_path = cyc if len(cyc) <= 1 or cyc[0] != cyc[-1] else cyc[:-1]
            print(f"CYCLE PATH: {cycle_path}")

            with open('list_lasso.txt', 'w') as f:
                for v in lasso:
                    f.write(f"{v}\n")
            globals()["save_lasso_to_file"](best_E_sigma, lasso)

            if want_strategy:
                try:
                    out = write_strategy_certificate(
                        best_E_sigma,
                        lasso,
                        modules,
                        winner_set=best_w,
                        TTPG=TTPG,
                        PUN_STRAT=PUN_STRAT,
                        out_path="arg/mrs_strategy_certificate_crs.json",
                        query="crs",
                        property_formula=pf,
                    )
                    print(f"[STRAT] Wrote strategy certificate to {out}")
                except Exception as ex:
                    print(f"[STRAT] {ex}")

            NE_flag = True
        elif found_any:
            print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')
            print('[MRS] Warning: could not compute a minimal lasso witness (backend failure).')
            NE_flag = True

    if not NE_flag:
        print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in any NE <<<')
    return perfPGSolver, TTPG_vmax, TTPG_emax
