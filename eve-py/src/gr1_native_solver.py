# -*- coding: utf-8 -*-
r"""The fully native GR(1) pipeline -- no LTL determinisation anywhere.

When every player goal is GR(1), the recurrence implications are compiled to
small Streett monitors instead of being pushed through the LTL automata
route, and the arena is producted directly with those monitors
(`build_native_gr1_product`). When the queried specification is GR(1) too,
`_product_with_spec_gr1` keeps the query native as well; when it is general
LTL, `_product_with_nbw` synchronises with a nondeterministic Buchi automaton
for the query only. This split is what the paper's Theorem 3 (GR(1)--LTL,
PSPACE-complete) and Theorem 4 (GR(1)--GR(1), NP-complete) separate.

`_run_native_gr1_core` is the shared driver for all four queries and follows
Algorithm 1:

    per winner set W:
      line 2  `_ensure_loser_punishment_cache` -> Pun_l via `generatepun`
      line 3  `build_native_GPar_L_from_intersections` -> hat{H}_W
      line 4  `_solve_existence_on_candidate` -> shortest accepted lasso

Witness search comes in an explicit-graph form and an on-the-fly form
(`_product_arrays_with_nbw_on_the_fly`, `_shortest_gr1_ltl_fair_lasso_on_the_fly`).
The on-the-fly form never materialises the query product: it walks the
product as flat arrays, which is what keeps the GR(1)--LTL agent-scaling runs
inside the memory budget at the sizes reported in the paper's Figure 5.

`_minimise_lasso_by_valuation` post-processes a returned lasso by collapsing
repetitions that are indistinguishable in the projected valuation sequence.
That is a projection-level tidy-up of an already optimal product lasso, and
it is subject to Remark 1: minimality is relative to the chosen product
construction.

Entry points `enash_gr1_native`, `anash_gr1_native`, `nonemptiness_gr1_native`
and `crs_gr1_native` mirror the automata-route functions of the same name.
"""

import copy
import itertools
import math
import os
import time
import warnings

from igraph import Graph

from gltl2gpar import (
    generate_coal_dir,
    get_next_mstate,
    get_next_mstate_cgs,
    sequencer_cgs_single,
    sequencer_rmg_single,
)
from srmlutil import productInit, getValuation
from utils import (
    num2name,
    replace_symbols,
    printSynthSigmaDetails,
    printSynthSigmaDetails_crs,
    save_lasso_to_file,
    write_strategy_certificate,
    graph_product,
    check_draw_flag,
    check_verbose_flag,
    check_pbls_flag,
    check_optmaxsat_flag,
    check_bruteforce_flag,
    check_direct_lasso_flag,
    check_strategy_flag,
)
from generatepun import compute_pun_gr1
from gr1 import parse_gr1, update_index, is_gr1
from direct_lasso import (
    shortest_fair_lasso,
    _allowed_sccs,
    _bfs_dists,
    _greedy_cover_loop_bound,
    _mask_bfs_from_root,
    _path_from_pred,
)


class NativeGR1GoalInfo:
    r"""A player's GR(1) goal compiled to a Streett monitor.

    Holds the parsed assumptions and guarantees plus the monitor indices that
    track how far each conjunct has progressed. Keeping the goal in this form
    -- rather than determinising an LTL automaton for it -- is what makes the
    GR(1) settings polynomial in the goal (Theorems 3 and 4) where LTL--LTL is
    doubly exponential (Theorem 2).
    """
    def __init__(self, idx, name, formula, alphabets):
        r"""Parse a player's GR(1) goal into assumption and guarantee conjunct lists."""
        self.idx = idx
        self.name = name
        self.formula = formula
        self.alphabets = list(alphabets)
        self.alpha_set = set(self.alphabets)
        self.assumptions, self.guarantees = parse_gr1(formula)
        self.m = len(self.assumptions)
        self.n = len(self.guarantees)

    def init_state(self, valuation):
        r"""Initial monitor state: both conjunct indices at 0."""
        return self.next_state((0, 0), valuation)

    def next_state(self, state, valuation):
        r"""Advance the monitor on one valuation.

        Each index cycles through its own conjunct list, moving on whenever the
        current conjunct holds (`gr1.update_index`). Index 0 recurring therefore
        witnesses that every conjunct on that side recurs.
        """
        a_idx, g_idx = state
        valuation = set(valuation) if valuation is not None else set()
        a_next = update_index(a_idx, self.assumptions, valuation)
        g_next = update_index(g_idx, self.guarantees, valuation)
        return a_next, g_next

    def streett_pair_sets(self, G, attr_key="gr1_state"):
        r"""The goal as Streett pairs over product states.

        A GR(1) implication holds iff either some assumption stops recurring or
        every guarantee keeps recurring, which is exactly a Streett condition on
        the monitor indices -- no LTL automaton and no determinisation.
        """
        if self.m == 0:
            E = set(range(G.vcount()))
        else:
            E = set()
            for v in G.vs:
                st_map = v[attr_key] if attr_key in v.attributes() else {}
                if self.name not in st_map:
                    continue
                st = st_map[self.name]
                if st[0] == 0:
                    E.add(v.index)

        if self.n == 0:
            C = set(range(G.vcount()))
        else:
            C = set()
            for v in G.vs:
                st_map = v[attr_key] if attr_key in v.attributes() else {}
                if self.name not in st_map:
                    continue
                st = st_map[self.name]
                if st[1] == 0:
                    C.add(v.index)

        return E, C


def _log_mrs_graph_counts_from_graph(graph, stage="restricted_acceptance", winners=None, method=None):
    r"""Emit an [MRS_GRAPH] size marker for the evaluation logger."""
    if os.environ.get("YNOT_LOG_MRS_GRAPH_COUNTS", "0") != "1":
        return
    if graph is None:
        return
    try:
        parts = [
            "[MRS_GRAPH]",
            f"stage={stage}",
            f"states={graph.vcount()}",
            f"edges={graph.ecount()}",
        ]
        if winners is not None:
            parts.append("winners=" + ",".join(str(x) for x in winners))
        if method:
            parts.append(f"method={method}")
        print(" ".join(parts))
    except Exception:
        pass


def _log_mrs_graph_counts_from_witness(witness, winners=None):
    r"""Emit an [MRS_GRAPH] size marker taken from a witness result."""
    if witness is None:
        return
    graph = witness.get("accept_graph") if isinstance(witness, dict) else None
    method = witness.get("lasso_method") if isinstance(witness, dict) else None
    _log_mrs_graph_counts_from_graph(graph, stage="restricted_acceptance", winners=winners, method=method)


class NativeGR1SpecInfo:
    r"""The queried specification compiled to a GR(1) monitor.

    Present only when the query is itself in GR(1); a general LTL query goes
    through `_product_with_nbw` instead.
    """
    def __init__(self, formula, alphabets):
        r"""Parse the queried GR(1) specification into assumptions and guarantees."""
        self.formula = formula
        self.alphabets = list(alphabets) if alphabets is not None else []
        self.alpha_set = set(self.alphabets)
        self.assumptions, self.guarantees = parse_gr1(formula)
        self.m = len(self.assumptions)
        self.n = len(self.guarantees)

    def init_state(self, valuation):
        r"""Initial monitor state for the queried specification."""
        return self.next_state((0, 0), valuation)

    def next_state(self, state, valuation):
        r"""Advance the specification monitor on one valuation."""
        a_idx, g_idx = state
        valuation = set(valuation) if valuation is not None else set()
        a_next = update_index(a_idx, self.assumptions, valuation)
        g_next = update_index(g_idx, self.guarantees, valuation)
        return a_next, g_next

    def streett_pair_sets(self, G, attr_key="spec_gr1_state"):
        r"""The queried specification as Streett pairs over product states."""
        if self.m == 0:
            E = set(range(G.vcount()))
        else:
            E = set(v.index for v in G.vs if v[attr_key][0] == 0)
        if self.n == 0:
            C = set(range(G.vcount()))
        else:
            C = set(v.index for v in G.vs if v[attr_key][1] == 0)
        return E, C


def _set_graph_labels(G):
    r"""Give every vertex a stable name equal to its index."""
    if G.ecount() > 0 and "label" in G.es.attributes():
        G.es["word"] = [lbl for lbl in G.es["label"]]
        G.es["label"] = [None for _ in G.es]
    elif "word" not in G.es.attributes():
        G.es["word"] = [set() for _ in G.es]
    G.vs["name"] = [v.index for v in G.vs]


def _freeze_key(x):
    r"""Hashable key for a nested state label."""
    if isinstance(x, dict):
        return ("dict", tuple(sorted((str(k), _freeze_key(v)) for k, v in x.items())))
    if isinstance(x, (set, frozenset)):
        return ("set", tuple(sorted(_freeze_key(v) for v in x)))
    if isinstance(x, (list, tuple)):
        return ("seq", tuple(_freeze_key(v) for v in x))
    try:
        hash(x)
        return x
    except Exception:
        return repr(x)


def _vertex_streett_partition_key(v):
    r"""Signature of a vertex for the Streett-quotient reduction.

    Two vertices may only be merged when they agree on everything acceptance
    can observe: valuation and monitor mode.
    """
    attrs = set(v.attributes())
    colour = v["colour"] if "colour" in attrs else None
    val = v["val"] if "val" in attrs else None
    colour_key = None
    if isinstance(colour, dict):
        colour_key = tuple(sorted((str(k), _freeze_key(vv)) for k, vv in colour.items()))
    else:
        colour_key = _freeze_key(colour)

    extras = []
    # Preserve monitor states and game-role attributes that affect Streett/Rabin solving.
    for attr in ("gr1_state", "spec_gr1_state", "itd", "prior", "game_state", "dsw_state", "m_idx", "base_idx"):
        if attr in attrs:
            extras.append((attr, _freeze_key(v[attr])))
    return (_freeze_key(val), colour_key, tuple(extras))


def _streett_graph_reduce_quotient(g):
    r"""Bisimulation-style quotient of a Streett product graph.

    Refines the partition induced by `_vertex_streett_partition_key` until it
    is stable under the transition relation, then collapses each block. The
    quotient preserves the accepted language; per Remark 1 the *optimum* it
    exposes is still relative to the product actually constructed.
    """
    if g.vcount() <= 1:
        if "name" in g.vs.attributes():
            g.vs["name"] = [i for i in range(g.vcount())]
        return g

    # Trim unreachable from init (0), preserving semantics for our emptiness/game checks.
    try:
        reachable = set(g.bfs(0)[0])
    except Exception:
        reachable = set(range(g.vcount()))
    if len(reachable) != g.vcount():
        to_delete = [v.index for v in g.vs if v.index not in reachable]
        if to_delete:
            g.delete_vertices(to_delete)
    if g.vcount() <= 1:
        if "name" in g.vs.attributes():
            g.vs["name"] = [i for i in range(g.vcount())]
        return g

    out_edges = [[] for _ in range(g.vcount())]
    for e in g.es:
        w = frozenset(e["word"]) if "word" in e.attributes() else frozenset()
        out_edges[e.source].append((w, e.target))

    blocks = {}
    for v in g.vs:
        blocks.setdefault(_vertex_streett_partition_key(v), []).append(v.index)
    partition = [set(b) for b in blocks.values()]

    changed = True
    while changed:
        changed = False
        block_of = {}
        for bi, b in enumerate(partition):
            for u in b:
                block_of[u] = bi
        new_partition = []
        for block in partition:
            sig_map = {}
            for u in block:
                trans = {}
                for w, t in out_edges[u]:
                    trans.setdefault(w, set()).add(block_of[t])
                sig = tuple(sorted((w, tuple(sorted(ts))) for w, ts in trans.items()))
                sig_map.setdefault(sig, set()).add(u)
            if len(sig_map) == 1:
                new_partition.append(block)
            else:
                changed = True
                new_partition.extend(sig_map.values())
        partition = new_partition

    if len(partition) == g.vcount():
        if "name" in g.vs.attributes():
            g.vs["name"] = [i for i in range(g.vcount())]
        return g

    rep_for_block = [next(iter(b)) for b in partition]
    new_g = Graph(directed=True)
    new_g.add_vertices(len(partition))

    for i, rep in enumerate(rep_for_block):
        for attr in g.vs.attributes():
            new_g.vs[i][attr] = copy.copy(g.vs[rep][attr])

    block_of = {}
    for bi, b in enumerate(partition):
        for u in b:
            block_of[u] = bi

    edge_seen = set()
    edge_pairs = []
    edge_words = []
    for e in g.es:
        src = block_of[e.source]
        tgt = block_of[e.target]
        w = frozenset(e["word"]) if "word" in e.attributes() else frozenset()
        key = (src, tgt, w)
        if key in edge_seen:
            continue
        edge_seen.add(key)
        edge_pairs.append((src, tgt))
        edge_words.append(set(w))

    if edge_pairs:
        new_g.add_edges(edge_pairs)
        new_g.es["word"] = edge_words

    if "name" in new_g.vs.attributes():
        new_g.vs["name"] = [i for i in range(new_g.vcount())]
    return new_g


def _reduce_streett_graph(g, streett_mode=None, stage="graph", verbose=False):
    """
    Native GR(1) analogue of LTL `-t/-m`:
    - tight: safe Streett-aware quotient (used on the native product arena `GPar`).
    - small: same safe quotient, and additionally applied by the caller to acceptance products.
    """
    if streett_mode not in ("tight", "small"):
        return g
    if g is None or g.vcount() <= 1:
        return g

    before_v, before_e = g.vcount(), g.ecount()
    t0 = time.time() * 1000
    H = _streett_graph_reduce_quotient(g)
    log_reductions = os.environ.get("YNOT_LOG_REDUCTIONS", "0") == "1"
    if verbose or log_reductions:
        try:
            after_v, after_e = H.vcount(), H.ecount()
            dt = time.time() * 1000 - t0
            print(
                f"[GR1 Native/{streett_mode}] reduced {stage}: "
                f"states {before_v}->{after_v}, edges {before_e}->{after_e} "
                f"({dt:.1f} ms)"
            )
        except Exception:
            pass

    return H


def _goal_token(pl_name, st):
    r"""Label token 'player-<monitor state>' used inside product labels."""
    return f"{pl_name}-A{st[0]}-G{st[1]}"


def _monitor_state_from_vertex_label(label, pl_name):
    # Optional fallback parser if attr is missing.
    r"""Read one player's monitor state out of a product vertex label."""
    for x in label:
        if isinstance(x, str) and x.startswith(pl_name + "-A"):
            try:
                body = x[len(pl_name) + 2:]  # "A{i}-G{j}"
                a_part, g_part = body.split("-G")
                a_idx = int(a_part)
                g_idx = int(g_part)
                return a_idx, g_idx
            except Exception:
                continue
    return 0, 0


def _build_goal_infos(modules):
    r"""Parse every player's GR(1) goal into a `NativeGR1GoalInfo`."""
    infos = []
    for idx, m in enumerate(modules):
        pl_name = list(m[1])[0]
        formula = list(m[5])[0]
        alphabets = list(m[6])
        infos.append(NativeGR1GoalInfo(idx, pl_name, formula, alphabets))
    return infos


def _dummy_colour_tuple(modules):
    r"""Neutral colour map, for vertices whose priorities are unused."""
    return {list(m[1])[0]: 0 for m in modules}


def _build_m_successor_lookup_by_label(M):
    """Map base arena successors by their valuation label for O(1) transition lookup."""
    lookup = []
    for i in range(M.vcount()):
        row = {}
        for s in M.successors(i):
            try:
                key = frozenset(M.vs[s]["label"][1])
            except Exception:
                key = frozenset()
            row[key] = s
        lookup.append(row)
    return lookup


def build_native_gr1_product_rmg(modules, M, goal_infos):
    r"""Build the native GR(1) product arena for an RMG.

    Pairs each Kripke state with every player's Streett monitor state,
    exploring forward from the initial state. No LTL automaton is constructed
    for any goal.
    """
    state_to_idx = {}
    dir_cache = {}
    dir_proj_cache = {}
    m_succ_lookup = _build_m_successor_lookup_by_label(M)
    goal_names = [gi.name for gi in goal_infos]
    goal_alpha_sets = [gi.alpha_set for gi in goal_infos]
    goal_delta_caches = [dict() for _ in goal_infos]

    colour_tuple = _dummy_colour_tuple(modules)
    labels = [set(["init"])]
    colours = [colour_tuple]
    vals = [None]
    gr1_vecs = [tuple()]
    m_idxs = [None]
    state_to_idx[("init",)] = 0

    queue = []
    edge_pairs = []
    edge_words = []
    for idx, state in enumerate(productInit(modules)):
        state_label = getValuation(state)
        if state_label is None:
            state_label = ()
        valuation0 = set(M.vs[idx]["label"][1])
        gr1_vec = tuple(gi.init_state(valuation0.intersection(gi.alpha_set)) for gi in goal_infos)

        label_items = [f"M-{idx}"]
        key = (idx,) + gr1_vec
        labels.append(set(label_items))
        colours.append(colour_tuple)
        vals.append(tuple(state_label))
        gr1_vecs.append(gr1_vec)
        m_idxs.append(idx)
        v_idx = len(labels) - 1
        state_to_idx[key] = v_idx
        queue.append(v_idx)

        # pre-init transition
        d_init = tuple(frozenset(state_label))
        edge_pairs.append((0, v_idx))
        edge_words.append(set(d_init))

    qpos = 0
    while qpos < len(queue):
        cur_idx = queue[qpos]
        qpos += 1
        cur_val = vals[cur_idx]
        cur_gr1_vec = gr1_vecs[cur_idx]
        cur_m_idx = m_idxs[cur_idx]
        cur_val_key = frozenset(cur_val) if cur_val is not None else frozenset()
        dirs = dir_cache.get(cur_val_key)
        if dirs is None:
            dirs = [tuple(d) for d in generate_coal_dir(cur_val, modules)]
            dir_cache[cur_val_key] = dirs
        succ_row = m_succ_lookup[cur_m_idx]
        for d in dirs:
            d = tuple(d)
            d_key = frozenset(d)
            next_m_idx = succ_row.get(d_key)
            if next_m_idx is None:
                continue
            next_mstate = f"M-{next_m_idx}"
            proj_vals = dir_proj_cache.get(d_key)
            if proj_vals is None:
                proj_vals = tuple(d_key.intersection(alpha) for alpha in goal_alpha_sets)
                dir_proj_cache[d_key] = proj_vals
            next_vec_list = []
            for gi_idx, gi in enumerate(goal_infos):
                cur_st = cur_gr1_vec[gi_idx]
                proj = proj_vals[gi_idx]
                cache = goal_delta_caches[gi_idx]
                ckey = (cur_st, proj)
                nxt_st = cache.get(ckey)
                if nxt_st is None:
                    nxt_st = gi.next_state(cur_st, proj)
                    cache[ckey] = nxt_st
                next_vec_list.append(nxt_st)
            next_gr1_vec = tuple(next_vec_list)
            label_items = [next_mstate]
            key = (next_m_idx,) + next_gr1_vec
            tgt_idx = state_to_idx.get(key)
            if tgt_idx is None:
                labels.append(set(label_items))
                colours.append(colour_tuple)
                vals.append(d)
                gr1_vecs.append(next_gr1_vec)
                m_idxs.append(next_m_idx)
                tgt_idx = len(labels) - 1
                state_to_idx[key] = tgt_idx
                queue.append(tgt_idx)
            edge_pairs.append((cur_idx, tgt_idx))
            edge_words.append(set(d))

    GPar = Graph(n=len(labels), directed=True)
    if edge_pairs:
        GPar.add_edges(edge_pairs)
        GPar.es["word"] = edge_words
    GPar.vs["label"] = labels
    GPar.vs["colour"] = colours
    GPar.vs["val"] = vals
    if len(goal_infos) == 0:
        GPar.vs["gr1_state"] = [{} for _ in labels]
    else:
        GPar.vs["gr1_state"] = [
            ({goal_names[i]: vec[i] for i in range(len(goal_infos))} if len(vec) > 0 else {})
            for vec in gr1_vecs
        ]
    GPar.vs["m_idx"] = m_idxs
    _set_graph_labels(GPar)
    return GPar


def build_native_gr1_product_cgs(modules, M, goal_infos):
    r"""Build the native GR(1) product arena for a CGS.

    The CGS counterpart of `build_native_gr1_product_rmg`; product edges carry
    the joint action, so each edge still projects onto exactly one arena
    transition.
    """
    GPar = Graph(directed=True)
    state_to_idx = {}

    colour_tuple = _dummy_colour_tuple(modules)
    goal_names = [gi.name for gi in goal_infos]
    init_env_label = list(M.vs[0]["label"][1])
    init_consumed = set(init_env_label)
    gr1_state = {}
    for gi in goal_infos:
        gr1_state[gi.name] = gi.init_state(init_consumed.intersection(gi.alpha_set))

    label_items = ["M-0"] + [_goal_token(gi.name, gr1_state[gi.name]) for gi in goal_infos]
    GPar.add_vertex(label=set(["M-0"]), colour=colour_tuple, val=frozenset(init_env_label), gr1_state=gr1_state, m_idx=0)
    key0 = tuple([0] + [gr1_state[name] for name in goal_names])
    state_to_idx[key0] = 0

    queue = [0]
    edge_pairs = []
    edge_words = []
    qpos = 0
    while qpos < len(queue):
        cur_idx = queue[qpos]
        qpos += 1
        cur = GPar.vs[cur_idx]
        for d in generate_coal_dir(cur["val"], modules):
            d = tuple(d)
            nxt = get_next_mstate_cgs(cur, d, M)
            if nxt is None:
                continue
            next_mstate, nextLabel = nxt
            if d is not None:
                if "matching_pennies_player_1_var" in d:
                    nextLabel.append("matching_pennies_player_1_var")
                if "matching_pennies_player_2_var" in d:
                    nextLabel.append("matching_pennies_player_2_var")
            consumed = set(nextLabel)
            if d is not None:
                consumed |= set(d)

            next_gr1_state = {}
            for gi in goal_infos:
                cur_st = cur["gr1_state"][gi.name]
                next_gr1_state[gi.name] = gi.next_state(cur_st, consumed.intersection(gi.alpha_set))

            label_items = [next_mstate]
            key = tuple([int(next_mstate.split("-")[1])] + [next_gr1_state[name] for name in goal_names])
            tgt_idx = state_to_idx.get(key)
            if tgt_idx is None:
                next_m_idx = int(next_mstate.split("-")[1])
                GPar.add_vertex(
                    label=set(label_items),
                    colour=colour_tuple,
                    val=frozenset(nextLabel),
                    gr1_state=next_gr1_state,
                    m_idx=next_m_idx,
                )
                tgt_idx = GPar.vcount() - 1
                state_to_idx[key] = tgt_idx
                queue.append(tgt_idx)
            edge_pairs.append((cur_idx, tgt_idx))
            edge_words.append(set(d))

    if edge_pairs:
        GPar.add_edges(edge_pairs)
        GPar.es["word"] = edge_words
    _set_graph_labels(GPar)
    return GPar


def build_native_gr1_product(modules, M, cgsFlag, streett_mode=None, verbose=False):
    r"""Build the native GR(1) product arena (Algorithm 1 line 1, GR(1) route).

    Dispatches on CGS vs RMG and optionally reduces the result
    (`streett_mode` = 'small' or 'tight'). Returns the product together with
    the per-player `NativeGR1GoalInfo` records that later steps use to read
    off acceptance.
    """
    goal_infos = _build_goal_infos(modules)
    if cgsFlag:
        GPar = build_native_gr1_product_cgs(modules, M, goal_infos)
    else:
        GPar = build_native_gr1_product_rmg(modules, M, goal_infos)
    # Native GR(1) analogue of LTL -t/-m: reduce product arena with monitor-state-safe quotient.
    GPar = _reduce_streett_graph(GPar, streett_mode=streett_mode, stage="GPar", verbose=verbose)
    return GPar, goal_infos


def _extract_base_idx_from_label(label):
    r"""Recover the base product index from a sequentialised vertex label."""
    for x in label:
        if isinstance(x, str) and x.startswith("M-"):
            try:
                return int(x.split("-")[1])
            except Exception:
                return None
    return None


def _controlled_vars(module_entry):
    r"""Variables controlled by one module."""
    try:
        return set(str(x) for x in list(module_entry[2]))
    except Exception:
        return set()


def _intermediate_coalition_key(label):
    r"""Base state and coalition action of an intermediate vertex."""
    base_idx = None
    coalition_part = None
    for x in label:
        if isinstance(x, int):
            base_idx = x
        elif not isinstance(x, str):
            try:
                coalition_part = frozenset(list(x))
            except Exception:
                pass
    return base_idx, coalition_part


def _compute_secure_edge_set_for_loser(GPar, TTPG_j, pun_states, pl_idx, modules):
    r"""Secure edges for one loser -- the Sec_l condition of Definition 2.

    An edge e is secure for player l when, holding the coalition's part of
    e's joint action fixed, *every* reply available to l leads into l's
    punishing region Pun_l. Edges that fail this test are dropped, which is
    what stops the witness from passing through a position where the deviator
    could escape punishment.

    The native counterpart of `utils.compute_secure_edge_set_for_loser`.
    """
    pun_states = set(pun_states)
    coalition_vars = set()
    for k, m in enumerate(modules):
        if k == pl_idx:
            continue
        coalition_vars |= _controlled_vars(m)

    intermed_map = {}
    for v in TTPG_j.vs:
        try:
            if not v["itd"]:
                continue
        except KeyError:
            continue
        b_idx, coal_key = _intermediate_coalition_key(v["label"])
        if b_idx is None or coal_key is None:
            continue
        intermed_map[(b_idx, coal_key)] = v.index

    try:
        succ_lists = TTPG_j["__succ_lists_cache"]
    except Exception:
        succ_lists = [TTPG_j.successors(i) for i in range(TTPG_j.vcount())]
        try:
            TTPG_j["__succ_lists_cache"] = succ_lists
        except Exception:
            pass

    secure_edges = set()
    for e in GPar.es:
        s = e.source
        coal_key = frozenset(set(e["word"]).intersection(coalition_vars))
        u = intermed_map.get((s, coal_key))
        if u is None:
            continue
        succs = succ_lists[u]
        if succs and all(t in pun_states for t in succs):
            secure_edges.add(e.index)
    return secure_edges


def build_native_GPar_L(GPar, losers, PUN_by_player, secure_edges_by_player):
    r"""Restrict the native product to the losers' regions and secure edges."""
    if not losers:
        return copy.copy(GPar)

    allowed_states = set(range(GPar.vcount()))
    for pl_name in losers:
        allowed_states &= set(PUN_by_player.get(pl_name, []))

    H = copy.copy(GPar)
    if 0 not in allowed_states:
        H.delete_vertices(list(range(H.vcount())))
        return H

    to_del_e = []
    for e in H.es:
        if e.source not in allowed_states or e.target not in allowed_states:
            to_del_e.append(e.index)
            continue
        for pl_name in losers:
            if e.index not in secure_edges_by_player.get(pl_name, set()):
                to_del_e.append(e.index)
                break
    if to_del_e:
        H.delete_edges(sorted(set(to_del_e)))

    to_del_v = [v.index for v in H.vs if v["name"] not in allowed_states]
    if to_del_v:
        H.delete_vertices(to_del_v)

    return H


def build_native_GPar_L_from_intersections(GPar, allowed_states, allowed_secure_edges=None):
    r"""Build hat{H}_W from pre-intersected state and edge sets.

    Algorithm 1 line 3 on the native route. Edges are filtered before
    vertices are deleted so that the supplied edge indices still refer to the
    original graph.
    """
    allowed_states = set(allowed_states)
    if not allowed_states or 0 not in allowed_states:
        return Graph(directed=True)

    H = copy.copy(GPar)
    to_del_e = []
    for e in H.es:
        if e.source not in allowed_states or e.target not in allowed_states:
            to_del_e.append(e.index)
            continue
        if allowed_secure_edges is not None and e.index not in allowed_secure_edges:
            to_del_e.append(e.index)
    if to_del_e:
        H.delete_edges(sorted(set(to_del_e)))

    to_del_v = [v.index for v in H.vs if v["name"] not in allowed_states]
    if to_del_v:
        H.delete_vertices(to_del_v)
    return H


def _parity_dim_to_streett_pairs(G, dim_name):
    r"""Convert one parity dimension into the equivalent Streett pairs."""
    pairs = []
    if G.vcount() == 0:
        return pairs
    max_p = 0
    for v in G.vs:
        try:
            p = v["colour"][dim_name]
        except Exception:
            continue
        if p > max_p:
            max_p = p

    for i in range((max_p // 2) + 1):
        odd = 2 * i + 1
        E = set(v.index for v in G.vs if dim_name in v["colour"] and v["colour"][dim_name] == odd)
        C = set(v.index for v in G.vs if dim_name in v["colour"] and v["colour"][dim_name] % 2 == 0 and v["colour"][dim_name] <= 2 * i)
        if E or C:
            pairs.append((E, C, f"parity:{dim_name}:{i}"))
    return pairs


def _reachable_vertices(G, init_idx=0):
    r"""Vertices reachable from the initial state."""
    if G.vcount() == 0 or init_idx >= G.vcount():
        return set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bfs = G.bfs(init_idx)
    if isinstance(bfs, tuple):
        return set(bfs[0])
    return set(bfs)


def _is_nontrivial_scc(G, comp):
    r"""True when a component can host a non-empty loop."""
    if len(comp) > 1:
        return True
    v = comp[0]
    return G.are_connected(v, v)


def _scc_satisfies_streett(comp_set, streett_pairs):
    r"""True when a component satisfies every Streett pair."""
    for E, C, _name in streett_pairs:
        if (comp_set & E) and not (comp_set & C):
            return False
    return True


def _scc_satisfies_rabin(comp_set, rabin_pair):
    r"""True when a component satisfies a Rabin pair."""
    if rabin_pair is None:
        return True
    E, C, _name = rabin_pair
    return bool(comp_set & E) and not bool(comp_set & C)


def _nontrivial_sccs_within(G, vertices):
    r"""Non-trivial SCCs of the subgraph induced by a vertex set."""
    vertices = sorted(set(vertices))
    if not vertices:
        return []

    sub = G.subgraph(vertices)
    out = []
    for comp in sub.components(mode="STRONG"):
        comp_set = set(vertices[i] for i in comp)
        comp_list = list(comp_set)
        if _is_nontrivial_scc(G, comp_list):
            out.append(comp_set)
    return out


def _accepting_cycle_components(G, seed_set, streett_pairs, rabin_pair=None):
    """
    Return SCCs that can host an accepting cycle.

    SCC-level Rabin checks must be done after removing the forbidden C states;
    otherwise a large SCC containing both a bad vertex and a valid accepting
    subcycle is rejected. Streett pruning has the same shape: if an SCC visits
    E without any matching C, an accepting cycle must avoid those E vertices.
    """
    work = [set(seed_set)]
    if rabin_pair is not None:
        _E, C, _name = rabin_pair
        work = _nontrivial_sccs_within(G, set(seed_set) - set(C))

    accepted = []
    while work:
        comp_set = set(work.pop())
        if not comp_set:
            continue
        if not _is_nontrivial_scc(G, list(comp_set)):
            continue

        pruned = False
        for E, C, _name in streett_pairs:
            if (comp_set & E) and not (comp_set & C):
                remaining = comp_set - set(E)
                if remaining:
                    work.extend(_nontrivial_sccs_within(G, remaining))
                pruned = True
                break
        if pruned:
            continue

        if rabin_pair is not None:
            E, _C, _name = rabin_pair
            if not (comp_set & E):
                continue

        accepted.append(comp_set)

    return accepted


def _shortest_path_vertices(G, src, dst, restrict_to=None):
    r"""Shortest path between two vertices, optionally restricted."""
    if src == dst:
        return [src]
    if restrict_to is None:
        path = G.get_shortest_paths(src, to=dst, mode="OUT", output="vpath")[0]
        return path

    allowed = set(restrict_to)
    sub = G.subgraph(sorted(allowed))
    orig_to_sub = {orig: i for i, orig in enumerate(sorted(allowed))}
    sub_to_orig = {i: orig for orig, i in orig_to_sub.items()}
    path_sub = sub.get_shortest_paths(orig_to_sub[src], to=orig_to_sub[dst], mode="OUT", output="vpath")[0]
    return [sub_to_orig[i] for i in path_sub]


def _cycle_through_targets(G, comp_set, targets):
    r"""A cycle inside a component visiting every required target set."""
    comp_list = sorted(comp_set)
    if not targets:
        targets = [comp_list[0]]

    # Ensure targets are in SCC and unique while preserving order.
    seen = set()
    targets = [t for t in targets if t in comp_set and (t not in seen and not seen.add(t))]
    if not targets:
        targets = [comp_list[0]]

    if len(targets) == 1:
        root = targets[0]
        if G.are_connected(root, root):
            return [root, root]
        # Find any cycle through root inside the SCC.
        for u in G.successors(root):
            if u not in comp_set:
                continue
            back = _shortest_path_vertices(G, u, root, restrict_to=comp_set)
            if back:
                return [root] + back
        return None

    cycle = []
    for idx in range(len(targets)):
        u = targets[idx]
        v = targets[(idx + 1) % len(targets)]
        path = _shortest_path_vertices(G, u, v, restrict_to=comp_set)
        if not path:
            return None
        if not cycle:
            cycle.extend(path)
        else:
            cycle.extend(path[1:])

    if cycle[0] != cycle[-1]:
        cycle.append(cycle[0])
    return cycle


def _build_lasso_witness_graph(G, lasso_vertex_seq):
    r"""Materialise a returned lasso as a small standalone witness graph."""
    edge_ids = []
    for u, v in zip(lasso_vertex_seq, lasso_vertex_seq[1:]):
        try:
            eid = G.get_eid(u, v)
        except Exception:
            edges = G.es.select(_source=u, _target=v)
            if len(edges) == 0:
                continue
            eid = edges[0].index
        edge_ids.append(eid)

    if edge_ids:
        return G.subgraph_edges(edge_ids, delete_vertices=False)
    # Degenerate case
    H = G.copy()
    H.delete_edges(None)
    return H


def _parity_encode_acceptance_pairs(G, streett_pairs, rabin_pair=None):
    """
    Convert Streett/Rabin acceptance (as sets of vertices) into a *conjunction of parity dimensions*
    so we can reuse PBLS/OPT-MAXSAT/bruteforce minimal-lasso solvers.

    - Each Streett(1) pair (E,C) becomes a 3-priority parity dimension:
        0 on C, 1 on (E\\C), 2 elsewhere.
      For lassos, this is equivalent to: (cycle hits E) => (cycle hits C).

    - Each Rabin(1) pair (E,C) becomes two parity dimensions:
        hit-E: 0 on E, 1 elsewhere   (cycle must include some E)
        avoid-C: 1 on C, 2 elsewhere (cycle must avoid C)
    """
    if G is None or G.vcount() == 0:
        return G, []

    H = G.copy()
    n = H.vcount()

    if "name" not in H.vs.attributes():
        H.vs["name"] = [v.index for v in H.vs]

    base_colours = None
    if "colour" in H.vs.attributes():
        base_colours = H.vs["colour"]

    colours = []
    for i in range(n):
        c = {}
        if base_colours is not None and isinstance(base_colours[i], dict):
            c.update(copy.copy(base_colours[i]))
        colours.append(c)

    dims = []

    for idx, (E, C, name) in enumerate(streett_pairs or []):
        dim = f"streett:{idx}"
        if name:
            dim = f"{dim}:{name}"
        dims.append(dim)
        E = set(E) if E is not None else set()
        C = set(C) if C is not None else set()
        for v in range(n):
            if v in C:
                colours[v][dim] = 0
            elif v in E:
                colours[v][dim] = 1
            else:
                colours[v][dim] = 2

    if rabin_pair is not None:
        E, C, name = rabin_pair
        tag = f":{name}" if name else ""
        dim_hit = f"rabin_hitE{tag}"
        dim_avoid = f"rabin_avoidC{tag}"
        dims.extend([dim_hit, dim_avoid])
        E = set(E) if E is not None else set()
        C = set(C) if C is not None else set()
        for v in range(n):
            colours[v][dim_hit] = 0 if v in E else 1
            colours[v][dim_avoid] = 1 if v in C else 2

    H.vs["colour"] = colours
    return H, dims


def _lasso_names_to_vertices(G, names):
    r"""Map lasso vertex names back to indices."""
    if not names:
        return []
    name_to_vid = {}
    for v in G.vs:
        if "name" in v.attributes():
            name_to_vid[v["name"]] = v.index
    try:
        return [name_to_vid[n] for n in names]
    except Exception:
        return None


def generalized_accepting_lasso(G, streett_pairs, rabin_pair=None, need_witness=True):
    r"""Find an accepting lasso for a generalised Streett (optionally Rabin)
    condition.

    Existence-oriented: it locates a component that satisfies the condition
    and builds *some* lasso through it. The MRS searches
    (`_shortest_gr1_ltl_fair_lasso`, `pbls_opt`) are what return a *shortest*
    one; this is the non-optimising path used when only a yes/no answer is
    needed.
    """
    if G.vcount() == 0:
        return None

    reachable = _reachable_vertices(G, 0)
    if 0 not in reachable:
        return None

    components = G.components(mode="STRONG")
    candidates = []
    for comp in components:
        comp_set = set(comp)
        if not (comp_set & reachable):
            continue
        if not _is_nontrivial_scc(G, comp):
            continue
        candidates.extend(_accepting_cycle_components(G, comp_set, streett_pairs, rabin_pair))

    if not candidates:
        return None

    best = None
    for comp_set in candidates:
        targets = []
        for E, C, _name in streett_pairs:
            if comp_set & E:
                # choose a witness C vertex
                cands = sorted(comp_set & C)
                if cands:
                    targets.append(cands[0])
        if rabin_pair is not None:
            E, _C, _name = rabin_pair
            cands = sorted(comp_set & E)
            if cands:
                targets.append(cands[0])

        cycle = _cycle_through_targets(G, comp_set, targets)
        if not cycle:
            continue
        start = cycle[0]
        prefix = G.get_shortest_paths(0, to=start, mode="OUT", output="vpath")[0]
        if not prefix:
            continue

        lasso_vertices = prefix + cycle[1:]
        prefix_names = [G.vs[v]["name"] for v in prefix]
        cycle_names = [G.vs[v]["name"] for v in cycle]
        lasso_names = [G.vs[v]["name"] for v in lasso_vertices]

        # Even in "existence-only" mode we must validate that the SCC can host an
        # actual accepting lasso, not just satisfy acceptance setwise.
        if not need_witness:
            return {
                "comp_set": comp_set,
                "prefix_vertices": prefix,
                "cycle_vertices": cycle,
                "lasso_vertices": lasso_vertices,
                "witness_graph": None,
                "prefix_names": prefix_names,
                "cycle_names": cycle_names,
                "lasso_names": lasso_names,
            }

        score = (len(lasso_vertices), len(cycle), len(comp_set))
        if best is None or score < best["score"]:
            witness_graph = _build_lasso_witness_graph(G, lasso_vertices)
            best = {
                "score": score,
                "comp_set": comp_set,
                "prefix_vertices": prefix,
                "cycle_vertices": cycle,
                "lasso_vertices": lasso_vertices,
                "prefix_names": prefix_names,
                "cycle_names": cycle_names,
                "lasso_names": lasso_names,
                "witness_graph": witness_graph,
            }

    if best is None:
        return None

    return best


def _attach_base_gr1_state(product_graph, base_graph):
    r"""Carry the base GR(1) monitor state into a derived product."""
    if "gr1_state" not in base_graph.vs.attributes():
        return product_graph
    gr1_states = []
    for v in product_graph.vs:
        try:
            base_idx = v["label"][0]
        except Exception:
            base_idx = None
        if base_idx is None:
            gr1_states.append({})
        else:
            gr1_states.append(copy.copy(base_graph.vs[base_idx]["gr1_state"]))
    product_graph.vs["gr1_state"] = gr1_states
    if "name" not in product_graph.vs.attributes():
        product_graph.vs["name"] = [vx.index for vx in product_graph.vs]
    return product_graph


def _product_with_spec_gr1(base_graph, spec_info, cgsFlag):
    r"""Product with a GR(1) query, keeping it native.

    Adds the query's own monitor as further Streett pairs instead of
    translating it to an automaton. This is the construction behind
    Theorem 4: the graph stays polynomial and all the difficulty moves into
    covering several recurrence obligations with one loop.
    """
    P = Graph(directed=True)
    state_to_idx = {}
    base_v_attrs = set(base_graph.vs.attributes())
    base_vals = []
    for v in base_graph.vs:
        if "val" in v.attributes():
            base_vals.append(v["val"])
        else:
            base_vals.append(None)
    base_gr1 = base_graph.vs["gr1_state"] if "gr1_state" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_colours = base_graph.vs["colour"] if "colour" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    spec_alpha_set = spec_info.alpha_set

    # Target valuation consumed by the spec monitor depends only on the base target vertex.
    consumed_by_target = {}
    for i, t_val in enumerate(base_vals):
        consumed_by_target[i] = frozenset(set(list(t_val) if t_val is not None else []).intersection(spec_alpha_set))

    out_edges = [[] for _ in range(base_graph.vcount())]
    for e in base_graph.es:
        out_edges[e.source].append(e)
    spec_next_cache = {}

    def valuation_fn_from_base_vertex(v):
        # base graph is native GPar-like, so val carries the same signal used in DPW conversion
        r"""Valuation of a base product vertex, as the specification monitor sees it."""
        return list(v["val"]) if v["val"] is not None else []

    if cgsFlag:
        init_val = valuation_fn_from_base_vertex(base_graph.vs[0])
        init_q = spec_info.init_state(set(init_val).intersection(set(spec_info.alphabets)))
        init_key = (0, init_q)
        P.add_vertex(
            label=init_key,
            colour=base_colours[0],
            val=base_vals[0],
            name=0,
            gr1_state=base_gr1[0],
            base_idx=0,
            spec_gr1_state=init_q,
        )
        state_to_idx[init_key] = 0
    else:
        # RMG has pre-init at 0; do not consume spec monitor yet.
        P.add_vertex(
            label=(0, (0, 0)),
            colour=base_colours[0],
            val=base_vals[0],
            name=0,
            gr1_state=base_gr1[0],
            base_idx=0,
            spec_gr1_state=(0, 0),
        )
        state_to_idx[(0, (0, 0))] = 0

    queue = [0]
    qpos = 0
    seen = {0}
    edge_pairs = []
    edge_words = []
    pair_seen = set()
    while qpos < len(queue):
        pv_idx = queue[qpos]
        qpos += 1
        pv = P.vs[pv_idx]
        base_idx = pv["label"][0]
        q = pv["spec_gr1_state"]
        for e in out_edges[base_idx]:
            t_idx = e.target
            cache_key = (q, t_idx)
            q_next = spec_next_cache.get(cache_key)
            if q_next is None:
                q_next = spec_info.next_state(q, consumed_by_target[t_idx])
                spec_next_cache[cache_key] = q_next
            key = (t_idx, q_next)
            if key not in state_to_idx:
                idx = P.vcount()
                P.add_vertex(
                    label=key,
                    colour=base_colours[t_idx],
                    val=base_vals[t_idx],
                    name=idx,
                    gr1_state=base_gr1[t_idx],
                    base_idx=t_idx,
                    spec_gr1_state=q_next,
                )
                state_to_idx[key] = idx
            nxt = state_to_idx[key]
            if nxt not in seen:
                seen.add(nxt)
                queue.append(nxt)
            # Parallel joint-action edges collapse to one representative:
            # acceptance and lasso length depend only on distinct targets, and
            # any concrete action labels a valid witness transition. Security
            # was already enforced per action on the base graph.
            if (pv_idx, nxt) in pair_seen:
                continue
            pair_seen.add((pv_idx, nxt))
            edge_pairs.append((pv_idx, nxt))
            if "word" in e.attributes():
                edge_words.append(copy.copy(e["word"]))
            else:
                edge_words.append(set())

    if edge_pairs:
        P.add_edges(edge_pairs)
        P.es["word"] = edge_words

    return P


def _nbw_word_matches(edge_word, word):
    r"""True when an NBW edge label accepts a valuation letter."""
    ew = set(edge_word or set())
    if ew == set(["True"]):
        return True
    return ew == set(word)


def _nbw_successors(NBW, q, word, _cache=None):
    r"""Memoised NBW successors under a letter."""
    if _cache is not None:
        key = (q, frozenset(word))
        hit = _cache.get(key)
        if hit is not None:
            return hit
    out = []
    seen_targets = set()
    for e in NBW.es.select(_source=q):
        try:
            ew = e["word"]
        except Exception:
            ew = set()
        if e.target not in seen_targets and _nbw_word_matches(ew, word):
            seen_targets.add(e.target)
            out.append(e.target)
    if _cache is not None:
        _cache[key] = out
    return out


def _nbw_init_index(NBW):
    r"""Index of the NBW's initial state (labelled 'init')."""
    try:
        return NBW.vs.find(label="init").index
    except Exception:
        return 0


def _product_with_nbw(base_graph, NBW_prop, alphabets, cgsFlag):
    r"""Product with a nondeterministic Buchi automaton for a general LTL query.

    Used in the GR(1)--LTL setting: the players stay native, only the query
    is translated, and it is never determinised. Acceptance on the result is
    the players' Streett pairs plus the query's single Buchi condition.
    """
    P = Graph(directed=True)
    if base_graph.vcount() == 0 or NBW_prop is None or NBW_prop.vcount() == 0:
        return P, []

    alph = set(alphabets or [])
    base_v_attrs = set(base_graph.vs.attributes())
    base_vals = base_graph.vs["val"] if "val" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_gr1 = base_graph.vs["gr1_state"] if "gr1_state" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_colours = base_graph.vs["colour"] if "colour" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_m_idx = base_graph.vs["m_idx"] if "m_idx" in base_v_attrs else [base_idx for base_idx in range(base_graph.vcount())]

    def valuation_word(base_idx):
        r"""Project a vertex's valuation onto the query alphabet."""
        val = base_vals[base_idx]
        items = set(list(val) if val is not None else []).intersection(alph)
        return set([""]) if not items else set(items)

    state_to_idx = {}
    queue = []

    def add_state(base_idx, q):
        r"""Add a (graph state, automaton state) pair, returning its index."""
        key = (base_idx, q)
        if key in state_to_idx:
            return state_to_idx[key]
        idx = P.vcount()
        P.add_vertex(
            label=key,
            colour=copy.copy(base_colours[base_idx]),
            val=base_vals[base_idx],
            name=idx,
            gr1_state=copy.copy(base_gr1[base_idx]),
            m_idx=copy.copy(base_m_idx[base_idx]),
            base_idx=base_idx,
            nbw_state=q,
        )
        state_to_idx[key] = idx
        queue.append(idx)
        return idx

    succ_cache = {}
    if cgsFlag:
        init_word = valuation_word(0)
        q_init = _nbw_init_index(NBW_prop)
        for q in _nbw_successors(NBW_prop, q_init, init_word, _cache=succ_cache):
            add_state(0, q)
    else:
        add_state(0, _nbw_init_index(NBW_prop))

    out_edges = [[] for _ in range(base_graph.vcount())]
    for e in base_graph.es:
        out_edges[e.source].append(e)

    edge_pairs = []
    edge_words = []
    pair_seen = set()
    qpos = 0
    while qpos < len(queue):
        pv_idx = queue[qpos]
        qpos += 1
        pv = P.vs[pv_idx]
        base_idx, q = pv["label"]
        for e in out_edges[base_idx]:
            t_idx = e.target
            word = valuation_word(t_idx)
            for q_next in _nbw_successors(NBW_prop, q, word, _cache=succ_cache):
                nxt = add_state(t_idx, q_next)
                # Parallel joint-action edges collapse to one representative:
                # acceptance and lasso length only depend on distinct targets,
                # and any concrete action labels a valid witness transition.
                if (pv_idx, nxt) in pair_seen:
                    continue
                pair_seen.add((pv_idx, nxt))
                edge_pairs.append((pv_idx, nxt))
                if "word" in e.attributes():
                    edge_words.append(copy.copy(e["word"]))
                else:
                    edge_words.append(set())

    if edge_pairs:
        P.add_edges(edge_pairs)
        P.es["word"] = edge_words

    accepting_nbw = set(v.index for v in NBW_prop.vs if bool(v["accepting"]))
    buchi_set = set(v.index for v in P.vs if v["nbw_state"] in accepting_nbw)
    return P, [buchi_set]


class _ImplicitGraphStats:
    r"""Vertex/edge counts of a product that is never materialised."""
    def __init__(self, states, edges):
        r"""Record counts for a product that is deliberately never materialised."""
        self._states = int(states)
        self._edges = int(edges)

    def vcount(self):
        r"""Number of product states (counted, not stored)."""
        return self._states

    def ecount(self):
        r"""Number of product transitions (counted, not stored)."""
        return self._edges


def _nbw_product_stats_with_edge_multiplicity(base_graph, NBW_prop, alphabets, cgsFlag):
    r"""Count the NBW product's states and transitions without building it.

    Fills the Product Graph column for rows whose product is too large to
    materialise, including rows that would otherwise time out.
    """
    ctx = _product_arrays_with_nbw_on_the_fly(base_graph, NBW_prop, alphabets, cgsFlag)
    if ctx is None:
        return Graph(directed=True)

    alph = set(alphabets or [])
    base_v_attrs = set(base_graph.vs.attributes())
    base_vals = base_graph.vs["val"] if "val" in base_v_attrs else [None for _ in range(base_graph.vcount())]

    def valuation_word(base_idx):
        r"""Project a vertex's valuation onto the query alphabet."""
        val = base_vals[base_idx]
        items = set(list(val) if val is not None else []).intersection(alph)
        return set([""]) if not items else set(items)

    out_edges = [[] for _ in range(base_graph.vcount())]
    for e in base_graph.es:
        out_edges[e.source].append(e)

    succ_cache = {}
    edge_count = 0
    for base_idx, q in ctx["states"]:
        for e in out_edges[base_idx]:
            edge_count += len(_nbw_successors(NBW_prop, q, valuation_word(e.target), _cache=succ_cache))

    return _ImplicitGraphStats(states=len(ctx["states"]), edges=edge_count)


def _decode_array_lasso(names, prefix_vertices, cycle_vertices, used):
    r"""Turn an array-form prefix and cycle into the standard result dict."""
    prefix_names = [names[v] for v in prefix_vertices]
    cycle_names = [names[v] for v in cycle_vertices]
    lasso = prefix_names + cycle_names[1:]
    return {
        "lasso": lasso,
        "prefix_names": prefix_names,
        "cycle_names": cycle_names,
        "prefix_len": len(prefix_names),
        "loop_len": max(0, len(cycle_names) - 1),
        "used": used,
    }


def _array_hit_masks(n_states, visit_sets):
    r"""Per-state obligation bitmask, array form."""
    masks = [0] * n_states
    for bit, visit in enumerate(visit_sets):
        b = 1 << bit
        for v in set(visit):
            if 0 <= v < n_states:
                masks[v] |= b
    return masks


def _array_bfs_prefix(out, init=0):
    r"""BFS distances and predecessors from the initial state, array form."""
    n_states = len(out)
    dist = [math.inf] * n_states
    pred = [None] * n_states
    if n_states == 0 or init < 0 or init >= n_states:
        return dist, pred
    queue = [init]
    head = 0
    dist[init] = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for v in out[u]:
            if math.isinf(dist[v]):
                dist[v] = dist[u] + 1
                pred[v] = u
                queue.append(v)
    return dist, pred


def _array_shortest_single_visit_lasso(names, out, visit, allowed, dist0, pred0, sccs, max_total_len=None):
    r"""Shortest accepting lasso for one visit obligation, array form.

    The array-based twin of `direct_lasso._shortest_single_visit_lasso`, used
    by the on-the-fly product where no igraph object exists.
    """
    n_states = len(out)
    rin = [[] for _ in range(n_states)]
    for u in range(n_states):
        for v in out[u]:
            rin[v].append(u)

    scc_of = {}
    for comp in sccs:
        for v in comp:
            scc_of[v] = comp

    best = None
    best_score = None
    ordered_visit = sorted(visit, key=lambda v: dist0[v] if 0 <= v < n_states else math.inf)
    for f in ordered_visit:
        if f not in allowed or math.isinf(dist0[f]) or f not in scc_of:
            continue
        bound = best_score[0] - 1 if best_score is not None else None
        if max_total_len is not None and (bound is None or max_total_len < bound):
            bound = int(max_total_len)
        if bound is not None and dist0[f] + 1 > bound:
            break
        members = scc_of[f]
        dist_f, pred_f = _bfs_dists(out, [f], members)
        rdist_f, rpred_f = _bfs_dists(rin, [f], members)

        for y in members:
            if math.isinf(dist0[y]) or math.isinf(dist_f[y]) or math.isinf(rdist_f[y]):
                continue
            loop_len = int(dist_f[y] + rdist_f[y])
            if loop_len == 0:
                cand = math.inf
                back = None
                for s in out[f]:
                    if s in allowed and not math.isinf(rdist_f[s]) and 1 + rdist_f[s] < cand:
                        cand = 1 + rdist_f[s]
                        back = s
                if back is None:
                    continue
                loop_len = int(cand)
                cycle = [f] + list(reversed(_path_from_pred(rpred_f, back)))
            else:
                fwd = _path_from_pred(pred_f, y)
                to_f = list(reversed(_path_from_pred(rpred_f, y)))
                cycle = to_f + fwd[1:] if fwd else None
                if not cycle or cycle[0] != y or cycle[-1] != y:
                    continue
            total = int(dist0[y]) + loop_len
            if max_total_len is not None and total > int(max_total_len):
                continue
            score = (total, loop_len, int(dist0[y]))
            if best_score is None or score < best_score:
                best_score = score
                best = _decode_array_lasso(names, _path_from_pred(pred0, y), cycle, "DIRECT_FAIR_OTF")
    return best


def _array_shortest_fair_lasso(names, out, visit_sets=None, avoid_states=None, max_total_len=None):
    r"""Shortest lasso meeting several visit obligations, array form.

    The array-based twin of `direct_lasso.shortest_fair_lasso`: obligations
    are tracked as a bitmask during a BFS over (state, mask) pairs inside a
    single SCC of the allowed subgraph.
    """
    if not out:
        return None
    visit_sets = [set(vs) for vs in (visit_sets or [])]
    avoid_states = set(avoid_states or set())
    if any(len(vs - avoid_states) == 0 for vs in visit_sets):
        return None

    allowed = set(range(len(out))) - avoid_states
    dist0, pred0 = _array_bfs_prefix(out, init=0)
    roots = [v for v in allowed if not math.isinf(dist0[v])]
    if not roots:
        return None
    sccs = _allowed_sccs(out, allowed)

    if len(visit_sets) <= 1:
        visit = set(visit_sets[0]) if visit_sets else set(roots)
        return _array_shortest_single_visit_lasso(
            names, out, visit, allowed, dist0, pred0, sccs, max_total_len=max_total_len
        )

    best = None
    best_score = None
    for members in sccs:
        bit_sets = []
        seen_bits = set()
        qualified = True
        for vs in visit_sets:
            r = vs & members
            if not r:
                qualified = False
                break
            if r == members:
                continue
            key = frozenset(r)
            if key in seen_bits:
                continue
            seen_bits.add(key)
            bit_sets.append(r)
        if not qualified:
            continue

        roots = sorted((v for v in members if not math.isinf(dist0[v])), key=lambda v: dist0[v])
        if not roots:
            continue

        full_mask = (1 << len(bit_sets)) - 1
        hit = _array_hit_masks(len(out), bit_sets)
        scc_bound = None if max_total_len is None else int(max_total_len)
        if scc_bound is None or scc_bound > 2 * (len(bit_sets) + 1):
            ub = _greedy_cover_loop_bound(out, members, bit_sets, roots[0])
            if ub is not None:
                greedy_total = int(dist0[roots[0]]) + ub
                if scc_bound is None or greedy_total < scc_bound:
                    scc_bound = greedy_total

        shallow_depth = 4
        for phase in ("shallow", "deep"):
            for root in roots:
                prefix_len = int(dist0[root])
                bound = scc_bound
                if best_score is not None and (bound is None or best_score[0] - 1 < bound):
                    bound = best_score[0] - 1
                if bound is not None and prefix_len + 1 > bound:
                    break
                depth_cap = None if bound is None else bound - prefix_len
                if phase == "shallow":
                    depth_cap = shallow_depth if depth_cap is None else min(depth_cap, shallow_depth)
                elif depth_cap is not None and depth_cap <= shallow_depth:
                    continue

                found = _mask_bfs_from_root(out, members, hit, full_mask, root, depth_cap)
                if found is None:
                    continue
                found_len, cycle_vertices = found
                prefix_vertices = _path_from_pred(pred0, root)
                score = (prefix_len + found_len, found_len, len(prefix_vertices))
                if best_score is None or score < best_score:
                    best_score = score
                    best = _decode_array_lasso(names, prefix_vertices, cycle_vertices, "DIRECT_FAIR_OTF")
    return best


def _gr1_mode_sets_from_product_states(product_gr1_states, goal_info, winner):
    r"""Visit and avoid sets encoding one player's GR(1) goal on the product.

    A winner's goal becomes obligations the loop must meet; a loser's goal
    becomes states the loop must avoid, so that the loop realises exactly the
    input winner set.
    """
    if goal_info.m == 0:
        assumption_done = set(range(len(product_gr1_states)))
    else:
        assumption_done = set()
    if goal_info.n == 0:
        guarantee_done = set(range(len(product_gr1_states)))
    else:
        guarantee_done = set()
    for idx, st_map in enumerate(product_gr1_states):
        if not isinstance(st_map, dict) or goal_info.name not in st_map:
            continue
        st = st_map[goal_info.name]
        if goal_info.m > 0 and st[0] == 0:
            assumption_done.add(idx)
        if goal_info.n > 0 and st[1] == 0:
            guarantee_done.add(idx)

    if winner:
        modes = []
        if goal_info.m > 0:
            modes.append({
                "visit": [],
                "avoid": [assumption_done],
                "name": f"{goal_info.name}:vacuous-assumption-failure",
            })
        modes.append({
            "visit": [guarantee_done],
            "avoid": [],
            "name": f"{goal_info.name}:guarantees",
        })
        return modes
    if not goal_info.guarantees:
        return []
    return [{
        "visit": [assumption_done],
        "avoid": [guarantee_done],
        "name": f"{goal_info.name}:violate-guarantees",
    }]


def _product_arrays_with_nbw_on_the_fly(base_graph, NBW_prop, alphabets, cgsFlag):
    r"""Explore the query product lazily, as flat arrays.

    Never materialises the product graph: states are numbered as they are
    discovered and successors are computed on demand. This is what keeps the
    GR(1)--LTL agent-scaling runs inside the memory budget at the sizes
    plotted in the paper's Figure 5.
    """
    if base_graph.vcount() == 0 or NBW_prop is None or NBW_prop.vcount() == 0:
        return None

    alph = set(alphabets or [])
    base_v_attrs = set(base_graph.vs.attributes())
    base_vals = base_graph.vs["val"] if "val" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_gr1 = base_graph.vs["gr1_state"] if "gr1_state" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_colours = base_graph.vs["colour"] if "colour" in base_v_attrs else [None for _ in range(base_graph.vcount())]
    base_m_idx = base_graph.vs["m_idx"] if "m_idx" in base_v_attrs else [base_idx for base_idx in range(base_graph.vcount())]

    def valuation_word(base_idx):
        r"""Project a vertex's valuation onto the query alphabet."""
        val = base_vals[base_idx]
        items = set(list(val) if val is not None else []).intersection(alph)
        return set([""]) if not items else set(items)

    out_edges = [[] for _ in range(base_graph.vcount())]
    for e in base_graph.es:
        out_edges[e.source].append(e)

    states = []
    names = []
    out = []
    edge_words = []
    state_to_idx = {}
    queue = []

    def add_state(base_idx, q):
        r"""Number a product state on first discovery and queue it for expansion."""
        key = (base_idx, q)
        hit = state_to_idx.get(key)
        if hit is not None:
            return hit
        idx = len(states)
        state_to_idx[key] = idx
        states.append(key)
        names.append(idx)
        out.append([])
        edge_words.append({})
        queue.append(idx)
        return idx

    succ_cache = {}
    q_init = _nbw_init_index(NBW_prop)
    if cgsFlag:
        for q in _nbw_successors(NBW_prop, q_init, valuation_word(0), _cache=succ_cache):
            add_state(0, q)
    else:
        add_state(0, q_init)

    head = 0
    while head < len(queue):
        src_idx = queue[head]
        head += 1
        base_idx, q = states[src_idx]
        for e in out_edges[base_idx]:
            word = valuation_word(e.target)
            for q_next in _nbw_successors(NBW_prop, q, word, _cache=succ_cache):
                dst_idx = add_state(e.target, q_next)
                if dst_idx in edge_words[src_idx]:
                    continue
                out[src_idx].append(dst_idx)
                try:
                    edge_words[src_idx][dst_idx] = copy.copy(e["word"])
                except Exception:
                    edge_words[src_idx][dst_idx] = set()

    product_gr1_states = []
    product_vals = []
    product_colours = []
    product_m_idx = []
    for base_idx, _q in states:
        product_gr1_states.append(copy.copy(base_gr1[base_idx]))
        product_vals.append(base_vals[base_idx])
        product_colours.append(copy.copy(base_colours[base_idx]))
        product_m_idx.append(copy.copy(base_m_idx[base_idx]))

    return {
        "states": states,
        "names": names,
        "out": out,
        "edge_words": edge_words,
        "gr1_states": product_gr1_states,
        "vals": product_vals,
        "colours": product_colours,
        "m_idx": product_m_idx,
    }


def _build_otf_lasso_witness_graph(ctx, lasso_names):
    r"""Rebuild a small igraph witness from an on-the-fly lasso."""
    W = Graph(directed=True)
    if not lasso_names:
        return W
    unique_names = []
    seen = set()
    for nm in lasso_names:
        if nm not in seen:
            seen.add(nm)
            unique_names.append(nm)
    idx_of_name = {}
    for nm in unique_names:
        base_idx, q = ctx["states"][nm]
        W.add_vertex(
            name=nm,
            label=(base_idx, q),
            colour=copy.copy(ctx["colours"][nm]),
            val=ctx["vals"][nm],
            gr1_state=copy.copy(ctx["gr1_states"][nm]),
            m_idx=copy.copy(ctx["m_idx"][nm]),
            base_idx=base_idx,
            nbw_state=q,
        )
        idx_of_name[nm] = W.vcount() - 1
    edge_pairs = []
    words = []
    seen_edges = set()
    for src, dst in zip(lasso_names, lasso_names[1:]):
        key = (src, dst)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        edge_pairs.append((idx_of_name[src], idx_of_name[dst]))
        words.append(copy.copy(ctx["edge_words"][src].get(dst, set())))
    if edge_pairs:
        W.add_edges(edge_pairs)
        W.es["word"] = words
    return W


def _shortest_gr1_ltl_fair_lasso_on_the_fly(
    base_graph, NBW_prop, alphabets, cgsFlag, goal_infos, winners, max_total_len=None
):
    r"""Shortest accepted lasso for GR(1) goals and an LTL query, lazily.

    Algorithm 1 line 4 for the GR(1)--LTL setting, run over the on-the-fly
    product: the winners' recurrence obligations and the query's Buchi
    condition become visit sets, the losers' goals become avoid sets, and the
    masked fair-lasso search returns a shortest lasso meeting all of them.
    """
    ctx = _product_arrays_with_nbw_on_the_fly(base_graph, NBW_prop, alphabets, cgsFlag)
    if ctx is None or not ctx["states"]:
        return None

    accepting_nbw = set(v.index for v in NBW_prop.vs if bool(v["accepting"]))
    spec_visit = {idx for idx, (_base_idx, q) in enumerate(ctx["states"]) if q in accepting_nbw}
    mode_groups = []
    winners = set(winners)
    for gi in goal_infos:
        modes = _gr1_mode_sets_from_product_states(ctx["gr1_states"], gi, gi.idx in winners)
        if not modes:
            return None
        mode_groups.append(modes)

    best = None
    best_edges = None
    best_modes = []
    for choice in itertools.product(*mode_groups):
        visit_sets = [spec_visit]
        avoid_states = set()
        for mode in choice:
            visit_sets.extend(set(vs) for vs in mode["visit"])
            for av in mode["avoid"]:
                avoid_states |= set(av)
        bound = max_total_len
        if best_edges is not None and (bound is None or best_edges - 1 < bound):
            bound = best_edges - 1
        if bound is not None and bound < 1:
            break
        res = _array_shortest_fair_lasso(
            ctx["names"], ctx["out"], visit_sets, avoid_states, max_total_len=bound
        )
        if res is None:
            continue
        cur_edges = max(0, len(res.get("lasso", [])) - 1)
        if best_edges is None or cur_edges < best_edges:
            best_edges = cur_edges
            best = res
            best_modes = [mode["name"] for mode in choice]

    if best is None:
        return None
    best["used"] = "DIRECT_FAIR_OTF"
    best["acceptance_modes"] = best_modes
    best["witness_graph"] = _build_otf_lasso_witness_graph(ctx, best["lasso"])
    best["accept_graph"] = _ImplicitGraphStats(
        states=len(ctx["states"]),
        edges=sum(len(succs) for succs in ctx["out"]),
    )
    best["product_states"] = ctx["states"]
    return best


def _goal_streett_pairs_for_winners(G, goal_infos, winners):
    r"""Streett pairs expressing that exactly the winners meet their goals."""
    pairs = []
    info_by_idx = {gi.idx: gi for gi in goal_infos}
    for i in winners:
        gi = info_by_idx[i]
        E, C = gi.streett_pair_sets(G, attr_key="gr1_state")
        pairs.append((E, C, gi.name))
    return pairs


def _winner_gr1_modes(G, goal_info):
    r"""Monitor modes witnessing that a winner's GR(1) goal holds."""
    assumption_done, guarantee_done = goal_info.streett_pair_sets(G, attr_key="gr1_state")
    # Vacuous satisfaction first: it adds no visit obligation, so the combos
    # tried earliest carry the fewest covering constraints and typically yield
    # a short witness immediately, which then bounds the expensive
    # all-guarantee searches via the shared incumbent.
    modes = []
    if goal_info.m > 0:
        modes.append({
            "visit": [],
            "avoid": [assumption_done],
            "name": f"{goal_info.name}:vacuous-assumption-failure",
        })
    modes.append({
        "visit": [guarantee_done],
        "avoid": [],
        "name": f"{goal_info.name}:guarantees",
    })
    return modes


def _loser_gr1_modes(G, goal_info):
    r"""Monitor modes witnessing that a loser's GR(1) goal holds (to be avoided)."""
    if not goal_info.guarantees:
        return []
    assumption_done, guarantee_done = goal_info.streett_pair_sets(G, attr_key="gr1_state")
    return [{
        "visit": [assumption_done],
        "avoid": [guarantee_done],
        "name": f"{goal_info.name}:violate-guarantees",
    }]


def _shortest_gr1_ltl_fair_lasso(G, goal_infos, winners, spec_visit_sets, max_total_len=None):
    r"""Shortest accepted lasso for GR(1) goals and an LTL query, explicit graph.

    The materialised-product counterpart of
    `_shortest_gr1_ltl_fair_lasso_on_the_fly`.
    """
    if G.vcount() == 0:
        return None

    winners = set(winners)
    info_by_idx = {gi.idx: gi for gi in goal_infos}
    mode_groups = []
    for gi in goal_infos:
        if gi.idx in winners:
            modes = _winner_gr1_modes(G, gi)
        else:
            modes = _loser_gr1_modes(G, gi)
        if not modes:
            return None
        mode_groups.append(modes)

    best = None
    best_edges = None
    import itertools

    for choice in itertools.product(*mode_groups):
        visit_sets = [set(vs) for vs in (spec_visit_sets or [])]
        avoid_states = set()
        for mode in choice:
            visit_sets.extend(set(vs) for vs in mode["visit"])
            for av in mode["avoid"]:
                avoid_states |= set(av)
        bound = max_total_len
        if best_edges is not None and (bound is None or best_edges - 1 < bound):
            bound = best_edges - 1
        if bound is not None and bound < 1:
            break
        res = shortest_fair_lasso(G, visit_sets, avoid_states, max_total_len=bound)
        if res is None:
            continue
        cur_edges = max(0, len(res.get("lasso", [])) - 1)
        if best_edges is None or cur_edges < best_edges:
            best_edges = cur_edges
            res["used"] = "DIRECT_FAIR"
            res["acceptance_modes"] = [mode["name"] for mode in choice]
            best = res

    return best


def _shortest_streett_pairs_fair_lasso(G, streett_pairs, rabin_pair=None, max_total_len=None):
    """
    Exact shortest accepted lasso for a conjunction of Streett pairs (plus an
    optional Rabin pair) via satisfaction-mode enumeration: each Streett pair
    (E, C) is satisfied on a loop by avoiding E or by visiting C, so the union
    of the mode combinations covers exactly the accepted loops. Vacuous
    (avoid-E) modes come first so short witnesses are found early and bound
    the remaining combinations.
    """
    if G is None or G.vcount() == 0:
        return None

    mode_groups = []
    n_states = G.vcount()
    for E, C, _name in (streett_pairs or []):
        E = set(E or [])
        C = set(C or [])
        if not E:
            # Pair with empty E is vacuously satisfied; visiting C is optional.
            mode_groups.append([{"visit": [], "avoid": []}])
            continue
        modes = []
        if len(E) < n_states:
            # Avoiding E is impossible when it covers the whole graph.
            modes.append({"visit": [], "avoid": [E]})
        modes.append({"visit": [C], "avoid": []})
        mode_groups.append(modes)

    base_visit = []
    base_avoid = set()
    if rabin_pair is not None:
        E, C, _name = rabin_pair
        base_visit.append(set(E or []))
        base_avoid |= set(C or [])

    best = None
    best_edges = None
    for choice in (itertools.product(*mode_groups) if mode_groups else [()]):
        visit_sets = [set(v) for v in base_visit]
        avoid_states = set(base_avoid)
        for mode in choice:
            visit_sets.extend(set(v) for v in mode["visit"])
            for av in mode["avoid"]:
                avoid_states |= set(av)
        bound = max_total_len
        if best_edges is not None and (bound is None or best_edges - 1 < bound):
            bound = best_edges - 1
        if bound is not None and bound < 1:
            break
        res = shortest_fair_lasso(G, visit_sets, avoid_states, max_total_len=bound)
        if res is None:
            continue
        cur_edges = max(0, len(res.get("lasso", [])) - 1)
        if best_edges is None or cur_edges < best_edges:
            best_edges = cur_edges
            res["used"] = "DIRECT_FAIR"
            best = res

    return best


def _spec_acceptance_pairs(G, pf, PFAlphabets, DPW_prop, cgsFlag, prob, spec_is_gr1,
                           streett_mode=None, verbose=False):
    r"""Build the acceptance data for the queried specification.

    Returns the graph the search runs on together with the Streett pairs and
    the optional Rabin pair, dispatching on whether the query is GR(1)
    (native monitor) or general LTL (Buchi product), and on whether the
    caller is verifying or looking for a counterexample.
    """
    if pf is None:
        return G, [], None

    if spec_is_gr1:
        spec_info = NativeGR1SpecInfo(pf, PFAlphabets[0] if PFAlphabets else [])
        PG = _product_with_spec_gr1(G, spec_info, cgsFlag)
        # Apply acceptance-product reduction only in "small" mode (analogue of -m small automata).
        if streett_mode == "small":
            PG = _reduce_streett_graph(PG, streett_mode=streett_mode, stage="GR1-spec acceptance product", verbose=verbose)
        if prob in ("e", "s"):
            E, C = spec_info.streett_pair_sets(PG, attr_key="spec_gr1_state")
            return PG, [(E, C, "environment")], None
        if prob == "a":
            E, C = spec_info.streett_pair_sets(PG, attr_key="spec_gr1_state")
            # Violation of GR(1) implication is Rabin(E,C): E inf often and C only finitely often.
            return PG, [], (E, C, "environment")
        return PG, [], None

    if DPW_prop is None:
        return G, [], None

    PG = graph_product(G, DPW_prop, PFAlphabets[0], cgsFlag)
    _attach_base_gr1_state(PG, G)
    if streett_mode == "small":
        PG = _reduce_streett_graph(PG, streett_mode=streett_mode, stage="LTL-property acceptance product", verbose=verbose)
    streett_pairs = _parity_dim_to_streett_pairs(PG, "environment")
    return PG, streett_pairs, None


def _val_token_from_graph(G, name):
    """Project a witness-graph vertex (by 'name') to a canonical valuation token."""
    try:
        vtx = G.vs.find(name=name)
    except Exception:
        return tuple()

    if "val" not in vtx.attributes():
        return tuple()
    val = vtx["val"]
    if val is None:
        return tuple()

    if isinstance(val, (set, frozenset, list, tuple)):
        items = [str(x) for x in val]
    else:
        items = [str(val)]
    # Treat valuations as sets (order-insensitive), but keep deterministic ordering for printing/keys.
    return tuple(sorted(set(items)))


def _primitive_period_len(seq):
    r"""Shortest period of a sequence (used to shorten repeated loops)."""
    n = len(seq)
    if n <= 1:
        return n
    for p in range(1, n + 1):
        if n % p != 0:
            continue
        if all(seq[i] == seq[i % p] for i in range(n)):
            return p
    return n


def _minimise_lasso_by_valuation(G_witness, lasso_res):
    """
    Minimise a witness lasso up to valuation-equivalence (v['val']), returning an abstracted witness
    graph with canonical 'name's and edge words sampled from the concrete witness.

    Returns dict with: graph, prefix_names, cycle_path, lasso_full, lasso_display, changed.
    """
    prefix_names = lasso_res.get("prefix_names") or []
    cycle_names = lasso_res.get("cycle_names") or []
    lasso_names = lasso_res.get("lasso_names") or []

    if not prefix_names or not cycle_names or not lasso_names:
        return None

    # Concrete decomposition: u + (v)^ω, where
    # u = prefix[:-1] (exclude loop root), v = cycle[:-1] (exclude repeated loop root).
    u_states = prefix_names[:-1]
    v_states = cycle_names[:-1] if len(cycle_names) > 1 and cycle_names[0] == cycle_names[-1] else list(cycle_names)
    if not v_states:
        return None

    token_by_name = {}
    rep_by_token = {}
    use_original_ids = lasso_res.get("lasso_method") == "DIRECT_FAIR"
    display_attrs = ()
    if use_original_ids:
        display_attrs = tuple(
            attr for attr in ("m_idx", "game_state", "gpar_name", "base_idx") if attr in G_witness.vs.attributes()
        )

    def display_name(name):
        r"""Printable name of a product state."""
        for attr in display_attrs:
            try:
                display_idx = G_witness.vs.find(name=name)[attr]
                if display_idx is not None:
                    return int(display_idx)
            except Exception:
                continue
        if use_original_ids:
            try:
                label = G_witness.vs.find(name=name)["label"]
                base_idx = _extract_base_idx_from_label(label)
                if base_idx is not None:
                    return base_idx
            except Exception:
                pass
        return name

    def better_rep(old, new):
        r"""Prefer the shorter of two lassos with the same projected valuation
        sequence.

        Ties are broken by loop length and then prefix length, matching the
        ordering the exact backends use, so the choice stays deterministic.
        """
        if old is None:
            return new
        try:
            return new if new < old else old
        except Exception:
            return new if str(new) < str(old) else old

    for nm in lasso_names:
        tok = _val_token_from_graph(G_witness, nm)
        token_by_name[nm] = tok
        rep_by_token[tok] = better_rep(rep_by_token.get(tok), display_name(nm))

    u_tokens = [_val_token_from_graph(G_witness, nm) for nm in u_states]
    v_tokens = [_val_token_from_graph(G_witness, nm) for nm in v_states]
    m = len(u_tokens)
    n = len(v_tokens)
    if n == 0:
        return None

    q = _primitive_period_len(v_tokens)
    if q == 0:
        return None

    def tok_at(t):
        r"""Valuation token of a lasso position, the unit the projection compares."""
        if t < m:
            return u_tokens[t]
        return v_tokens[(t - m) % n]

    p0 = m
    for cand in range(0, m + 1):
        ok = True
        for t in range(cand, m):
            if tok_at(t) != tok_at(t + q):
                ok = False
                break
        if ok:
            p0 = cand
            break

    prefix_toks = [tok_at(t) for t in range(0, p0)]
    cycle_toks = [tok_at(p0 + i) for i in range(0, q)]
    if not cycle_toks:
        return None

    prefix_rep = [rep_by_token[t] for t in prefix_toks]
    cycle_rep = [rep_by_token[t] for t in cycle_toks]

    prefix_min = prefix_rep + [cycle_rep[0]]
    cycle_path_min = list(cycle_rep)

    lasso_full = prefix_rep + cycle_rep + [cycle_rep[0]]
    if lasso_res.get("lasso_method") == "DIRECT_FAIR":
        lasso_display = lasso_full
    else:
        lasso_display = lasso_full[:-1]

    changed = (lasso_display != lasso_names[:-1]) if len(lasso_names) > 0 else True

    # Build a name->vertex-id map for extracting edge words from the concrete witness.
    name_to_vid = {}
    if "name" in G_witness.vs.attributes():
        for v in G_witness.vs:
            name_to_vid[v["name"]] = v.index

    sample_word = {}
    for a, b in zip(lasso_names, lasso_names[1:]):
        ta = token_by_name.get(a, _val_token_from_graph(G_witness, a))
        tb = token_by_name.get(b, _val_token_from_graph(G_witness, b))
        ra = rep_by_token.get(ta, a)
        rb = rep_by_token.get(tb, b)
        if (ra, rb) in sample_word:
            continue

        u_vid = name_to_vid.get(a)
        v_vid = name_to_vid.get(b)
        if u_vid is None or v_vid is None:
            sample_word[(ra, rb)] = set()
            continue
        try:
            eid = G_witness.get_eid(u_vid, v_vid)
            word = G_witness.es[eid]["word"] if "word" in G_witness.es.attributes() else set()
            sample_word[(ra, rb)] = copy.copy(word) if word is not None else set()
        except Exception:
            sample_word[(ra, rb)] = set()

    # Build the abstract witness graph on representative names.
    reps = []
    for nm in lasso_full:
        if nm not in reps:
            reps.append(nm)
    rep_to_vid = {nm: i for i, nm in enumerate(reps)}
    rep_to_val = {}
    for tok, rep in rep_by_token.items():
        # represent valuation as a set for compatibility with existing printers
        rep_to_val[rep] = frozenset(tok)

    G_abs = Graph(directed=True)
    G_abs.add_vertices(len(reps))
    G_abs.vs["name"] = reps
    G_abs.vs["val"] = [rep_to_val.get(nm, frozenset()) for nm in reps]

    edge_pairs = []
    edge_words = []
    for a, b in zip(lasso_full, lasso_full[1:]):
        edge_pairs.append((rep_to_vid[a], rep_to_vid[b]))
        edge_words.append(sample_word.get((a, b), set()))
    if edge_pairs:
        G_abs.add_edges(edge_pairs)
        G_abs.es["word"] = edge_words

    return {
        "graph": G_abs,
        "prefix_names": prefix_min,
        "cycle_path": cycle_path_min,
        "lasso_full": lasso_full,
        "lasso_display": lasso_display,
        "changed": changed,
    }


def _print_witness_lasso(g, lasso_res, modules, winners, pf=None, streett_mode=None, show_details=None):
    r"""Print the witness lasso, its winners, and the query it satisfies."""
    lasso = lasso_res["lasso_names"]
    method = lasso_res.get("lasso_method", "UNKNOWN")

    # Minimise the reported lasso up to valuation-equivalence only in "-m/--small" mode.
    min_res = None
    if streett_mode == "small":
        try:
            min_res = _minimise_lasso_by_valuation(g, lasso_res)
        except Exception:
            min_res = None

    # The valuation-quotient is used for the *display* blocks only; reported
    # prefix/loop/length always measure the concrete product lasso, so numbers
    # are stable across tie-broken witnesses and comparable across methods.
    raw_prefix = lasso_res.get("prefix_names", [])
    raw_cyc = lasso_res.get("cycle_names", [])
    raw_cycle_path = raw_cyc if len(raw_cyc) <= 1 or raw_cyc[0] != raw_cyc[-1] else raw_cyc[:-1]
    if min_res is not None:
        g_out = min_res["graph"]
        lasso_out = min_res["lasso_full"]
        lasso_display = min_res["lasso_display"]
    else:
        g_out = g
        lasso_out = lasso
        lasso_display = None
    prefix_out = raw_prefix
    cycle_path_out = raw_cycle_path

    show_sigma_details = winners is None if show_details is None else bool(show_details)
    if show_details is None and not show_sigma_details:
        try:
            show_sigma_details = check_verbose_flag() or check_draw_flag()
        except Exception:
            show_sigma_details = False
    if show_sigma_details:
        printSynthSigmaDetails_crs(g_out, lasso_out, lasso_display=lasso_display, length_lasso=lasso)
    try:
        pref_len = len(prefix_out)
        loop_len = len(cycle_path_out)
        total_edges = max(0, len(lasso) - 1)
        if method in ("DIRECT_FAIR", "DIRECT_PARITY"):
            print(f"[{method}] FOUND global minimal lasso | prefix={pref_len} loop={loop_len}")
        else:
            print(f"[GR1 Native/{method}] lasso stats | total_edges={total_edges} prefix_states={pref_len} loop_edges={loop_len}")
    except Exception:
        pass
    print(f"PREFIX: {prefix_out}")
    print(f"CYCLE PATH: {cycle_path_out}")
    with open("list_lasso.txt", "w") as f:
        for v in lasso_out:
            f.write(f"{v}\n")
    save_lasso_to_file(g_out, lasso_out, lasso_display=lasso_display)
    # Property satisfaction is witnessed by the accepted lasso; avoid extra console chatter.


def _print_witness_acceptance_summary(witness_res):
    r"""Print which acceptance obligations the returned loop meets."""
    if witness_res is None:
        return
    G = witness_res.get("accept_graph")
    if G is None:
        return
    cycle_set = set(witness_res.get("cycle_vertices", []))
    if not cycle_set:
        return

    # Intentionally silent: lasso output is sufficient for CLI by default.
    return


def _maybe_write_native_strategy_certificate(out, modules, query, pf):
    r"""Write the strategy certificate when `-c` was given."""
    want_strategy = False
    try:
        want_strategy = check_strategy_flag()
    except Exception:
        want_strategy = False
    if not want_strategy:
        return
    if out is None or not out.get("found"):
        return
    witness_graph = out.get("witness_graph")
    witness = out.get("witness")
    if witness_graph is None or witness is None:
        return
    lasso = witness.get("lasso_names")
    if not lasso:
        return

    out_paths = {
        "crs": "arg/mrs_strategy_certificate_crs.json",
        "enash": "arg/mrs_strategy_certificate_enash.json",
        "anash": "arg/mrs_strategy_certificate_anash.json",
        "nonemptiness": "arg/mrs_strategy_certificate_nonemptiness.json",
    }
    try:
        out_file = write_strategy_certificate(
            witness_graph,
            lasso,
            modules,
            winner_set=out.get("winning_coal"),
            TTPG=out.get("TTPG"),
            PUN_STRAT=out.get("PUN_STRAT"),
            out_path=out_paths.get(query, "arg/mrs_strategy_certificate.json"),
            query=query,
            property_formula=pf,
        )
        print(f"[STRAT] Wrote strategy certificate to {out_file}")
    except Exception as ex:
        print(f"[STRAT] {ex}")


def _solve_existence_on_candidate(G_candidate, goal_infos, winners, prob, pf, PFAlphabets, DPW_prop, cgsFlag, spec_is_gr1,
                                  need_witness=True, streett_mode=None, verbose=False, max_total_len=None,
                                  NBW_prop=None):
    r"""Decide (and optionally minimise) on one already-restricted candidate.

    Given hat{H}_W for a fixed winner set, build the acceptance data for the
    query and either check emptiness or run the fragment-specific exact
    search -- Algorithm 1 line 4 on the native route. `max_total_len` carries
    the incumbent bound down so that a candidate is abandoned once it cannot
    beat the best witness so far.
    """
    if G_candidate.vcount() == 0:
        return None

    direct_flag = False
    try:
        direct_flag = check_direct_lasso_flag()
    except Exception:
        direct_flag = False

    if direct_flag and pf is not None and (not spec_is_gr1) and NBW_prop is not None:
        alph = PFAlphabets[0] if PFAlphabets else []
        exact = _shortest_gr1_ltl_fair_lasso_on_the_fly(
            G_candidate, NBW_prop, alph, cgsFlag, goal_infos, winners, max_total_len=max_total_len
        )
        if exact is None:
            return None
        lasso_names = exact.get("lasso", [])
        prefix_names = exact.get("prefix_names", [])
        cycle_names = exact.get("cycle_names", [])
        lasso_vertices = list(lasso_names)
        prefix_vertices = list(prefix_names)
        cycle_vertices = list(cycle_names)
        return {
            "comp_set": set(cycle_vertices) if cycle_vertices else set(),
            "prefix_vertices": prefix_vertices,
            "cycle_vertices": cycle_vertices,
            "lasso_vertices": lasso_vertices,
            "witness_graph": exact.get("witness_graph"),
            "prefix_names": prefix_names,
            "cycle_names": cycle_names,
            "lasso_names": lasso_names,
            "accept_graph": exact.get("accept_graph"),
            "streett_pairs": [],
            "rabin_pair": None,
            "lasso_method": exact.get("used", "DIRECT_FAIR_OTF"),
            "acceptance_modes": exact.get("acceptance_modes", []),
        }

    # Spec-free candidate pre-check under an incumbent bound: a product
    # witness with at most B edges projects to a base-graph lasso of the same
    # length whose loop satisfies the winners' Streett obligations (the goal
    # monitors live in the base graph). If no such base lasso exists, the
    # candidate cannot beat the incumbent, and the acceptance product need
    # not be built at all.
    if max_total_len is not None and pf is not None:
        try:
            if int(max_total_len) < 1:
                return None
            base_pairs = _goal_streett_pairs_for_winners(G_candidate, goal_infos, winners)
            pre = _shortest_streett_pairs_fair_lasso(
                G_candidate, base_pairs, max_total_len=int(max_total_len)
            )
            if pre is None:
                return None
        except Exception:
            pass

    G_acc, spec_pairs, rabin_pair = _spec_acceptance_pairs(
        G_candidate, pf, PFAlphabets, DPW_prop, cgsFlag, prob, spec_is_gr1,
        streett_mode=streett_mode, verbose=verbose
    )
    goal_pairs = _goal_streett_pairs_for_winners(G_acc, goal_infos, winners)

    all_streett = list(goal_pairs) + list(spec_pairs)
    opt_flag = False
    pbls_flag = False
    bf_flag = False
    direct_flag = False
    try:
        opt_flag = check_optmaxsat_flag()
        pbls_flag = check_pbls_flag()
        bf_flag = check_bruteforce_flag()
        direct_flag = check_direct_lasso_flag()
    except Exception:
        opt_flag = pbls_flag = bf_flag = direct_flag = False
    exact_requested = bool(opt_flag or pbls_flag or bf_flag or direct_flag)

    # If no witness is needed, keep the cheap SCC-based existence check.
    if not need_witness:
        res = generalized_accepting_lasso(G_acc, all_streett, rabin_pair=rabin_pair, need_witness=False)
        if res is not None:
            res["accept_graph"] = G_acc
            res["streett_pairs"] = all_streett
            res["rabin_pair"] = rabin_pair
        return res

    def _is_unsat_within_bound(ex):
        r"""True when the search failed because of the incumbent length bound.

        Distinguishes "no witness at all on this candidate" from "no witness
        shorter than the best one found so far": only the former lets the
        candidate be discarded outright.
        """
        msg = str(ex)
        return (
            ("No accepting lasso" in msg)
            or ("No accepting loop is reachable" in msg)
            or ("No reachable SCC can host an accepting loop" in msg)
            or ("No accepting lasso within bound" in msg)
            or ("exceeds max_total_len" in msg)
            or ("[BF] No lasso found" in msg)
        )

    exact = None
    last_ex = None

    # Fair-lasso seed: an exact accepted lasso for the same Streett/Rabin
    # acceptance, found by satisfaction-mode enumeration. Its length is a
    # sound upper bound for the SAT/MaxSAT backends (whose distance-ball
    # encodings shrink with the bound), and it doubles as the fallback
    # witness if a backend is unavailable. The cheap SCC-heuristic witness is
    # computed first: it caps the depth of every mode-combination search, and
    # decides emptiness/pruning when the seed enumeration is skipped.
    seed = None
    seed_edges = None
    heuristic = None
    if exact_requested:
        heuristic = generalized_accepting_lasso(
            G_acc, all_streett, rabin_pair=rabin_pair, need_witness=True
        )
        if heuristic is None:
            # Complete emptiness check: no accepted lasso exists at all.
            return None
        h_edges = max(1, len(heuristic.get("lasso_vertices", [])) - 1)
        if max_total_len is not None and h_edges > int(max_total_len):
            seed_bound = int(max_total_len)
        else:
            seed_bound = h_edges
        if seed_bound < 1:
            return None
        # The mode enumeration is exponential in the number of pairs; on large
        # products with many pairs and a loose heuristic bound, leave the
        # optimisation to the SAT/MaxSAT backend (bounded by the heuristic).
        seed_feasible = (
            (1 << len(all_streett)) <= 64
            or G_acc.vcount() <= 2000
            or seed_bound <= 24
        )
        try:
            if seed_feasible:
                seed = _shortest_streett_pairs_fair_lasso(
                    G_acc, all_streett, rabin_pair=rabin_pair, max_total_len=seed_bound
                )
        except Exception:
            seed = None
        if seed is not None:
            seed_edges = max(1, len(seed.get("lasso", [])) - 1)
        elif seed_feasible and max_total_len is not None and h_edges > int(max_total_len):
            # The exhaustive mode search proved nothing exists at or under the
            # incumbent bound: prune this candidate.
            return None
        else:
            # Seed skipped or defensive: the heuristic witness (capped by the
            # caller's bound where applicable) bounds the backends.
            seed_edges = h_edges if max_total_len is None else min(h_edges, max(1, int(max_total_len)))

    # Optional bounded exact search (used by global winner-set minimisation).
    # If we only care about improving an incumbent best length, attempt an exact witness of length <= max_total_len.
    if exact_requested and max_total_len is not None:
        try:
            bound = int(max_total_len)
        except Exception:
            bound = None
        if bound is not None and bound < 1:
            return None
        if seed_edges is not None and (bound is None or seed_edges < bound):
            bound = seed_edges

        try:
            H_par, dims = _parity_encode_acceptance_pairs(G_acc, all_streett, rabin_pair=rabin_pair)
            attempts = []
            if opt_flag:
                attempts.append("OPT_MAXSAT")
            if pbls_flag:
                attempts.append("PBLS")
            if bf_flag:
                attempts.append("BRUTE_FORCE")

            for kind in attempts:
                try:
                    if kind == "OPT_MAXSAT":
                        from pbls_opt import opt_maxsat_min_lasso
                        exact = opt_maxsat_min_lasso(H_par, dims, max_total_len=bound, prefer_maxsat=True)
                        break
                    if kind == "PBLS":
                        from pbls import pbls_min_lasso
                        exact = pbls_min_lasso(H_par, dims, max_total_len=bound, prefer_sat=True)
                        break
                    if kind == "BRUTE_FORCE":
                        from bruteforce_lasso_bfs import bruteforce_min_lasso
                        exact = bruteforce_min_lasso(H_par, dims, max_total_len=bound)
                        break
                except Exception as inner_ex:
                    last_ex = inner_ex
                    exact = None
                    continue
        except Exception as ex:
            last_ex = ex
            exact = None

        if exact is None:
            if seed is None and last_ex is not None and _is_unsat_within_bound(last_ex):
                # No seed witness in hand and the backend proved there is no
                # lasso within the bound: report a miss so the caller prunes.
                return None
            # Otherwise a seed witness exists within the bound (a backend
            # unsat claim would contradict it) or the backend merely failed;
            # fall through to the unbounded attempt / seed fallback.
            if last_ex is not None and verbose:
                print(f"[GR1 Native] bounded exact backend failed ({last_ex}); falling back to seed witness.")

    if not exact_requested:
        # Baseline: cheap SCC-based heuristic witness (no optimisation claim).
        heuristic = generalized_accepting_lasso(G_acc, all_streett, rabin_pair=rabin_pair, need_witness=True)
        if heuristic is None:
            return None
        heuristic["accept_graph"] = G_acc
        heuristic["streett_pairs"] = all_streett
        heuristic["rabin_pair"] = rabin_pair
        heuristic["lasso_method"] = "SCC_HEURISTIC"
        return heuristic

    # If bounded exact already succeeded, decode and return it.
    if exact is None:
        ub_edges = seed_edges
        if max_total_len is not None:
            try:
                ub_edges = min(ub_edges, max(1, int(max_total_len)))
            except Exception:
                pass

        # Try exact shortest-lasso search on a parity-encoded version of the same acceptance graph.
        try:
            H_par, dims = _parity_encode_acceptance_pairs(G_acc, all_streett, rabin_pair=rabin_pair)
            attempts = []
            if opt_flag:
                attempts.append("OPT_MAXSAT")
            if pbls_flag:
                attempts.append("PBLS")
            if bf_flag:
                attempts.append("BRUTE_FORCE")

            last_ex = None
            for kind in attempts:
                try:
                    if kind == "OPT_MAXSAT":
                        from pbls_opt import opt_maxsat_min_lasso
                        exact = opt_maxsat_min_lasso(H_par, dims, max_total_len=ub_edges, prefer_maxsat=True)
                        break
                    if kind == "PBLS":
                        from pbls import pbls_min_lasso
                        exact = pbls_min_lasso(H_par, dims, max_total_len=ub_edges, prefer_sat=True)
                        break
                    if kind == "BRUTE_FORCE":
                        from bruteforce_lasso_bfs import bruteforce_min_lasso
                        exact = bruteforce_min_lasso(H_par, dims, max_total_len=ub_edges)
                        break
                except Exception as inner_ex:
                    last_ex = inner_ex
                    exact = None
                    continue
            if exact is None and last_ex is not None and verbose:
                print(f"[GR1 Native] exact lasso backend failed ({last_ex}); falling back to seed witness.")
        except Exception as ex:
            if verbose:
                print(f"[GR1 Native] exact lasso backend failed ({ex}); falling back to seed witness.")
            exact = None

    if exact is None:
        # The seed is itself an exact accepted lasso for this acceptance.
        exact = seed
    if exact is None:
        # No backend result and no seed: return the heuristic witness.
        heuristic["accept_graph"] = G_acc
        heuristic["streett_pairs"] = all_streett
        heuristic["rabin_pair"] = rabin_pair
        heuristic["lasso_method"] = "SCC_HEURISTIC"
        return heuristic

    prefix_names = exact.get("prefix_names", [])
    cycle_names = exact.get("cycle_names", [])
    lasso_names = exact.get("lasso", [])
    prefix_vertices = _lasso_names_to_vertices(G_acc, prefix_names)
    cycle_vertices = _lasso_names_to_vertices(G_acc, cycle_names)
    lasso_vertices = _lasso_names_to_vertices(G_acc, lasso_names)
    if prefix_vertices is None or cycle_vertices is None or lasso_vertices is None:
        if verbose:
            print("[GR1 Native] exact lasso decode failed; falling back to SCC witness.")
        heuristic["accept_graph"] = G_acc
        heuristic["streett_pairs"] = all_streett
        heuristic["rabin_pair"] = rabin_pair
        heuristic["lasso_method"] = "SCC_HEURISTIC"
        return heuristic
    witness_graph = _build_lasso_witness_graph(G_acc, lasso_vertices) if lasso_vertices else None
    res = {
        "comp_set": set(cycle_vertices) if cycle_vertices else set(),
        "prefix_vertices": prefix_vertices,
        "cycle_vertices": cycle_vertices,
        "lasso_vertices": lasso_vertices,
        "witness_graph": witness_graph,
        "prefix_names": prefix_names,
        "cycle_names": cycle_names,
        "lasso_names": lasso_names,
        "accept_graph": G_acc,
        "streett_pairs": all_streett,
        "rabin_pair": rabin_pair,
        "lasso_method": exact.get("used", "EXACT"),
    }
    return res


def _prepare_punishment_data(modules, GPar, M, cgsFlag, losers, TTPG, PUN, SECURE, perfPGSolver, TTPG_vmax, TTPG_emax,
                             PUN_STRAT=None, streett_mode=None):
    r"""Compute punishing regions and secure edges for every loser."""
    secure_edges_by_player = {}
    profile_log = (os.environ.get("GR1_NATIVE_PROFILE", "") == "1")

    for pl in losers:
        pl_name = list(modules[pl][1])[0]
        try:
            game = TTPG[pl_name]
        except KeyError:
            if cgsFlag:
                startPGSolver = time.time() * 1000
                sequencer_cgs_single(pl, GPar, TTPG, modules)
                perfPGSolver += time.time() * 1000 - startPGSolver
            else:
                startPGSolver = time.time() * 1000
                sequencer_rmg_single(pl, GPar, TTPG, modules)
                perfPGSolver += time.time() * 1000 - startPGSolver
            game = TTPG[pl_name]
            if TTPG_vmax < game.vcount():
                TTPG_vmax = game.vcount()
            if TTPG_emax < game.ecount():
                TTPG_emax = game.ecount()

        if pl_name not in PUN:
            startPGSolver = time.time() * 1000
            if PUN_STRAT is not None:
                PUN = compute_pun_gr1(
                    pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag, streett_mode=streett_mode, PUN_STRAT=PUN_STRAT
                )
            else:
                PUN = compute_pun_gr1(pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag, streett_mode=streett_mode)
            perfPGSolver += time.time() * 1000 - startPGSolver
            if profile_log:
                print(f"[GR1 Native/Profile] computed PUN[{pl_name}] in {time.time()*1000 - startPGSolver:.1f} ms")
        elif profile_log:
            print(f"[GR1 Native/Profile] reused PUN[{pl_name}]")

        if pl_name not in SECURE:
            t_secure = time.time() * 1000
            SECURE[pl_name] = _compute_secure_edge_set_for_loser(GPar, game, PUN[pl_name], pl, modules)
            if profile_log:
                print(f"[GR1 Native/Profile] computed SECURE[{pl_name}] in {time.time()*1000 - t_secure:.1f} ms")
        elif profile_log:
            print(f"[GR1 Native/Profile] reused SECURE[{pl_name}]")
        secure_edges_by_player[pl_name] = SECURE[pl_name]

    return PUN, SECURE, secure_edges_by_player, perfPGSolver, TTPG_vmax, TTPG_emax


def _ensure_loser_punishment_cache(modules, GPar, M, cgsFlag, pl, TTPG, PUN, SECURE, perfPGSolver, TTPG_vmax, TTPG_emax,
                                   profile_log=False, streett_mode=None, PUN_STRAT=None):
    r"""Compute one loser's Pun_l and secure edges, caching across winner sets.

    The sequentialised game and the punishing region depend only on the
    player, not on the winner set, so they are computed once and reused by
    every W that makes that player a loser.
    """
    pl_name = list(modules[pl][1])[0]
    try:
        game = TTPG[pl_name]
    except KeyError:
        if cgsFlag:
            startPGSolver = time.time() * 1000
            sequencer_cgs_single(pl, GPar, TTPG, modules)
            perfPGSolver += time.time() * 1000 - startPGSolver
        else:
            startPGSolver = time.time() * 1000
            sequencer_rmg_single(pl, GPar, TTPG, modules)
            perfPGSolver += time.time() * 1000 - startPGSolver
        game = TTPG[pl_name]
        if TTPG_vmax < game.vcount():
            TTPG_vmax = game.vcount()
        if TTPG_emax < game.ecount():
            TTPG_emax = game.ecount()

    if pl_name not in PUN:
        startPGSolver = time.time() * 1000
        if PUN_STRAT is not None:
            PUN = compute_pun_gr1(
                pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag, streett_mode=streett_mode, PUN_STRAT=PUN_STRAT
            )
        else:
            PUN = compute_pun_gr1(pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag, streett_mode=streett_mode)
        perfPGSolver += time.time() * 1000 - startPGSolver
        if profile_log:
            print(f"[GR1 Native/Profile] computed PUN[{pl_name}] in {time.time()*1000 - startPGSolver:.1f} ms")
    elif profile_log:
        print(f"[GR1 Native/Profile] reused PUN[{pl_name}]")

    if pl_name not in SECURE:
        t_secure = time.time() * 1000
        SECURE[pl_name] = _compute_secure_edge_set_for_loser(GPar, game, PUN[pl_name], pl, modules)
        if profile_log:
            print(f"[GR1 Native/Profile] computed SECURE[{pl_name}] in {time.time()*1000 - t_secure:.1f} ms")
    elif profile_log:
        print(f"[GR1 Native/Profile] reused SECURE[{pl_name}]")

    return pl_name, PUN, SECURE, perfPGSolver, TTPG_vmax, TTPG_emax


def _iter_winner_sets(modules, descending=True):
    r"""Enumerate winner sets, largest-first unless searching for a counterexample."""
    N = len(modules)
    all_sets = []
    for n in range(N + 1):
        from itertools import combinations
        for subset in combinations(list(range(N)), n):
            all_sets.append(subset)
    if descending:
        return list(reversed(all_sets))
    return all_sets


def _run_native_gr1_core(prob, modules, GPar, goal_infos, M, cgsFlag, pf, DPW_prop, PFAlphabets, draw_flag,
                         streett_mode=None, forced_winner_set=None, NBW_prop=None):
    r"""Shared driver for all four queries on the native GR(1) route.

    Follows Algorithm 1 for each candidate winner set W:
      line 2  `_ensure_loser_punishment_cache` -> Pun_l for every loser
      line 3  `build_native_GPar_L_from_intersections` -> hat{H}_W
      line 4  `_solve_existence_on_candidate` -> shortest accepted lasso

    With an exact backend enabled and no fixed winner set, the search does
    not stop at the first witness: it keeps the shortest lasso found so far
    and bounds the remaining candidates by it.

    Returns (PGSolver time in ms, max TTPG vertices, max TTPG edges).
    """
    TTPG = Graph(directed=True)
    PUN = {}
    PUN_STRAT = {}
    SECURE = {}
    TTPG_vmax = 0
    TTPG_emax = 0
    perfPGSolver = 0.0

    found = False
    winning_coal = None
    witness = None
    witness_graph = None
    verbose = False
    try:
        verbose = check_verbose_flag()
    except Exception:
        verbose = False
    profile_log = (os.environ.get("GR1_NATIVE_PROFILE", "") == "1")
    want_strategy = False
    try:
        want_strategy = check_strategy_flag()
    except Exception:
        want_strategy = False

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
    need_witness = bool(draw_flag or prob == "s" or exact_witness_flags or want_strategy)
    global_minimise_across_winner_sets = bool(
        (prob in ("e", "a", "s"))
        and exact_witness_flags
        and forced_winner_set is None
        and need_witness
    )
    if global_minimise_across_winner_sets and verbose:
        print("[GR1 Native] Global minimisation enabled: searching all winner sets for the shortest accepted lasso.")

    t_loop0 = time.time() * 1000
    # Heuristic: for A-Nash (counterexample search), smaller winner sets induce more losers and
    # typically much smaller candidate graphs, which avoids expensive acceptance on the full arena.
    if forced_winner_set is not None:
        winner_sets = [tuple(forced_winner_set)]
    else:
        winner_sets = _iter_winner_sets(modules, descending=(prob != "a"))
    best_edges = None
    for subset_idx, w in enumerate(winner_sets, start=1):
        if verbose:
            print(f"[GR1 Native] Trying winners={list(w)}")
        if profile_log:
            print(f"[GR1 Native/Profile] subset {subset_idx}/{len(winner_sets)} winners={list(w)}")
        losers = [i for i in range(len(modules)) if i not in w]

        # ---- Algorithm 1, line 2: punishing regions Pun_l for every loser, and
        # the secure edge sets Sec_l of Definition 2. Both are cached per player
        # because neither depends on the winner set, only on which player is
        # deviating. If the initial state ever falls outside some Pun_l then
        # L(hat{H}_W) = {} and this winner set is abandoned immediately.
        early_empty = False
        allowed_states = None
        allowed_secure_edges = None
        if losers:
            t_pun = time.time() * 1000
            allowed_states = set(range(GPar.vcount()))
            for pl in losers:
                pl_name, PUN, SECURE, perfPGSolver, TTPG_vmax, TTPG_emax = _ensure_loser_punishment_cache(
                    modules, GPar, M, cgsFlag, pl, TTPG, PUN, SECURE, perfPGSolver, TTPG_vmax, TTPG_emax,
                    profile_log=profile_log, streett_mode=streett_mode,
                    PUN_STRAT=(PUN_STRAT if want_strategy else None),
                )
                allowed_states &= set(PUN.get(pl_name, []))
                if not allowed_states or 0 not in allowed_states:
                    early_empty = True
                    break
                se = SECURE.get(pl_name, set())
                allowed_secure_edges = set(se) if allowed_secure_edges is None else (allowed_secure_edges & set(se))
            if verbose:
                print(f"[GR1 Native] punishment prep losers={losers} took {time.time()*1000 - t_pun:.1f} ms")
            if profile_log:
                print(f"[GR1 Native/Profile] punishment prep losers={losers} took {time.time()*1000 - t_pun:.1f} ms")
        else:
            if profile_log:
                print("[GR1 Native/Profile] punishment prep skipped (no losers)")

        # ---- Algorithm 1, line 3: hat{H}_W, the punishing-secure restriction.
        # With no losers there is nothing to punish and the restriction is the
        # identity, which is why the all-winner rows show hat{H}_W equal to the
        # product graph in the evaluation tables.
        t_gl = time.time() * 1000
        if losers:
            if early_empty:
                GPar_L = Graph(directed=True)
            else:
                GPar_L = build_native_GPar_L_from_intersections(GPar, allowed_states, allowed_secure_edges)
        else:
            GPar_L = copy.copy(GPar)
        if verbose:
            print(f"[GR1 Native] GPar_L states={GPar_L.vcount()} edges={GPar_L.ecount()} built in {time.time()*1000 - t_gl:.1f} ms")
        if profile_log:
            print(f"[GR1 Native/Profile] GPar_L states={GPar_L.vcount()} edges={GPar_L.ecount()} built in {time.time()*1000 - t_gl:.1f} ms")

        if os.environ.get("YNOT_GRAPH_COUNT_ONLY", "0") == "1":
            def _acceptance_count_graph(base_graph):
                r"""Build the acceptance graph for size reporting only, skipping the search."""
                if base_graph is None or base_graph.vcount() == 0:
                    return Graph(directed=True)
                if (pf is not None) and (not is_gr1(pf)) and NBW_prop is not None:
                    return _nbw_product_stats_with_edge_multiplicity(
                        base_graph, NBW_prop, PFAlphabets[0] if PFAlphabets else [], cgsFlag
                    )
                G_acc, _, _ = _spec_acceptance_pairs(
                    base_graph, pf, PFAlphabets, DPW_prop, cgsFlag, prob,
                    spec_is_gr1=(pf is not None and is_gr1(pf)),
                    streett_mode=streett_mode, verbose=verbose,
                )
                return G_acc

            try:
                G_full_acc = _acceptance_count_graph(GPar)
            except Exception:
                G_full_acc = Graph(directed=True)
            try:
                G_restricted_acc = _acceptance_count_graph(GPar_L)
            except Exception:
                G_restricted_acc = Graph(directed=True)
            _log_mrs_graph_counts_from_graph(G_full_acc, stage="full_acceptance", winners=w)
            _log_mrs_graph_counts_from_graph(G_restricted_acc, stage="restricted_acceptance", winners=w)
            found = G_restricted_acc.vcount() != 0
            winning_coal = w
            witness = None
            witness_graph = None
            break

        if GPar_L.vcount() == 0:
            continue

        # ---- Algorithm 1, line 4: shortest accepting lasso of hat{H}_W.
        # The incumbent length bounds the remaining search; a lasso of one edge
        # cannot be beaten, so the enumeration stops there.
        t_acc = time.time() * 1000
        max_total_len = None
        if global_minimise_across_winner_sets and best_edges is not None:
            if best_edges <= 1:
                break
            max_total_len = best_edges - 1
        res = _solve_existence_on_candidate(
            GPar_L, goal_infos, w, prob, pf, PFAlphabets, DPW_prop, cgsFlag,
            spec_is_gr1=(pf is not None and is_gr1(pf)),
            need_witness=need_witness,
            streett_mode=streett_mode,
            verbose=verbose,
            max_total_len=max_total_len,
            NBW_prop=NBW_prop,
        )
        if verbose:
            print(f"[GR1 Native] acceptance check took {time.time()*1000 - t_acc:.1f} ms -> {'hit' if res is not None else 'miss'}")
        if profile_log:
            print(f"[GR1 Native/Profile] acceptance check took {time.time()*1000 - t_acc:.1f} ms -> {'hit' if res is not None else 'miss'}")
        if res is None:
            continue

        if global_minimise_across_winner_sets:
            # Objective: minimise total lasso length in edges (prefix+loop).
            try:
                lasso_vertices = res.get("lasso_vertices", [])
                cur_edges = max(0, len(lasso_vertices) - 1) if lasso_vertices is not None else None
            except Exception:
                cur_edges = None
            if cur_edges is None:
                try:
                    lasso_names = res.get("lasso_names", [])
                    cur_edges = max(0, len(lasso_names) - 1) if lasso_names is not None else None
                except Exception:
                    cur_edges = None

            if cur_edges is None:
                # Should not happen in witness mode; conservatively treat as a hit but without improvement.
                cur_edges = best_edges if best_edges is not None else 10 ** 18

            if best_edges is None or cur_edges < best_edges:
                found = True
                best_edges = cur_edges
                winning_coal = w
                witness = res
                witness_graph = res.get("witness_graph")
                if verbose:
                    print(f"[GR1 Native] New best witness: edges={best_edges} winners={list(w)}")
                if profile_log:
                    print(f"[GR1 Native/Profile] new best witness edges={best_edges} at {time.time()*1000 - t_loop0:.1f} ms")
            continue

        found = True
        winning_coal = w
        witness = res
        witness_graph = res.get("witness_graph")
        if profile_log:
            print(f"[GR1 Native/Profile] found witness after {time.time()*1000 - t_loop0:.1f} ms")
        break

    return {
        "found": found,
        "winning_coal": winning_coal,
        "witness": witness,
        "witness_graph": witness_graph,
        "best_edges": best_edges,
        "global_min": global_minimise_across_winner_sets,
        "perfPGSolver": perfPGSolver,
        "TTPG_vmax": TTPG_vmax,
        "TTPG_emax": TTPG_emax,
        "TTPG": TTPG,
        "PUN_STRAT": PUN_STRAT,
    }


def enash_gr1_native(modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets, M,
                     streett_mode=None, NBW_prop=None, forced_winner_set=None):
    r"""E-Nash on the native GR(1) route; see `_run_native_gr1_core`."""
    out = _run_native_gr1_core("e", modules, GPar, _build_goal_infos(modules), M, cgsFlag, pf, DPW_prop, PFAlphabets,
                               draw_flag, streett_mode=streett_mode, NBW_prop=NBW_prop,
                               forced_winner_set=forced_winner_set)
    if out["found"]:
        print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')
        _log_mrs_graph_counts_from_witness(out.get("witness"), out.get("winning_coal"))
        exact_witness_flags = False
        want_strategy = False
        try:
            exact_witness_flags = (
                check_pbls_flag()
                or check_optmaxsat_flag()
                or check_bruteforce_flag()
                or check_direct_lasso_flag()
            )
            want_strategy = check_strategy_flag()
        except Exception:
            exact_witness_flags = False
            want_strategy = False
        if out["witness_graph"] is not None and out["witness"] is not None and (draw_flag or exact_witness_flags or want_strategy):
            _print_witness_lasso(out["witness_graph"], out["witness"], modules, out["winning_coal"], pf=pf, streett_mode=streett_mode)
        _maybe_write_native_strategy_certificate(out, modules, "enash", pf)
    else:
        print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in any NE <<<')
    return out["perfPGSolver"], out["TTPG_vmax"], out["TTPG_emax"]


def anash_gr1_native(modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets, M,
                     streett_mode=None, NBW_prop=None, forced_winner_set=None):
    # Search for a counterexample NE violating the property (for LTL specs, main passes DPW of !pf).
    r"""A-Nash on the native GR(1) route; see `_run_native_gr1_core`."""
    out = _run_native_gr1_core("a", modules, GPar, _build_goal_infos(modules), M, cgsFlag, pf, DPW_prop, PFAlphabets,
                               draw_flag, streett_mode=streett_mode, NBW_prop=NBW_prop,
                               forced_winner_set=forced_winner_set)
    if out["found"]:
        print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in ALL NE <<<')
        _log_mrs_graph_counts_from_witness(out.get("witness"), out.get("winning_coal"))
        exact_witness_flags = False
        want_strategy = False
        try:
            exact_witness_flags = (
                check_pbls_flag()
                or check_optmaxsat_flag()
                or check_bruteforce_flag()
                or check_direct_lasso_flag()
            )
            want_strategy = check_strategy_flag()
        except Exception:
            exact_witness_flags = False
            want_strategy = False
        if out["witness_graph"] is not None and out["witness"] is not None and (draw_flag or exact_witness_flags or want_strategy):
            _print_witness_lasso(out["witness_graph"], out["witness"], modules, out["winning_coal"], pf=pf, streett_mode=streett_mode)
        _maybe_write_native_strategy_certificate(out, modules, "anash", pf)
    else:
        print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in ALL NE <<<')
    return out["perfPGSolver"], out["TTPG_vmax"], out["TTPG_emax"]


def nonemptiness_gr1_native(modules, GPar, draw_flag, cgsFlag, M, streett_mode=None):
    r"""Non-emptiness on the native GR(1) route; see `_run_native_gr1_core`."""
    out = _run_native_gr1_core("n", modules, GPar, _build_goal_infos(modules), M, cgsFlag, None, None, None, draw_flag,
                               streett_mode=streett_mode)
    if out["found"]:
        print('>>> YES, there exists NE <<<')
        _log_mrs_graph_counts_from_witness(out.get("witness"), out.get("winning_coal"))
        want_strategy = False
        try:
            want_strategy = check_strategy_flag()
        except Exception:
            want_strategy = False
        if out["witness_graph"] is not None and (draw_flag or want_strategy):
            printSynthSigmaDetails(out["witness_graph"])
        if out["witness_graph"] is not None and out["witness"] is not None and want_strategy:
            _print_witness_lasso(out["witness_graph"], out["witness"], modules, out["winning_coal"], pf=None, streett_mode=streett_mode)
        _maybe_write_native_strategy_certificate(out, modules, "nonemptiness", None)
    else:
        print('>>> NO, there exists no NE <<<')
    return out["perfPGSolver"], out["TTPG_vmax"], out["TTPG_emax"]


def crs_gr1_native(modules, GPar, draw_flag, cgsFlag, pf, DPW_prop, PFAlphabets, M,
                   streett_mode=None, NBW_prop=None, forced_winner_set=None):
    r"""CRS (and MRS) on the native GR(1) route; see `_run_native_gr1_core`.

    This is the entry point for the GR(1)--GR(1) rows of the evaluation,
    where the default exact procedure is the RC2 OPT-MaxSAT search of
    `pbls_opt` (Theorem 4).
    """
    out = _run_native_gr1_core("s", modules, GPar, _build_goal_infos(modules), M, cgsFlag, pf, DPW_prop, PFAlphabets,
                               draw_flag, streett_mode=streett_mode, NBW_prop=NBW_prop,
                               forced_winner_set=forced_winner_set)
    if out["found"]:
        print('>>> YES, the property ' + replace_symbols(pf) + ' is satisfied in some NE <<<')
        print("Winning Coalition", num2name(out.get("winning_coal") or (), modules))
        _log_mrs_graph_counts_from_witness(out.get("witness"), out.get("winning_coal"))
        if out["witness_graph"] is not None and out["witness"] is not None:
            _print_witness_lasso(
                out["witness_graph"],
                out["witness"],
                modules,
                out.get("winning_coal"),
                pf=None,
                streett_mode=streett_mode,
                show_details=True,
            )
            _print_witness_acceptance_summary(out["witness"])
        _maybe_write_native_strategy_certificate(out, modules, "crs", pf)
    else:
        print('>>> NO, the property ' + replace_symbols(pf) + ' is not satisfied in any NE <<<')
    return out["perfPGSolver"], out["TTPG_vmax"], out["TTPG_emax"]
