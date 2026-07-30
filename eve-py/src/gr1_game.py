# -*- coding: utf-8 -*-
r"""GR(1) product game over an arena with an explicit valuation function.

`build_gr1_product_game` pairs each state of a (already sequentialised) game
with the GR(1) monitor state reached on that state's valuation, and returns
the game together with its Streett pair (E, C). `generatepun.compute_pun_gr1`
solves exactly this product to obtain a loser's punishing region without ever
building an LTL automaton for that loser's goal.

The caller supplies `valuation_fn` because the label layout differs between
CGS and RMG products and between base and intermediate (deviation) vertices.
"""

from igraph import Graph
from gr1 import parse_gr1, update_index
from utils import alpha2wordset


def _normalize_val(val):
    r"""Flatten a vertex valuation into a flat list of atoms."""
    if val is None:
        return []
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], (list, set, frozenset, tuple)):
        val = val[1]
    if isinstance(val, (set, frozenset, tuple)):
        val = list(val)
    if isinstance(val, list):
        flat = []
        for x in val:
            if isinstance(x, (list, tuple, set, frozenset)):
                flat.extend(list(x))
            else:
                flat.append(x)
        return flat
    return [val]


def build_gr1_dsw(assumptions, guarantees, alphabets):
    r"""Deterministic Streett automaton for a GR(1) formula (see `gr1_streett`)."""
    m = len(assumptions)
    n = len(guarantees)

    dsw = Graph(directed=True)
    state_to_idx = {}
    for i in range(m + 1):
        for j in range(n + 1):
            idx = dsw.vcount()
            dsw.add_vertex(label=(i, j), ass_idx=i, guar_idx=j)
            state_to_idx[(i, j)] = idx

    wordset = alpha2wordset(alphabets)

    for (i, j), src_idx in state_to_idx.items():
        for w in wordset:
            valuation = set(w)
            next_i = update_index(i, assumptions, valuation)
            next_j = update_index(j, guarantees, valuation)
            dst_idx = state_to_idx[(next_i, next_j)]
            word = set(w) if w else set([""])
            dsw.add_edge(src_idx, dst_idx, word=word)

    if m == 0:
        E = set(range(dsw.vcount()))
    else:
        E = set([v.index for v in dsw.vs if v["ass_idx"] == 0])

    if n == 0:
        C = set(range(dsw.vcount()))
    else:
        C = set([v.index for v in dsw.vs if v["guar_idx"] == 0])

    return dsw, E, C


def _dsw_delta(dsw, q_idx, valuation, alphabets):
    r"""Transition function of the deterministic Streett automaton."""
    atoms = _normalize_val(valuation)
    L_t = set(alphabets).intersection(set(atoms))
    if not L_t:
        L_t = set([""])
    edge = dsw.es.find(_source=q_idx, word=L_t)
    return edge.target


def build_gr1_product_game(game, gr1_formula, alphabets, valuation_fn):
    r"""Product of a sequentialised game with a GR(1) monitor.

    `valuation_fn` supplies each vertex's valuation, because the label layout
    differs between CGS and RMG products and between base and intermediate
    (deviation) vertices. Returns the product together with its Streett pair
    (E, C); `generatepun.compute_pun_gr1` solves exactly this to obtain a
    loser's punishing region without ever building an LTL automaton for that
    loser's goal.
    """
    assumptions, guarantees = parse_gr1(gr1_formula)
    m = len(assumptions)
    n = len(guarantees)
    alpha_set = set(alphabets)

    product = Graph(directed=True)
    state_to_idx = {}
    out_edges = [[] for _ in range(game.vcount())]
    for e in game.es:
        out_edges[e.source].append(e.target)

    consumed_by_state = {}
    delta_cache = {}

    def _monitor_next(q_state, valuation):
        r"""Advance the GR(1) monitor on a vertex's valuation."""
        a_idx, g_idx = q_state
        valuation = set(_normalize_val(valuation)).intersection(alpha_set)
        a_next = update_index(a_idx, assumptions, valuation)
        g_next = update_index(g_idx, guarantees, valuation)
        return (a_next, g_next)

    # init: q0 = 0, then consume initial valuation
    init_val = valuation_fn(0)
    init_q = _monitor_next((0, 0), init_val)

    def add_state(s_idx, q_idx):
        r"""Add a (game state, monitor state) pair, returning its index."""
        key = (s_idx, q_idx)
        if key in state_to_idx:
            return state_to_idx[key]
        idx = product.vcount()
        product.add_vertex(label=key, game_state=s_idx, dsw_state=q_idx)
        state_to_idx[key] = idx
        return idx

    init_idx = add_state(0, init_q)
    queue = [init_idx]
    qpos = 0
    seen = set([init_idx])
    edge_pairs = []

    while qpos < len(queue):
        v_idx = queue[qpos]
        qpos += 1
        v = product.vs[v_idx]
        s_idx = v["game_state"]
        q_idx = v["dsw_state"]
        for t_idx in out_edges[s_idx]:
            try:
                consumed = consumed_by_state[t_idx]
            except KeyError:
                consumed = valuation_fn(t_idx)
                consumed_by_state[t_idx] = consumed
            cache_key = (q_idx, t_idx)
            try:
                next_q = delta_cache[cache_key]
            except KeyError:
                next_q = _monitor_next(q_idx, consumed)
                delta_cache[cache_key] = next_q
            nxt_idx = add_state(t_idx, next_q)
            if nxt_idx not in seen:
                seen.add(nxt_idx)
                queue.append(nxt_idx)
            edge_pairs.append((v_idx, nxt_idx))

    if edge_pairs:
        product.add_edges(edge_pairs)

    if m == 0:
        E = set(range(product.vcount()))
    else:
        E = set([v.index for v in product.vs if v["dsw_state"][0] == 0])
    if n == 0:
        C = set(range(product.vcount()))
    else:
        C = set([v.index for v in product.vs if v["dsw_state"][1] == 0])

    return product, (E, C)
