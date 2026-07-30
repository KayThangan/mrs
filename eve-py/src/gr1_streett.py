# -*- coding: utf-8 -*-
r"""Deterministic Streett word automaton and Streett game for a GR(1) formula.

A GR(1) implication AND_a G F alpha_a -> AND_g G F beta_g is satisfied by a
run iff it is accepted by a small deterministic Streett automaton whose pairs
encode "either some assumption stops recurring, or every guarantee keeps
recurring". `build_gr1_dsw` builds that automaton and
`build_gr1_streett_game` products it with the arena.

This is the construction that lets the GR(1) settings avoid LTL
determinisation entirely: the monitor is polynomial in the formula, whereas
the corresponding LTL route would be doubly exponential (compare Theorem 2
with Theorems 3 and 4).
"""

from igraph import Graph
from utils import alpha2wordset
from gr1 import parse_gr1, update_index


def build_gr1_dsw(assumptions, guarantees, alphabets):
    r"""Deterministic Streett automaton for a GR(1) formula.

    States are (assumption index, guarantee index) pairs tracking how far
    each side's recurrence conjuncts have progressed; the Streett pairs then
    say "either the assumption index stops cycling, or the guarantee index
    keeps cycling". The automaton is polynomial in the formula, which is what
    lets the GR(1) settings avoid LTL determinisation altogether.
    """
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

    # Streett pair (E, C): if assumptions cycle infinitely often then guarantees cycle infinitely often
    if m == 0:
        E = set(range(dsw.vcount()))
    else:
        E = set([v.index for v in dsw.vs if v["ass_idx"] == 0])

    if n == 0:
        C = set(range(dsw.vcount()))
    else:
        C = set([v.index for v in dsw.vs if v["guar_idx"] == 0])

    return dsw, E, C


def _normalize_valuation(valuation):
    r"""Project a valuation onto the alphabet, with the empty-letter convention."""
    if valuation is None:
        return []
    # updateLabM wraps labels as ("M-i", [ap...])
    if isinstance(valuation, tuple) and len(valuation) == 2 and isinstance(valuation[1], (list, set, frozenset, tuple)):
        valuation = valuation[1]
    if isinstance(valuation, (set, frozenset, tuple)):
        valuation = list(valuation)
    if isinstance(valuation, list):
        flat = []
        for x in valuation:
            if isinstance(x, (list, tuple, set, frozenset)):
                flat.extend(list(x))
            else:
                flat.append(x)
        return flat
    return [valuation]


def _dsw_delta(dsw, q_idx, valuation, alphabets):
    r"""Transition function of the deterministic Streett automaton."""
    atoms = _normalize_valuation(valuation)
    L_t = set(alphabets).intersection(set(atoms))
    if not L_t:
        L_t = set([""])
    edge = dsw.es.find(_source=q_idx, word=L_t)
    return edge.target


def build_gr1_streett_game(arena, gr1_formula, alphabets):
    r"""Product of an arena with a GR(1) formula's Streett automaton.

    Returns the product game and its Streett pair (E, C). Used for the
    verbose GR(1) diagnostics printed by `main` and as the shape the
    punishment games in `gr1_game` follow.
    """
    assumptions, guarantees = parse_gr1(gr1_formula)
    dsw, E_dsw, C_dsw = build_gr1_dsw(assumptions, guarantees, alphabets)

    product = Graph(directed=True)
    state_to_idx = {}

    # initial state: feed the initial arena label to the automaton
    init_val = arena.vs[0]["label"]
    init_q = _dsw_delta(dsw, 0, init_val, alphabets)

    def add_state(s_idx, q_idx):
        r"""Add an (arena state, automaton state) pair, returning its index."""
        key = (s_idx, q_idx)
        if key in state_to_idx:
            return state_to_idx[key]
        idx = product.vcount()
        product.add_vertex(label=key, arena_state=s_idx, dsw_state=q_idx, val=arena.vs[s_idx]["label"])
        state_to_idx[key] = idx
        return idx

    init_idx = add_state(0, init_q)

    # BFS expansion
    queue = [init_idx]
    seen = set([init_idx])
    while queue:
        v_idx = queue.pop(0)
        v = product.vs[v_idx]
        s_idx = v["arena_state"]
        q_idx = v["dsw_state"]
        for e in arena.es.select(_source=s_idx):
            t_idx = e.target
            next_val = arena.vs[t_idx]["label"]
            next_q = _dsw_delta(dsw, q_idx, next_val, alphabets)
            nxt_idx = add_state(t_idx, next_q)
            if nxt_idx not in seen:
                seen.add(nxt_idx)
                queue.append(nxt_idx)
            # preserve edge label if present
            if "direction" in arena.es.attributes():
                product.add_edge(v_idx, nxt_idx, direction=e["direction"])
            elif "word" in arena.es.attributes():
                product.add_edge(v_idx, nxt_idx, word=e["word"])
            else:
                product.add_edge(v_idx, nxt_idx)

    # lift Streett sets to product
    E = set([v.index for v in product.vs if v["dsw_state"] in E_dsw])
    C = set([v.index for v in product.vs if v["dsw_state"] in C_dsw])

    return product, (E, C)
