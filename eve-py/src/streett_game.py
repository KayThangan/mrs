# -*- coding: utf-8 -*-
r"""Streett(1) and Rabin(1) two-player game solving.

`streett1_winning` and `rabin1_winning` compute winning regions for a single
Streett/Rabin pair by nested attractor computation, over adjacency and
predecessor lists cached on the graph. `owners_from_itd` recovers which
vertices belong to which player from the sequentialisation's `itd`
(intermediate) marking: base vertices are coalition-owned and intermediate
vertices are deviator-owned.

This is the polynomial-time core behind GR(1) punishment. The paper computes
Pun_l for GR(1) goals "through Streett(1) punishment games via the standard
Rabin duality for winning regions (Piterman & Pnueli 2006)"; the coalition
wins the Streett(1) game exactly where the deviator cannot force its own
recurrence goal, which is the complement used to define Pun_l.
"""

from collections import deque


def _adj_pred_lists(G):
    """
    Distinct-successor adjacency and predecessor lists, cached on the graph
    itself. (A module-level cache keyed by id() is unsafe: CPython reuses
    object ids after garbage collection, so a later graph of the same size
    could silently pick up the wrong adjacency.) Parallel edges are collapsed:
    attractor and closure computations only depend on distinct moves.
    """
    try:
        cached = G["__streett_adj_cache"]
        if (
            isinstance(cached, tuple)
            and len(cached) == 3
            and cached[0] == (G.vcount(), G.ecount())
        ):
            return cached[1], cached[2]
    except Exception:
        pass

    n = G.vcount()
    out_sets = [set() for _ in range(n)]
    for e in G.es:
        out_sets[e.source].add(e.target)
    out = [sorted(s) for s in out_sets]
    preds_sets = [set() for _ in range(n)]
    for v in range(n):
        for t in out[v]:
            preds_sets[t].add(v)
    preds = [sorted(s) for s in preds_sets]
    try:
        G["__streett_adj_cache"] = ((n, G.ecount()), out, preds)
    except Exception:
        pass
    return out, preds


def owners_from_itd(G):
    r"""Vertex ownership from the sequentialisation's `itd` marking.

    Base vertices belong to the coalition (player 0) and intermediate
    vertices to the deviator (player 1), which is exactly the turn order the
    unilateral-deviation game needs.
    """
    owners = []
    for v in G.vs:
        owners.append(1 if v["itd"] else 0)
    return owners


def _successors(G, v):
    r"""Distinct successors of a vertex, from the cached adjacency."""
    out, _preds = _adj_pred_lists(G)
    return out[v]


def attractor(G, target, owners, player, allowed=None):
    r"""Attractor of a target set for one player.

    The standard fixpoint: add a vertex when its owner can move into the set,
    or when every move of the opponent already leads into it. This is the
    primitive that `streett1_winning` and `rabin1_winning` iterate, and it is
    what makes GR(1) punishment polynomial.
    """
    out, preds = _adj_pred_lists(G)
    if allowed is None:
        allowed = set(range(G.vcount()))
    else:
        allowed = set(allowed)

    target = set(target) & allowed
    attr = set(target)
    if not target:
        return attr

    remaining_succ = [0] * G.vcount()
    for v in allowed:
        remaining_succ[v] = sum(1 for t in out[v] if t in allowed)

    queue = deque(target)
    while queue:
        u = queue.popleft()
        for p in preds[u]:
            if p in attr:
                continue
            if owners[p] == player:
                attr.add(p)
                queue.append(p)
            else:
                remaining_succ[p] -= 1
                if remaining_succ[p] <= 0:
                    attr.add(p)
                    queue.append(p)

    return attr


def max_player_closed(G, allowed, owners, player):
    """
    Largest subset of `allowed` closed for `player`: player vertices keep at
    least one successor inside, opponent vertices keep all their successors
    inside. Worklist propagation instead of full rescans per round.
    """
    out, preds = _adj_pred_lists(G)
    allowed = set(allowed)

    succ_in = {}
    pending = deque()
    for v in allowed:
        n_in = sum(1 for t in out[v] if t in allowed)
        succ_in[v] = n_in
        if owners[v] == player:
            if n_in == 0:
                pending.append(v)
        else:
            # Opponent vertices must have every successor inside `allowed`.
            if n_in == 0 or n_in != len(out[v]):
                pending.append(v)

    removed = set()
    while pending:
        v = pending.popleft()
        if v in removed or v not in allowed:
            continue
        removed.add(v)
        for p in preds[v]:
            if p not in allowed or p in removed:
                continue
            succ_in[p] -= 1
            if owners[p] == player:
                if succ_in[p] <= 0:
                    pending.append(p)
            else:
                # Opponent vertex lost an inside successor: no longer closed.
                pending.append(p)

    return allowed - removed


def buchi_winning(G, buchi_set, owners, player, allowed=None):
    """
    Winning region for `player` with objective Inf(buchi_set), within the
    subgame induced by `allowed` (which must be closed for both players,
    as produced e.g. by max_player_closed).

    Classical recurrence: repeatedly remove the opponent attractor of the
    states that cannot even reach the Büchi set; at the fixpoint the player
    can re-reach the Büchi set from everywhere, hence visits it infinitely
    often. (Note: removing the opponent attractor of all non-Büchi states
    instead would compute the safety region "always B", which is wrong for
    recurrence targets that are left and re-entered, such as GR(1) counter
    monitors.)
    """
    if allowed is None:
        allowed = set(range(G.vcount()))
    else:
        allowed = set(allowed)

    W = set(allowed)
    opponent = 1 - player
    while True:
        B = set(buchi_set) & W
        if not B:
            return set()
        reach = attractor(G, B, owners, player, allowed=W)
        cannot_reach = W - reach
        if not cannot_reach:
            return W
        W = W - attractor(G, cannot_reach, owners, opponent, allowed=W)


def rabin1_winning(G, E, C, owners, player=1):
    """Winning region for Rabin(E, C): Inf(E) and Fin(C)."""
    remaining = set(range(G.vcount()))
    W = set()

    while True:
        safe = remaining - set(C)
        Z = max_player_closed(G, safe, owners, player)
        if not Z:
            break
        B = buchi_winning(G, set(E) & Z, owners, player, allowed=Z)
        if not B:
            break
        A = attractor(G, B, owners, player, allowed=remaining)
        if not A:
            break
        W |= A
        remaining -= A
    return W


def streett1_winning(G, E, C, owners, player=0):
    """
    Winning region for Streett(E, C), computed via Rabin duality.

    In finite turn-based games, Streett(E, C) for player p is dual to
    Rabin(E, C) for player 1-p, so determinacy yields:

        W_p^Streett(E, C) = V \\ W_{1-p}^Rabin(E, C).

    This helper computes only the winning region. Constructive strategy
    extraction, when needed, is handled separately by the caller.
    """
    if player == 0:
        W1 = rabin1_winning(G, E, C, owners, player=1)
        return set(range(G.vcount())) - W1
    else:
        W0 = rabin1_winning(G, E, C, owners, player=0)
        return set(range(G.vcount())) - W0
