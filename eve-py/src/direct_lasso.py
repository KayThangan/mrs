# -*- coding: utf-8 -*-
r"""Exact shortest-lasso search on an explicit graph -- line 4 of Algorithm 1.

This is the search half of MRS for the two settings where acceptance can be
kept simple. Length is measured in edges, |u| + |v| for a lasso u v^w, which
is the convention fixed in the paper's "Lassos and acceptance" paragraph.

  `shortest_fair_lasso(G, visit_sets, avoid_states)`
      Shortest lasso whose *loop* meets every set in `visit_sets` and avoids
      every state in `avoid_states`. With a single visit set this is the
      shortest accepting Buchi lasso used for LTL--LTL, computable in
      polynomial time (Ehlers 2010). With several visit sets it is the
      fair-lasso search with obligation masks used for GR(1)--LTL: any
      accepting loop is strongly connected, so it lies inside one SCC of the
      allowed subgraph, and within an SCC the obligations are tracked as a
      bitmask during a BFS over (state, mask) pairs.

      Only the loop is constrained; the finite prefix may pass through avoid
      states, because acceptance only concerns what happens infinitely often.

  `shortest_parity_lasso(G, parity_dim)`
      The same search driven by one parity dimension, enumerating each even
      priority p as "visit p, avoid anything smaller".

The multi-obligation case is the one the paper notes is NP-hard for richer
fairness-style acceptance, which is why the searches here are kept to a
single Buchi condition or to a bounded enumeration over obligation masks
rather than a general generalised-Buchi emptiness call.

Practical shape of the search: an incumbent length bound is threaded through
(`max_total_len`), a greedy covering loop supplies an initial upper bound,
and roots are scanned in two passes (shallow then deep) because MRS witnesses
are typically short -- the shallow pass usually pins the optimum before any
root pays for a deep masked BFS. All of these prune; none of them changes the
optimum returned.
"""

from collections import deque
import math


def _ensure_names(G):
    r"""Give every vertex a name equal to its index, if not already named."""
    if G.vcount() == 0:
        return
    if "name" not in G.vs.attributes():
        G.vs["name"] = [v.index for v in G.vs]


def _adjacency(G):
    """Distinct-successor adjacency. Game products carry one parallel edge per
    joint action; path lengths only depend on distinct targets, so parallel
    edges are collapsed for the search."""
    out_sets = [set() for _ in range(G.vcount())]
    for e in G.es:
        out_sets[e.source].add(e.target)
    return [sorted(s) for s in out_sets]


def _bfs_prefix(G, init=0, allowed=None, out=None):
    r"""BFS distances and predecessors from the initial state."""
    n = G.vcount()
    dist = [math.inf] * n
    pred = [None] * n
    if n == 0 or init < 0 or init >= n:
        return dist, pred
    allowed = None if allowed is None else set(allowed)
    if allowed is not None and init not in allowed:
        return dist, pred

    if out is None:
        out = _adjacency(G)
    q = deque([init])
    dist[init] = 0
    while q:
        u = q.popleft()
        for v in out[u]:
            if (allowed is not None and v not in allowed) or not math.isinf(dist[v]):
                continue
            dist[v] = dist[u] + 1
            pred[v] = u
            q.append(v)
    return dist, pred


def _search_context(G):
    """Per-graph search context (distinct-successor adjacency, prefix BFS,
    SCC decompositions keyed by avoid set), cached on the graph: acceptance
    mode enumeration calls the search many times on the same product."""
    cache = None
    try:
        cache = G["__direct_lasso_cache"]
    except Exception:
        cache = None
    if not isinstance(cache, dict):
        cache = {}
        try:
            G["__direct_lasso_cache"] = cache
        except Exception:
            pass
    if "adj" not in cache:
        cache["adj"] = _adjacency(G)
    if "dist0" not in cache:
        cache["dist0"] = _bfs_prefix(G, init=0, out=cache["adj"])
    if "sccs" not in cache:
        cache["sccs"] = {}
    return cache


def _bfs_dists(out, sources, allowed):
    """BFS distances from a set of sources, restricted to `allowed` vertices."""
    n = len(out)
    dist = [math.inf] * n
    pred = [None] * n
    q = deque()
    for s in sources:
        if s in allowed and math.isinf(dist[s]):
            dist[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        for v in out[u]:
            if v not in allowed or not math.isinf(dist[v]):
                continue
            dist[v] = dist[u] + 1
            pred[v] = u
            q.append(v)
    return dist, pred


def _path_from_pred(pred, v):
    r"""Reconstruct a path from a predecessor array."""
    path = []
    while v is not None:
        path.append(v)
        v = pred[v]
    path.reverse()
    return path


def _hit_masks(G, visit_sets):
    r"""Per-vertex bitmask of which visit obligations it discharges.

    The masked BFS in `_mask_bfs_from_root` searches over (state, mask) pairs
    rather than plain states, which is how several recurrence obligations are
    covered by one loop.
    """
    masks = [0] * G.vcount()
    for bit, visit in enumerate(visit_sets):
        b = 1 << bit
        for v in set(visit):
            if 0 <= v < G.vcount():
                masks[v] |= b
    return masks


def _allowed_sccs(out, allowed):
    """Strongly connected components of the subgraph induced by `allowed`,
    keeping only components that can host a non-empty loop (size > 1, or a
    single vertex with a self-loop). Iterative Tarjan."""
    index = {}
    lowlink = {}
    on_stack = set()
    stack = []
    sccs = []
    counter = [0]

    for start in allowed:
        if start in index:
            continue
        work = [(start, iter([t for t in out[start] if t in allowed]))]
        index[start] = lowlink[start] = counter[0]
        counter[0] += 1
        stack.append(start)
        on_stack.add(start)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = lowlink[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter([t for t in out[w] if t in allowed])))
                    advanced = True
                    break
                elif w in on_stack:
                    if index[w] < lowlink[v]:
                        lowlink[v] = index[w]
            if advanced:
                continue
            work.pop()
            if work:
                u = work[-1][0]
                if lowlink[v] < lowlink[u]:
                    lowlink[u] = lowlink[v]
            if lowlink[v] == index[v]:
                comp = set()
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.add(w)
                    if w == v:
                        break
                if len(comp) > 1 or any(t == v for t in out[v]):
                    sccs.append(comp)
    return sccs


def _bfs_within(out, members, src):
    r"""BFS inside a component from one source."""
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        du = dist[u]
        for v in out[u]:
            if v in members and v not in dist:
                dist[v] = du + 1
                q.append(v)
    return dist


def _greedy_cover_loop_bound(out, members, bit_sets, root):
    """Length of some loop from `root` through at least one state of every set
    in `bit_sets`, staying inside `members`; None if the greedy chain fails.
    Used only as an upper bound for the exact search."""
    remaining = [s for s in bit_sets if root not in s]
    cur = root
    total = 0
    while remaining:
        dist = _bfs_within(out, members, cur)
        best_t = None
        best_d = None
        for s in remaining:
            for t in s:
                d = dist.get(t)
                if d is not None and (best_d is None or d < best_d):
                    best_d = d
                    best_t = t
        if best_t is None:
            return None
        total += best_d
        cur = best_t
        remaining = [s for s in remaining if best_t not in s]
    if cur == root and total == 0:
        back = None
        for s in out[root]:
            if s in members:
                d = _bfs_within(out, members, s).get(root)
                if d is not None and (back is None or 1 + d < back):
                    back = 1 + d
        return back
    d = _bfs_within(out, members, cur).get(root)
    if d is None:
        return None
    return total + max(1, d)


def _decode_result(G, prefix_vertices, cycle_vertices, used):
    r"""Package a prefix and a cycle as the standard lasso result dict.

    Keys `lasso`, `prefix_names`, `cycle_names`, `prefix_len`, `loop_len` and
    `used` are the shared contract of all lasso backends; `lasso_edge_length`
    reads the edge count |u| + |v| out of it.
    """
    _ensure_names(G)
    prefix_names = [G.vs[v]["name"] for v in prefix_vertices]
    cycle_names = [G.vs[v]["name"] for v in cycle_vertices]
    lasso = prefix_names + cycle_names[1:]
    return {
        "lasso": lasso,
        "prefix_names": prefix_names,
        "cycle_names": cycle_names,
        "prefix_len": len(prefix_names),
        "loop_len": max(0, len(cycle_names) - 1),
        "used": used,
    }


def _shortest_single_visit_lasso(G, visit, allowed, out, dist0, pred0, sccs, max_total_len=None):
    """
    Exact shortest lasso whose loop stays in `allowed` and passes through some
    vertex of `visit`. For each witness f in `visit`, one forward and one
    backward BFS inside f's SCC give dist(f, y) and dist(y, f); the loop
    through entry y costs dist(y, f) + dist(f, y), and the prefix may leave
    `allowed` since only the loop carries the acceptance obligations. The loop
    is strongly connected, so it lies inside a single SCC of the allowed
    subgraph, and the search can be confined to that component.
    """
    n = G.vcount()
    rin = [[] for _ in range(n)]
    for u in range(n):
        for v in out[u]:
            rin[v].append(u)

    scc_of = {}
    for comp in sccs:
        for v in comp:
            scc_of[v] = comp

    best = None
    best_score = None

    for f in sorted(visit, key=lambda v: dist0[v]):
        if f not in allowed or math.isinf(dist0[f]) or f not in scc_of:
            continue
        if best_score is not None and best_score[0] <= 1:
            break
        # Any lasso through f has total length >= dist0[f] + 1
        # (prefix to the loop entry plus a non-empty loop through f).
        bound = best_score[0] - 1 if best_score is not None else None
        if max_total_len is not None and (bound is None or max_total_len < bound):
            bound = int(max_total_len)
        if bound is not None and dist0[f] + 1 > bound:
            break
        members = scc_of[f]
        dist_f, pred_f = _bfs_dists(out, [f], members)        # dist(f -> y)
        rdist_f, rpred_f = _bfs_dists(rin, [f], members)      # dist(y -> f)

        for y in members:
            if math.isinf(dist0[y]) or math.isinf(dist_f[y]) or math.isinf(rdist_f[y]):
                continue
            loop_len = int(dist_f[y] + rdist_f[y])
            if loop_len == 0:
                # y == f: shortest non-empty cycle through f inside allowed.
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
                # y -> f (via reversed BFS preds), then f -> y.
                fwd = _path_from_pred(pred_f, y)              # f .. y
                to_f = list(reversed(_path_from_pred(rpred_f, y)))  # y .. f
                cycle = to_f + fwd[1:] if fwd else None
                if not cycle or cycle[0] != y or cycle[-1] != y:
                    continue
            total = int(dist0[y]) + loop_len
            if max_total_len is not None and total > int(max_total_len):
                continue
            score = (total, loop_len, int(dist0[y]))
            if best_score is None or score < best_score:
                best_score = score
                prefix_vertices = _path_from_pred(pred0, y)
                best = _decode_result(G, prefix_vertices, cycle, "DIRECT_FAIR")

    return best


def shortest_fair_lasso(G, visit_sets=None, avoid_states=None, max_total_len=None):
    """
    Compute a shortest lasso whose loop hits every set in visit_sets and whose
    loop avoids every state in avoid_states. Length is measured in edges.

    Note: `avoid_states` constrains the *loop* only. The finite prefix may pass
    through avoid states, since the acceptance obligations (states visited or
    avoided infinitely often) only concern the loop.
    """
    if G.vcount() == 0:
        return None

    visit_sets = [set(vs) for vs in (visit_sets or [])]
    avoid_states = set(avoid_states or set())
    if any(len(vs - avoid_states) == 0 for vs in visit_sets):
        return None

    allowed = set(range(G.vcount())) - avoid_states
    ctx = _search_context(G)
    out = ctx["adj"]
    # Prefix runs over the full graph; only the loop is restricted to allowed.
    dist0, pred0 = ctx["dist0"]
    roots = [v for v in allowed if not math.isinf(dist0[v])]
    if not roots:
        return None

    scc_key = frozenset(avoid_states)
    sccs = ctx["sccs"].get(scc_key)
    if sccs is None:
        sccs = _allowed_sccs(out, allowed)
        ctx["sccs"][scc_key] = sccs

    # Exact specialised search when at most one visit obligation exists.
    if len(visit_sets) <= 1:
        visit = set(visit_sets[0]) if visit_sets else set(roots)
        return _shortest_single_visit_lasso(
            G, visit, allowed, out, dist0, pred0, sccs, max_total_len=max_total_len
        )

    # Multi-obligation search. Any accepting loop is strongly connected, so it
    # lies inside a single SCC of the allowed subgraph; only SCCs meeting every
    # visit set can host one. Within an SCC, obligations that cover the whole
    # component are automatic and duplicates collapse to one bit; a greedy
    # covering loop supplies an upper bound that depth-limits the exact search.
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

        roots = sorted(
            (v for v in members if not math.isinf(dist0[v])), key=lambda v: dist0[v]
        )
        if not roots:
            continue

        full_mask = (1 << len(bit_sets)) - 1
        hit = _hit_masks(G, bit_sets)

        scc_bound = None if max_total_len is None else int(max_total_len)
        # The greedy covering loop is only worth its BFS chain when no
        # comparably tight bound is available already.
        if scc_bound is None or scc_bound > 2 * (len(bit_sets) + 1):
            ub = _greedy_cover_loop_bound(out, members, bit_sets, roots[0])
            if ub is not None:
                greedy_total = int(dist0[roots[0]]) + ub
                if scc_bound is None or greedy_total < scc_bound:
                    scc_bound = greedy_total

        # Two-phase root scan. MRS witnesses are typically short, so a shallow
        # pass over all roots usually pins the optimum before any root pays for
        # a deep mask-BFS; the deep pass then only runs where the incumbent
        # still leaves room beyond the shallow depth.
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
                    # Fully covered by the shallow pass.
                    continue

                found = _mask_bfs_from_root(
                    out, members, hit, full_mask, root, depth_cap
                )
                if found is None:
                    continue
                found_len, cycle_vertices = found
                prefix_vertices = _path_from_pred(pred0, root)
                score = (prefix_len + found_len, found_len, len(prefix_vertices))
                if best_score is None or score < best_score:
                    best_score = score
                    best = _decode_result(G, prefix_vertices, cycle_vertices, "DIRECT_FAIR")

    return best


def _mask_bfs_from_root(out, members, hit, full_mask, root, depth_cap):
    """Shortest non-empty loop from `root` back to `root` inside `members`
    covering all obligation bits, with loop length <= depth_cap (if given).
    Returns (loop_len, cycle_vertices) or None."""
    start_mask = hit[root]
    q = deque()
    parent = {}
    start_key = (root, start_mask)

    for nxt in out[root]:
        if nxt not in members:
            continue
        mask = start_mask | hit[nxt]
        if nxt == root and mask == full_mask:
            return 1, [root, root]
        key = (nxt, mask)
        if key == start_key:
            continue
        if key in parent:
            continue
        parent[key] = (start_key, nxt)
        q.append((nxt, mask, 1))

    found_key = None
    found_len = None
    found_return = False
    while q:
        u, mask, loop_len = q.popleft()
        if u == root and mask == full_mask:
            found_key = (u, mask)
            found_len = loop_len
            break
        if depth_cap is not None and loop_len + 1 > depth_cap:
            continue
        for nxt in out[u]:
            if nxt not in members:
                continue
            nmask = mask | hit[nxt]
            if nxt == root and nmask == full_mask:
                found_key = (u, mask)
                found_len = loop_len + 1
                found_return = True
                q.clear()
                break
            key = (nxt, nmask)
            if key == start_key:
                continue
            if key in parent:
                continue
            parent[key] = ((u, mask), nxt)
            q.append((nxt, nmask, loop_len + 1))

    if found_key is None:
        return None

    states_rev = []
    cur = found_key
    while cur != start_key:
        prev, state = parent[cur]
        states_rev.append(state)
        cur = prev
    cycle_vertices = [root] + list(reversed(states_rev))
    if found_return:
        cycle_vertices.append(root)
    if cycle_vertices[-1] != root:
        return None
    return found_len, cycle_vertices


def shortest_parity_lasso(G, parity_dim, max_total_len=None):
    """
    Compute a shortest lasso for one parity dimension, under the convention that
    the minimum recurrent priority is accepting iff it is even.
    """
    if G.vcount() == 0:
        return None
    if "colour" not in G.vs.attributes():
        return None

    priorities = set()
    for v in G.vs:
        try:
            priorities.add(int(v["colour"][parity_dim]))
        except Exception:
            pass
    best = None
    best_len = None

    for p in sorted(x for x in priorities if x % 2 == 0):
        visit = {v.index for v in G.vs if parity_dim in v["colour"] and int(v["colour"][parity_dim]) == p}
        avoid = {v.index for v in G.vs if parity_dim in v["colour"] and int(v["colour"][parity_dim]) < p}
        bound = max_total_len
        if best_len is not None and (bound is None or best_len - 1 < bound):
            bound = best_len - 1
        if bound is not None and bound < 1:
            break
        res = shortest_fair_lasso(G, [visit], avoid, max_total_len=bound)
        if res is None:
            continue
        res["used"] = "DIRECT_PARITY"
        cur_len = max(0, len(res["lasso"]) - 1)
        if best_len is None or cur_len < best_len:
            best_len = cur_len
            best = res

    return best
