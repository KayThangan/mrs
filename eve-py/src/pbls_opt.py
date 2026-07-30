r"""OPT-MaxSAT lasso search -- the exact procedure for the GR(1)--GR(1) setting.

Selected with `-o`, and the MRS default whenever both the player goals and
the queried specification are GR(1). Unlike the other two settings, this one
is hard for a reason that has nothing to do with LTL determinisation: the
native graph is polynomial, but the loop has to cover several recurrence
obligations at once, and Theorem 4 shows that minimising it is NP-complete
(MRS-D), FP^NP[log]-complete for the value problem.

The encoding is handed to RC2 (Ignatiev, Morgado & Marques-Silva 2018) as a
weighted MaxSAT instance optimising the lexicographic objective

    min (total_len, loop_len, prefix_len)

so that equal-length solutions are ordered first by loop length and then by
prefix length, giving a deterministic choice among optima. SCC pruning
restricts the encoding to components that can actually host an accepting
loop, and UNSAT cores are cached across bounds.

This backend is why the paper reports GR(1)--GR(1) rows as the ones where
MRS can be slower than plain extraction even when the returned witness is
much shorter: the optimisation problem itself is the harder object.
"""

# Incremental Optimize/MaxSAT lasso search with SCC pruning and UNSAT-core caching.
# Finds an exact shortest accepting lasso with lexicographic objective:
#   min(total_len, loop_len, prefix_len)
# under parity conjunction acceptance for all requested players.

from collections import defaultdict
import math

from igraph import Graph

from pbls import _precompute_heuristics, _h_loop, _bfs_from_init_dists

_HAS_MAXSAT = True
try:
    from pysat.formula import IDPool, WCNF
    from pysat.card import CardEnc
    from pysat.solvers import Glucose4
    from pysat.examples.rc2 import RC2
except Exception:
    _HAS_MAXSAT = False


def _reachable_set(G: Graph, init=0):
    r"""Vertices reachable from the initial state, with their distances."""
    dist = _bfs_from_init_dists(G, init=init)
    return {v for v in range(G.vcount()) if not math.isinf(dist[v])}, dist


def _is_nontrivial_scc(G: Graph, comp):
    r"""True when a component can host a non-empty loop."""
    if len(comp) > 1:
        return True
    v = comp[0]
    return G.are_adjacent(v, v)


def _accepting_scc_vertex_union(G: Graph, players, reachable):
    """
    Safe SCC pruning:
    keep only vertices in reachable, non-trivial SCCs that contain
    at least one even-priority vertex for each player.
    """
    keep = set()
    for comp in G.components(mode="STRONG"):
        comp_set = set(comp)
        if not (comp_set & reachable):
            continue
        if not _is_nontrivial_scc(G, comp):
            continue
        ok = True
        for pl in players:
            if not any((G.vs[v]["colour"][pl] % 2) == 0 for v in comp_set):
                ok = False
                break
        if ok:
            keep |= comp_set
    return keep


class _OptTotalEncoder:
    """
    Encode all loop lengths for a fixed total length with selector vars lambda_L.
    """

    def __init__(
        self,
        G: Graph,
        players,
        total_len,
        candidate_loops,
        feasible_roots,
        dist0,
        h_by_root,
        loop_vertex_whitelist,
    ):
        r"""Set up the encoder for one fixed *total* lasso length.

        All admissible splits of that total into prefix + loop are encoded at
        once, each guarded by its own selector variable lambda_L, so a single
        MaxSAT call chooses the best split instead of the caller looping over
        candidate loop lengths.
        """
        self.G = G
        self.players = players
        self.total = int(total_len)
        self.loops = sorted(int(L) for L in candidate_loops)
        self.N = G.vcount()

        self.feasible_roots = set(feasible_roots)
        self.dist0 = dist0
        self.h_by_root = h_by_root
        self.loop_vertex_whitelist = set(loop_vertex_whitelist)

        self.vpool = IDPool()

    def X(self, t, v):
        r"""Variable X(t, v): the run is at vertex `v` at time step `t`."""
        return self.vpool.id(f"x@{t}@{v}")

    def Lam(self, L):
        r"""Selector lambda_L: the chosen loop length is `L` (exactly one holds)."""
        return self.vpool.id(f"lam@{L}")

    def B(self, L, v):
        r"""Variable B(L, v): under loop length `L`, vertex `v` lies on the loop."""
        return self.vpool.id(f"b@{L}@{v}")

    def _build_hard(self):
        r"""Hard clauses: everything that must hold of a genuine lasso.

        Shared across all loop lengths: exactly one vertex occupied per step,
        the run starts at vertex 0, and consecutive steps follow an edge.

        Per candidate loop length L (all guarded by the selector lambda_L, so
        only the chosen split is constrained): the back-edge x_P = x_total with
        P = total - L; the definition of loop membership B(L, v); and acceptance.

        Two prunings are folded into the hard clauses rather than left to the
        solver. Root admissibility rejects a loop root that the prefix cannot
        reach within P steps or from which no accepting loop of length <= L can
        start (`h_by_root` is the admissible heuristic from `pbls`). SCC pruning
        confines loop vertices to components that can host an accepting loop at
        all -- any accepting loop is strongly connected, so this loses nothing.

        Acceptance uses the same negative parity encoding as `pbls._SatLasso`:
        forbid each odd priority from being the minimum recurring one.
        """
        hard = []
        total = self.total

        # State occupancy
        hard.extend(CardEnc.equals(
            lits=[self.X(0, v) for v in range(self.N)], bound=1, vpool=self.vpool
        ).clauses)
        hard.append([self.X(0, 0)])
        for t in range(1, total + 1):
            hard.extend(CardEnc.equals(
                lits=[self.X(t, v) for v in range(self.N)], bound=1, vpool=self.vpool
            ).clauses)

        # Transition relation
        succ = [set(self.G.successors(u)) for u in range(self.N)]
        for t in range(0, total):
            for u in range(self.N):
                if not succ[u]:
                    hard.append([-self.X(t, u)])
                    continue
                hard.append([-self.X(t, u)] + [self.X(t + 1, w) for w in succ[u]])

        # Exactly one loop length is selected. Every clause below that depends on
        # a particular L is guarded by -lam, so it constrains only the split the
        # solver actually picks; this is what lets one call optimise over all
        # splits of `total` instead of the caller looping over loop lengths.
        lam_lits = [self.Lam(L) for L in self.loops]
        hard.extend(CardEnc.equals(lits=lam_lits, bound=1, vpool=self.vpool).clauses)

        # Precompute colours by priority per player
        pr_to_vs_by_player = {}
        maxp_by_player = {}
        for pl in self.players:
            pr_to_vs = defaultdict(list)
            maxp = 0
            for v in range(self.N):
                p = self.G.vs[v]["colour"][pl]
                pr_to_vs[p].append(v)
                maxp = max(maxp, p)
            pr_to_vs_by_player[pl] = pr_to_vs
            maxp_by_player[pl] = maxp

        for L in self.loops:
            lam = self.Lam(L)
            P = total - L
            loop_times = range(P, total)

            # Root admissibility. The loop root x_P must be reachable from the
            # initial state within P steps, and some accepting loop of length at
            # most L must be able to start there (h_by_root is the admissible
            # lower bound from pbls). Both are necessary conditions, so ruling
            # out the rest cannot remove an optimum -- it only spares the solver
            # from rediscovering them.
            for v in range(self.N):
                root_ok = (
                    (v in self.feasible_roots)
                    and (self.dist0[v] <= P)
                    and (self.h_by_root[v] <= L)
                )
                if not root_ok:
                    hard.append([-lam, -self.X(P, v)])

            # Lasso back-edge: x_P == x_total (conditional on selected L)
            for v in range(self.N):
                hard.append([-lam, -self.X(P, v), self.X(total, v)])
                hard.append([-lam, -self.X(total, v), self.X(P, v)])

            # Loop-membership B(L,v) <-> OR_{t=P}^{total-1} X(t,v)
            for v in range(self.N):
                times = [self.X(t, v) for t in loop_times]
                b = self.B(L, v)
                hard.append([-b] + times)
                for lit in times:
                    hard.append([-lit, b])

            # SCC pruning. Any accepting loop is strongly connected, so it lies
            # inside a single SCC that already meets every player's acceptance
            # condition; vertices outside that union cannot occur on the loop.
            for v in range(self.N):
                if v not in self.loop_vertex_whitelist:
                    hard.append([-lam, -self.B(L, v)])

            # Acceptance: the minimum priority recurring on the loop must be even
            # for every player. Encoded negatively, as in pbls._SatLasso -- for
            # each odd q, visiting a q-vertex forces a vertex of some smaller
            # even priority onto the loop; with no such priority available,
            # q-vertices are excluded from the loop outright.
            for pl in self.players:
                pr_to_vs = pr_to_vs_by_player[pl]
                maxp = maxp_by_player[pl]
                for q in range(1, maxp + 1, 2):
                    Q = pr_to_vs.get(q, [])
                    if not Q:
                        continue
                    rhs_vs = []
                    for p in range(0, q, 2):
                        rhs_vs.extend(pr_to_vs.get(p, []))
                    if not rhs_vs:
                        for v in Q:
                            hard.append([-lam, -self.B(L, v)])
                    else:
                        rhs = [self.B(L, v) for v in rhs_vs]
                        for v in Q:
                            hard.append([-lam, -self.B(L, v)] + rhs)

        return hard

    def build_wcnf(self, hard_unsat_loops=None):
        r"""Assemble the weighted CNF for this total length.

        The hard clauses fix what a lasso is; the soft clauses carry the
        objective. For a fixed total, minimising the pair (loop_len, prefix_len)
        lexicographically is achieved by giving selector lambda_L the weight
        `big * L + P` with `big = total + 2`: since P < big, no accumulation of
        prefix cost can offset a single unit of loop length, so RC2 orders
        candidates by loop length first and by prefix length only to break ties.
        That makes the choice among equal-length optima deterministic.

        Loop lengths already known unsatisfiable from cached UNSAT cores are
        excluded outright instead of being re-derived.
        """
        hard_unsat_loops = set(hard_unsat_loops or [])
        wcnf = WCNF()
        hard = self._build_hard()
        for c in hard:
            wcnf.append(c)

        # Forbid loops known UNSAT by cached assumption cores.
        for L in sorted(hard_unsat_loops):
            if L in self.loops:
                wcnf.append([-self.Lam(L)])

        # Lexicographic objective for fixed total:
        # minimize (loop_len, prefix_len) where prefix_len = total-loop_len.
        big = self.total + 2
        for L in self.loops:
            if L in hard_unsat_loops:
                continue
            P = self.total - L
            weight = big * L + P
            wcnf.append([-self.Lam(L)], weight=weight)

        lam_by_l = {L: self.Lam(L) for L in self.loops}
        return wcnf, lam_by_l

    def decode_model(self, model_pos, chosen_L):
        r"""Read the lasso out of a satisfying assignment.

        Recovers the occupied vertex at each step, splits the run at P = total -
        chosen_L, and returns the standard backend result dict (`lasso`,
        `prefix_names`, `cycle_names`, `prefix_len`, `loop_len`, `used`).
        """
        total = self.total
        P = total - chosen_L

        idx_at_t = []
        for t in range(0, total + 1):
            sel = None
            for v in range(self.N):
                if self.X(t, v) in model_pos:
                    sel = v
                    break
            if sel is None:
                sel = 0
            idx_at_t.append(sel)

        prefix_ids = idx_at_t[: P + 1]
        cycle_ids = idx_at_t[P: total + 1]

        name = lambda k: self.G.vs[k]["name"]
        prefix_names = [name(v) for v in prefix_ids]
        cycle_names = [name(v) for v in cycle_ids]
        lasso = prefix_names[:-1] + cycle_names

        return {
            "lasso": lasso,
            "prefix_len": P + 1,
            "loop_len": chosen_L,
            "prefix_names": prefix_names,
            "cycle_names": cycle_names,
            "used": "OPT_MAXSAT",
        }


def opt_maxsat_min_lasso(G: Graph, players, max_total_len=None, prefer_maxsat=True):
    """
    Exact shortest-lasso search via incremental total-length sweep + per-total MaxSAT.
    Includes:
      - SCC-based loop pruning
      - UNSAT-core caching for loop-length selectors (assumption probes)
      - lexicographic objective min(total, loop, prefix)
    """
    if G.vcount() == 0:
        raise RuntimeError("OPT_MAXSAT received an empty graph.")

    if not (prefer_maxsat and _HAS_MAXSAT):
        raise RuntimeError(
            "OPT_MAXSAT requires python-sat with RC2 support. Install python-sat[pblib,aiger]."
        )

    reachable, dist0 = _reachable_set(G, init=0)
    if 0 not in reachable:
        raise RuntimeError("Initial state is not reachable in the input graph.")

    distances, evens = _precompute_heuristics(G, players)
    h_by_root = {r: _h_loop(distances, evens, r, players) for r in reachable}
    feasible_roots = [r for r in reachable if not math.isinf(h_by_root[r])]
    if not feasible_roots:
        raise RuntimeError("No accepting loop is reachable from the initial state for at least one player.")

    if max_total_len is None:
        max_total_len = max(1, G.vcount() * G.vcount())
    else:
        max_total_len = max(1, int(max_total_len))

    # Distance-ball restriction: a lasso with at most B edges only visits
    # states at BFS distance <= B from the initial state, so the encoding can
    # be built over that ball instead of the full graph. Vertex names are
    # preserved, and the initial state keeps index 0 because the kept vertex
    # list is sorted.
    if max_total_len < G.vcount():
        keep = sorted(v for v in reachable if dist0[v] <= max_total_len)
        if keep and keep[0] == 0 and len(keep) < G.vcount():
            H = G.induced_subgraph(keep)
            return opt_maxsat_min_lasso(
                H, players, max_total_len=max_total_len, prefer_maxsat=prefer_maxsat
            )

    loop_vertex_whitelist = _accepting_scc_vertex_union(G, players, reachable)
    if not loop_vertex_whitelist:
        raise RuntimeError("No reachable SCC can host an accepting loop for all requested players.")

    total_lb = min(int(dist0[r] + max(1, h_by_root[r])) for r in feasible_roots)
    total_lb = max(1, total_lb)
    if total_lb > max_total_len:
        raise RuntimeError(
            f"No accepting lasso within bound: lower bound {total_lb} exceeds max_total_len {max_total_len}."
        )

    # Cache UNSAT loop-length probes across totals.
    unsat_loop_cache = set()  # stores tuples (total, L)

    for total in range(total_lb, max_total_len + 1):
        candidate_loops = []
        for L in range(1, total + 1):
            P = total - L
            if any((dist0[r] <= P and h_by_root[r] <= L) for r in feasible_roots):
                candidate_loops.append(L)
        if not candidate_loops:
            continue

        enc = _OptTotalEncoder(
            G=G,
            players=players,
            total_len=total,
            candidate_loops=candidate_loops,
            feasible_roots=feasible_roots,
            dist0=dist0,
            h_by_root=h_by_root,
            loop_vertex_whitelist=loop_vertex_whitelist,
        )
        wcnf, lam_by_l = enc.build_wcnf()
        lit_to_l = {lit: L for L, lit in lam_by_l.items()}

        # Assumption probing with UNSAT-core caching removes provably impossible loop lengths.
        hard_unsat_loops = set()
        with Glucose4(bootstrap_with=wcnf.hard) as s:
            for L in candidate_loops:
                if (total, L) in unsat_loop_cache:
                    hard_unsat_loops.add(L)
                    continue
                lit = lam_by_l[L]
                sat = s.solve(assumptions=[lit])
                if sat:
                    continue
                core = s.get_core()
                if core is None:
                    core = [lit]
                if len(core) == 0:
                    # Hard UNSAT independent of assumptions.
                    hard_unsat_loops.update(candidate_loops)
                    for L2 in candidate_loops:
                        unsat_loop_cache.add((total, L2))
                    break
                for a in core:
                    mapped = lit_to_l.get(a)
                    if mapped is not None:
                        hard_unsat_loops.add(mapped)
                        unsat_loop_cache.add((total, mapped))

        if len(hard_unsat_loops) == len(candidate_loops):
            continue

        wcnf_opt, lam_by_l_opt = enc.build_wcnf(hard_unsat_loops=hard_unsat_loops)
        with RC2(wcnf_opt, adapt=True, exhaust=True, incr=True, minz=True) as rc2:
            model = rc2.compute()
            if model is None:
                continue
            model_pos = {l for l in model if l > 0}

        chosen = None
        for L, lit in lam_by_l_opt.items():
            if lit in model_pos and L not in hard_unsat_loops:
                if chosen is None or L < chosen:
                    chosen = L
        if chosen is None:
            continue

        return enc.decode_model(model_pos, chosen)

    raise RuntimeError(f"No accepting lasso found up to total length {max_total_len}.")
