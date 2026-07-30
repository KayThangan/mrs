r"""PBLS -- SAT-based bounded lasso search under conjunctive parity acceptance.

Selected with `-p`. The lasso length is bounded, the "does a lasso of length
<= k exist" question is encoded into CNF, and the bound is increased until
the encoding becomes satisfiable; the first satisfiable bound is the optimum.
Acceptance is a conjunction of parity conditions, one per player dimension of
`v["colour"]`, so this backend covers products whose acceptance is richer
than a single Buchi condition.

Admissible heuristics (`_precompute_heuristics`, `_h_loop`) supply lower
bounds on how far an accepting loop can still be from a given state, which
lets the search skip bounds that provably cannot be met before paying for a
SAT call.

The graph only needs `v["name"]` and `v["colour"]`; edge words are ignored,
since lasso length depends on topology alone.
"""

# Parity-BMC with Loop Search (SAT/MaxSAT + admissible pruning)
# Works on any igraph directed graph whose vertices carry:
#   - v["name"]   (int, as in your code)
#   - v["colour"] (dict: player_name -> int priority)
# And whose edges carry:
#   - e["word"]   (set of joint actions), not used by PBLS (we only need topology)

from igraph import Graph
from collections import defaultdict, deque
import math

# --- Optional SAT backend ---
_HAS_PYSAT = True
try:
    from pysat.formula import CNF, IDPool
    from pysat.card import CardEnc
    from pysat.solvers import Glucose4
except Exception:
    _HAS_PYSAT = False


def _even_palette(G: Graph, players):
    r"""Even (accepting) priorities occurring per player dimension."""
    even_by_player = {}
    for pl in players:
        evens = set()
        for v in G.vs:
            c = v["colour"][pl]
            if c % 2 == 0:
                evens.add(c)
        if not evens:
            evens = set()  # means impossible for that player if none is reachable
        even_by_player[pl] = sorted(evens)
    return even_by_player


def _targets_by_priority(G: Graph, players):
    """Map player -> priority value -> list of vertex ids with that priority"""
    tmap = {pl: defaultdict(list) for pl in players}
    for vid, v in enumerate(G.vs):
        for pl in players:
            tmap[pl][v["colour"][pl]].append(vid)
    return tmap


def _reverse_graph(G: Graph) -> Graph:
    r"""Edge-reversed copy, used for backward distance computations."""
    R = G.copy()
    # replace edges with reversed edges
    E = [(e.target, e.source) for e in G.es]
    R.delete_edges(None)
    if E:
        R.add_edges(E)
    return R


def _multi_source_bfs_dists(G_rev: Graph, sources):
    """
    Single BFS on reversed graph from all sources.
    Returns list 'dist' with min steps forward in original G to reach any source.
    """
    n = G_rev.vcount()
    dist = [math.inf] * n
    dq = deque()
    for s in sources:
        dist[s] = 0
        dq.append(s)
    while dq:
        u = dq.popleft()
        for v in G_rev.successors(u):  # in reversed graph; means predecessor in original
            if dist[v] > dist[u] + 1:
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist


def _precompute_heuristics(G: Graph, players):
    """
    For each player i and each even priority p, precompute δ_i(·, p)
    via multi-source BFS on the reversed graph.
    """
    G_rev = _reverse_graph(G)
    targets = _targets_by_priority(G, players)
    evens = _even_palette(G, players)

    # distances[player][even_p] = list of distances for all vertices
    distances = {pl: {} for pl in players}
    for pl in players:
        for p in evens[pl]:
            sources = targets[pl].get(p, [])
            if sources:
                distances[pl][p] = _multi_source_bfs_dists(G_rev, sources)
            else:
                # unreachable; mark as INF
                distances[pl][p] = [math.inf] * G.vcount()
    return distances, evens


def _h_loop(distances, evens, s, players):
    """
    h_loop(s) = max_i min_{p even} δ_i(s, p).
    If some player has no even target reachable, returns +inf.
    """
    bests = []
    for pl in players:
        if not evens[pl]:
            return math.inf
        mn = min(distances[pl][p][s] for p in evens[pl])
        bests.append(mn)
    return max(bests) if bests else 0


def _bfs_from_init_dists(G: Graph, init=0):
    """Shortest forward distances from init to all vertices."""
    n = G.vcount()
    dist = [math.inf] * n
    if n == 0 or init < 0 or init >= n:
        return dist

    dq = deque([init])
    dist[init] = 0
    while dq:
        u = dq.popleft()
        for v in G.successors(u):
            if math.isinf(dist[v]):
                dist[v] = dist[u] + 1
                dq.append(v)
    return dist


# ==========================
#   SAT ENCODER
# ==========================

class _SatLasso:
    """
    CNF for a path of length P and loop of length L s.t. x_P == x_{P+L},
    transitions observed, and parity-accepting loop for all players.
    """

    def __init__(self, G: Graph, players, P: int, L: int):
        r"""Fix the graph, the acceptance dimensions, and the prefix/loop lengths P and L."""
        self.G = G
        self.players = players
        self.P = P
        self.L = L
        self.N = G.vcount()

        self.vpool = IDPool()
        # Vars: X(t, v) for t in [0, P+L], v in V
        # Loop membership: Z(v) = OR_{t in [P, P+L-1]} X(t, v)

    def X(self, t, v):
        r"""Variable X(t, v): the run is at vertex `v` at time step `t`."""
        return self.vpool.id(f"x@{t}@{v}")

    def Z(self, v):
        r"""Variable Z(v): vertex `v` is visited somewhere on the loop."""
        return self.vpool.id(f"z@{v}")

    def build(self):
        r"""Emit the CNF asserting "a lasso with prefix P and loop L exists".

        Six blocks, numbered in the body: (1)-(2) the run occupies exactly one
        vertex per step and starts at vertex 0; (3) consecutive steps follow an
        edge; (4) the back-edge x_P = x_{P+L} closes the loop; (5) Z(v) is defined
        as "v occurs on the loop"; (6) acceptance.

        Acceptance is encoded negatively, which is the point worth reading twice:
        a parity condition holds iff the *minimum* priority recurring on the loop
        is even, so instead of asserting that directly the encoding forbids every
        odd priority q from being the minimum -- visiting some q-vertex implies
        visiting a vertex of some smaller even priority. When no smaller even
        priority exists, q-vertices are excluded from the loop outright.
        """
        cnf = CNF()

        T = self.P + self.L

        # (1) Initial position fixed at vertex 0 (your graphs start at 0)
        # Exactly-one at t=0
        cnf.extend(CardEnc.equals(
            lits=[self.X(0, v) for v in range(self.N)], bound=1, vpool=self.vpool
        ).clauses)
        cnf.append([self.X(0, 0)])  # x_0 = vertex 0

        # (2) Exactly-one position at each time-step
        for t in range(1, T + 1):
            cnf.extend(CardEnc.equals(
                lits=[self.X(t, v) for v in range(self.N)], bound=1, vpool=self.vpool
            ).clauses)

        # (3) Successor constraints for every step t -> t+1
        # If X(t,u) then X(t+1, v) must be one of u's successors
        succ = [set(self.G.successors(u)) for u in range(self.N)]
        for t in range(0, T):
            for u in range(self.N):
                if not succ[u]:
                    # dead-end: forbid X(t,u)
                    cnf.append([-self.X(t, u)])
                    continue
                allowed = [self.X(t + 1, v) for v in succ[u]]
                cnf.append([-self.X(t, u)] + allowed)

        # (4) Lasso back-edge: x_P == x_{P+L}
        for v in range(self.N):
            # (x_P = v) -> (x_{P+L} = v)
            cnf.append([-self.X(self.P, v), self.X(T, v)])
            # (x_{P+L} = v) -> (x_P = v)
            cnf.append([-self.X(T, v), self.X(self.P, v)])

        # (5) Define Z(v) <-> OR_{t=P}^{P+L-1} X(t, v)
        for v in range(self.N):
            loop_times = [self.X(t, v) for t in range(self.P, self.P + self.L)]
            # Z(v) -> at least one X
            cnf.append([-self.Z(v)] + loop_times)
            # Each X -> Z(v)
            for lit in loop_times:
                cnf.append([-lit, self.Z(v)])

        # (6) Parity acceptance per player:
        # "minimum visited priority on loop is even"
        # Encode by forbidding any odd q to be the minimum:
        # (∨ Z in priority q) -> (∨ Z in priority p for even p<q)
        for pl in self.players:
            # collect vertices by priority for this player
            pr_to_vs = defaultdict(list)
            maxp = 0
            for v in range(self.N):
                p = self.G.vs[v]["colour"][pl]
                pr_to_vs[p].append(v)
                maxp = max(maxp, p)
            # For each odd q with any vertex:
            for q in range(1, maxp + 1, 2):
                Q = pr_to_vs.get(q, [])
                if not Q:
                    continue
                left = [self.Z(v) for v in Q]
                # union of all earlier even priorities
                rhs_vs = []
                for p in range(0, q, 2):
                    rhs_vs.extend(pr_to_vs.get(p, []))
                # if there is no earlier even color reachable, formula must forbid visiting q
                if not rhs_vs:
                    # (∨ Z(Q)) -> False  ==  forbid any Z in Q
                    for v in Q:
                        cnf.append([-self.Z(v)])
                else:
                    right = [self.Z(v) for v in rhs_vs]
                    # (A1 ∨ ... ∨ Ak) -> (B1 ∨ ... ∨ Bm)
                    # encode as (¬Ai ∨ B1 ∨ ... ∨ Bm) for all i
                    bigR = right[:]  # shared RHS
                    for v in Q:
                        cnf.append([-self.Z(v)] + bigR)

        return cnf

    # def decode_model(self, model):
    #     """
    #     Recover the concrete lasso (sequence of vertex names) from a satisfying assignment.
    #     """
    #     T = self.P + self.L
    #     name_at_t = []
    #     for t in range(0, T + 1):
    #         v = None
    #         for u in range(self.N):
    #             if self.X(t, u) in model:
    #                 v = u
    #                 break
    #         if v is None:
    #             # defensive; shouldn't happen
    #             v = 0
    #         name_at_t.append(self.G.vs[v]["name"])
    #     # The lasso path we output = x_0 ... x_P, then one loop traversal x_P ... x_{P+L}
    #     # Return as a standard prefix+cycle list (without duplicating the meeting state).
    #     prefix = name_at_t[: self.P + 1]           # inclusive of x_P
    #     loop   = name_at_t[self.P : self.P + self.L + 1]  # includes x_P and x_{P+L}=x_P
    #     # Build a simple vertex-name list visiting prefix (except last) then loop
    #     lasso = prefix[:-1] + loop
    #     return lasso

    def decode_model(self, model):
        """
        Recover:
          - lasso: combined list [0..P, then one loop traversal]
          - prefix_names: names from x_0 .. x_P   (inclusive)
          - cycle_names: names for one loop x_P .. x_{P+L} (inclusive, last equals first)
        """
        T = self.P + self.L
        idx_at_t = []
        for t in range(0, T + 1):
            v = None
            for u in range(self.N):
                if self.X(t, u) in model:
                    v = u
                    break
            if v is None:
                v = 0
            idx_at_t.append(v)

        name = lambda k: self.G.vs[k]["name"]

        prefix_ids = idx_at_t[: self.P + 1]                 # includes x_P
        loop_ids   = idx_at_t[self.P : self.P + self.L + 1] # includes x_P and x_{P+L}=x_P

        prefix_names = [name(i) for i in prefix_ids]
        cycle_names  = [name(i) for i in loop_ids]

        # old implementation prints a single simple lasso (prefix[:-1] + cycle)
        lasso = prefix_names[:-1] + cycle_names

        return {
            "lasso": lasso,
            "prefix_names": prefix_names,
            "cycle_names": cycle_names
        }


# ==========================
#   PBLS FRONT-END
# ==========================

def pbls_min_lasso(G: Graph, players, max_total_len=None, prefer_sat=True):
    """
    Find minimal (prefix+loop) lasso that satisfies parity for all players.
    - players: list of player names (must match v["colour"] keys).
    - Returns: dict { "lasso": [vertex names], "prefix_len": P, "loop_len": L, "used": "SAT" }
    - Raises RuntimeError if no lasso found within bound or SAT backend is missing.
    """

    if G.vcount() == 0:
        raise RuntimeError("PBLS received an empty graph.")

    # Heuristic precomputation
    distances, evens = _precompute_heuristics(G, players)
    dist0 = _bfs_from_init_dists(G, init=0)
    reachable = [v for v in range(G.vcount()) if not math.isinf(dist0[v])]
    if not reachable:
        raise RuntimeError("Initial state is not reachable in the input graph.")

    # Precompute per-root admissible loop lower bounds.
    # A root r can host an accepting loop of length L only if h_loop(r) <= L.
    h_by_root = {r: _h_loop(distances, evens, r, players) for r in reachable}
    feasible_roots = [r for r in reachable if not math.isinf(h_by_root[r])]
    if not feasible_roots:
        raise RuntimeError("No accepting loop is reachable from the initial state for at least one player.")

    # If SAT backend not present, fail fast (no fallback)
    use_sat = prefer_sat and _HAS_PYSAT
    if not use_sat:
        raise RuntimeError(
            "PBLS requires a SAT backend. Install python-sat[pblib,aiger] to enable -p."
        )

    # Bound total length if not provided.
    # For generalized parity conjunctions, a shortest accepting loop may be non-simple.
    # A conservative complete bound is |V|^2 on total edge length.
    if max_total_len is None:
        max_total_len = max(1, G.vcount() * G.vcount())
    else:
        max_total_len = max(1, int(max_total_len))

    # Try lengths in increasing total length.
    # Safe global lower bound: best possible root-specific lower bound.
    L_lb = max(1, int(min(h_by_root[r] for r in feasible_roots)))

    if L_lb > max_total_len:
        raise RuntimeError(
            f"No accepting lasso within bound: loop lower bound {L_lb} exceeds max_total_len {max_total_len}."
        )

    if use_sat:
        with Glucose4() as _dry:  # quick sanity check we can construct a solver
            pass

    for total in range(L_lb, max_total_len + 1):
        # iterate over feasible loops first (shortest first)
        for L in range(L_lb, total + 1):
            P = total - L
            # Cheap admissible prune before SAT:
            # there must exist a root reachable within P edges and with h_loop(root) <= L.
            if not any((dist0[r] <= P and h_by_root[r] <= L) for r in feasible_roots):
                continue
            if use_sat:
                # SAT try
                enc = _SatLasso(G, players, P=P, L=L)
                cnf = enc.build()
                with Glucose4(bootstrap_with=cnf) as solver:
                    if solver.solve():
                        # model = set(l for l in solver.get_model() if l > 0)
                        # lasso = enc.decode_model(model)
                        # return {"lasso": lasso, "prefix_len": P, "loop_len": L, "used": "SAT"}
                        model = set(l for l in solver.get_model() if l > 0)
                        decoded = enc.decode_model(model)
                        return {
                            "lasso": decoded["lasso"],
                            "prefix_len": P+1,
                            "loop_len": L,
                            "prefix_names": decoded["prefix_names"],
                            "cycle_names": decoded["cycle_names"],
                            "used": "SAT"
                        }
    raise RuntimeError(f"No accepting lasso found up to total length {max_total_len}.")
