# -*- coding: utf-8 -*-
r"""Brute-force minimal lasso -- the baseline referenced by `-b`.

BFS for the prefix, then bounded cycle enumeration at increasing loop length,
accepting the first cycle that satisfies the parity acceptance condition.
Complete only for the acceptance shapes it checks explicitly, and
exponential in the loop bound, so it exists to validate the exact backends on
small instances rather than to be run at scale.

The paper's "Baseline" column is a different object: the compact CRS
exhaustive exact enumerator over the same restricted graph. This module is
the cruder in-tree fallback used when the SAT backends are unavailable.
"""

from collections import deque
import math
from igraph import Graph


def _bfs_prefixes(g):
    """
    BFS from initial state 0 to get shortest prefix to every vertex.
    Returns:
        dist[v]: length of shortest path (in edges) from 0 to v
        pred[v]: predecessor of v on that shortest path (or None)
    """
    n = g.vcount()
    dist = [math.inf] * n
    pred = [None] * n

    q = deque()
    dist[0] = 0
    q.append(0)

    while q:
        u = q.popleft()
        for w in g.successors(u):
            if dist[w] == math.inf:
                dist[w] = dist[u] + 1
                pred[w] = u
                q.append(w)

    return dist, pred


def _reconstruct_path(pred, v):
    """
    Reconstruct a path from 0 to v using predecessor array.
    Returns a list of vertex indices [0, ..., v].
    """
    path = []
    while v is not None:
        path.append(v)
        v = pred[v]
    path.reverse()
    return path


def _cycle_satisfies_parity(g, cycle_indices, players):
    """
    Check parity acceptance on the cycle:

    For each player in `players`, take the minimum colour on the cycle.
    The cycle is valid iff all these minima are even.

    cycle_indices: list of vertex indices representing the cycle (typically
                   [v0, v1, ..., vk, v0]).
    """
    cycle_set = set(cycle_indices)

    for pl in players:
        min_col = None
        for v in cycle_set:
            colours = g.vs[v]['colour']
            if pl not in colours:
                # If this player has no colour dimension here, treat as vacuously OK
                continue
            c = colours[pl]
            if min_col is None or c < min_col:
                min_col = c

        # If there is a colour for this player, it must be even
        if min_col is not None and (min_col % 2 == 1):
            return False

    return True


def _find_cycle_of_length(g, root, cycle_len, players):
    """
    Find a SIMPLE cycle of exact edge-length `cycle_len` starting and ending at `root`.
    We do a DFS with depth bound and parity check.

    Returns:
        list of vertex indices [root, ..., root] if found, else None.
    """
    n = g.vcount()
    if cycle_len <= 0:
        return None

    path = [root]
    visited = set([root])
    result = [None]  # use list to allow mutation in nested scope

    def dfs(u, depth):
        r"""Depth-first search for a cycle of exactly the requested length."""
        if result[0] is not None:
            return

        if depth == cycle_len:
            # We have used 'cycle_len' edges; path length = depth + 1 vertices.
            # To be a cycle, we must be back at root.
            if u == root:
                if _cycle_satisfies_parity(g, path, players):
                    result[0] = list(path)
            return

        for w in g.successors(u):
            # We only allow returning to root at the last step
            if w == root and depth + 1 != cycle_len:
                continue

            # Simple cycle: no revisiting other nodes
            if w in visited and w != root:
                continue

            added = False
            if w not in visited:
                visited.add(w)
                added = True

            path.append(w)
            dfs(w, depth + 1)
            path.pop()

            if added:
                visited.remove(w)

            if result[0] is not None:
                return

    dfs(root, 0)
    return result[0]


def bruteforce_min_lasso(g, players, debug=False, max_total_len=None):
    """
    Brute-force minimal lasso search.

    - Outer loop: total lasso length L from 1..|E|
    - Inner loop: for each vertex 'root', compute shortest prefix length d(0, root)
                  using BFS pre-computed distances.
                  Let cycle_len = L - d(0, root).
                  If cycle_len > 0, search for a simple cycle of length cycle_len
                  starting/ending at 'root' that satisfies the parity condition.
    - As soon as we find any lasso for some L, we return it.
      This guarantees minimal total length.

    Args:
        g: igraph Graph (E_sigma witness graph).
        players: list of player names whose colours must be even on the cycle,
                 e.g., [p1, p2, ..., 'environment'].
        max_total_len: optional cap on total lasso length (prefix + loop).

    Returns:
        {
            "lasso": [v_name0, v_name1, ..., v_name_last],
            "prefix_names": [...],
            "cycle_names": [...],
            "prefix_len": int,
            "loop_len": int,
            "used": "BRUTE_FORCE"
        }
    """

    # Ensure every vertex has a 'name' attribute that is unique and stable
    for idx, v in enumerate(g.vs):
        if 'name' not in v.attributes():
            v['name'] = idx

    # 1) Precompute shortest prefixes with BFS
    dist, pred = _bfs_prefixes(g)
    n = g.vcount()
    ecount = g.ecount()

    if debug:
        print("[BF] vcount =", n, "ecount =", ecount)

    # 2) Search for minimal lasso by total length
    # Any accepting lasso can be taken with prefix <= |V|-1 and loop <= |V|,
    # so total <= 2*|V|. Use this as a safe default bound unless overridden.
    if max_total_len is None:
        max_total_len = max(1, 2 * n)
    else:
        max_total_len = max(1, int(max_total_len))

    best_solution = None

    for total_len in range(1, max_total_len + 1):
        if debug:
            print(f"[BF] Trying total lasso length L = {total_len}")

        found_at_this_L = False

        for root in range(n):
            # Skip unreachable vertices
            if dist[root] == math.inf:
                continue

            prefix_len = dist[root]
            cycle_len = total_len - prefix_len

            if cycle_len <= 0:
                continue

            # 3) Try to find a cycle of length 'cycle_len' rooted at 'root'
            cycle_indices = _find_cycle_of_length(g, root, cycle_len, players)
            if cycle_indices is None:
                continue

            # 4) Reconstruct shortest prefix path 0 -> root
            prefix_indices = _reconstruct_path(pred, root)

            # Convert to names
            prefix_names = [g.vs[i]['name'] for i in prefix_indices]
            cycle_names = [g.vs[i]['name'] for i in cycle_indices]

            # Build full lasso: prefix (ending at root) + cycle (excluding first root to avoid duplication)
            lasso_names = prefix_names + cycle_names[1:]

            best_solution = {
                "lasso": lasso_names,
                "prefix_names": prefix_names,
                "cycle_names": cycle_names,
                "prefix_len": len(prefix_names),
                "loop_len": len(cycle_names) - 1,  # number of edges in the loop
                "used": "BRUTE_FORCE"
            }

            if debug:
                print(f"[BF] Found lasso at total length {total_len}")
                print(f"[BF] PREFIX: {prefix_names}")
                print(f"[BF] CYCLE : {cycle_names}")
                print(f"[BF] LASSO : {lasso_names}")

            found_at_this_L = True
            break  # Stop over roots for this L

        if found_at_this_L:
            break  # Minimal L found; no need to increase total_len further

    if best_solution is None:
        raise RuntimeError("[BF] No lasso found by brute-force search (this should not happen if E_sigma is winning).")

    return best_solution
