# -*- coding: utf-8 -*-

import os
import sys
from igraph import Graph
from ltl2nbw import ltl2nbw
from utils import check_verbose_flag, alpha2wordset


def ltl2nbw_tight(ltl_fml, alphabets, use_small=False, words=None):
    tight = _ltl2nbw_tightener(ltl_fml, alphabets, use_small=use_small, words=words)
    if tight is not None:
        return tight

    nbw = ltl2nbw(ltl_fml, alphabets, words=words)
    if check_verbose_flag():
        print("[tight-nbw] fallback initial states:", nbw.vcount(), "edges:", nbw.ecount())
    tightened = tighten_nbw(nbw)
    if check_verbose_flag():
        print("[tight-nbw] fallback tightened states:", tightened.vcount(), "edges:", tightened.ecount())
    return tightened


def tighten_nbw(nbw):
    trimmed = _trim_unreachable(nbw)
    trimmed = _trim_nonaccepting(trimmed)
    merged = _merge_simulation_equiv(trimmed)
    # Cleanup after merging
    merged = _trim_unreachable(merged)
    merged = _trim_nonaccepting(merged)
    return merged


def _trim_unreachable(nbw):
    if nbw.vcount() == 0:
        return nbw
    init = _init_index(nbw)
    order = nbw.bfs(init)[0]
    reachable = set(order)
    if len(reachable) == nbw.vcount():
        return nbw
    to_delete = [v.index for v in nbw.vs if v.index not in reachable]
    nbw.delete_vertices(to_delete)
    return nbw


def _trim_nonaccepting(nbw):
    if nbw.vcount() == 0:
        return nbw
    init = _init_index(nbw)
    sccs = _strong_components(nbw)
    accepting_scc_vertices = set()
    for comp in sccs:
        if _is_accepting_scc(nbw, comp):
            accepting_scc_vertices.update(comp)

    if not accepting_scc_vertices:
        # Keep init to avoid breaking downstream lookups.
        to_delete = [v.index for v in nbw.vs if v.index != init]
        nbw.delete_vertices(to_delete)
        return nbw

    # python-igraph 1.0 removed Graph.reverse(); use reverse_edges() on a copy.
    try:
        rev = nbw.reverse()
    except AttributeError:
        rev = nbw.copy()
        rev.reverse_edges()
    coacc = set()
    for v in accepting_scc_vertices:
        coacc.update(rev.bfs(v)[0])

    coacc.add(init)
    if len(coacc) == nbw.vcount():
        return nbw
    to_delete = [v.index for v in nbw.vs if v.index not in coacc]
    nbw.delete_vertices(to_delete)
    return nbw


def _strong_components(nbw):
    try:
        return nbw.components(mode="STRONG")
    except AttributeError:
        return nbw.clusters(mode="STRONG")


def _is_accepting_scc(nbw, comp):
    has_accepting = any(nbw.vs[v]["accepting"] for v in comp)
    if not has_accepting:
        return False
    if len(comp) > 1:
        return True
    v = comp[0]
    return len(nbw.es.select(_source=v, _target=v)) > 0


def _merge_simulation_equiv(nbw):
    n = nbw.vcount()
    if n <= 1:
        return nbw

    post = _build_post(nbw)
    sim = [[True] * n for _ in range(n)]
    for p in range(n):
        for q in range(n):
            if nbw.vs[p]["accepting"] and not nbw.vs[q]["accepting"]:
                sim[p][q] = False

    changed = True
    while changed:
        changed = False
        for p in range(n):
            for q in range(n):
                if not sim[p][q]:
                    continue
                for word, p_targets in post[p].items():
                    q_targets = post[q].get(word)
                    if not q_targets:
                        sim[p][q] = False
                        changed = True
                        break
                    for p_t in p_targets:
                        if not any(sim[p_t][q_t] for q_t in q_targets):
                            sim[p][q] = False
                            changed = True
                            break
                    if not sim[p][q]:
                        break

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra = find(a)
        rb = find(b)
        if ra != rb:
            parent[rb] = ra

    for p in range(n):
        for q in range(p + 1, n):
            if sim[p][q] and sim[q][p]:
                union(p, q)

    classes = {}
    for v in range(n):
        r = find(v)
        classes.setdefault(r, []).append(v)

    if len(classes) == n:
        return nbw

    init = _init_index(nbw)
    new_index = {}
    for idx, rep in enumerate(sorted(classes.keys())):
        for v in classes[rep]:
            new_index[v] = idx

    new_nbw = Graph(directed=True)
    new_nbw.add_vertices(len(classes))

    for rep, members in classes.items():
        idx = new_index[rep]
        is_init = init in members
        label = "init" if is_init else nbw.vs[rep]["label"]
        accepting = any(nbw.vs[v]["accepting"] for v in members)
        new_nbw.vs[idx]["label"] = label
        new_nbw.vs[idx]["accepting"] = accepting

    edge_set = set()
    for e in nbw.es:
        src = new_index[e.source]
        tgt = new_index[e.target]
        word = frozenset(e["word"])
        key = (src, tgt, word)
        if key in edge_set:
            continue
        new_nbw.add_edge(src, tgt, word=set(word))
        edge_set.add(key)

    return new_nbw


def _build_post(nbw):
    post = [dict() for _ in range(nbw.vcount())]
    for e in nbw.es:
        word = frozenset(e["word"])
        targets = post[e.source].setdefault(word, set())
        targets.add(e.target)
    return post


def _init_index(nbw):
    try:
        return nbw.vs.find(label="init").index
    except (KeyError, ValueError):
        return 0


def _ltl2nbw_tightener(ltl_fml, alphabets, use_small=False, words=None):
    try:
        import spot
        import buddy
    except Exception:
        if check_verbose_flag():
            print("[tight-nbw] spot/buddy not available; falling back.")
        return None

    tightener_root = os.path.join(os.path.dirname(__file__), "..", "tightener_artifact", "Tightener_project")
    if tightener_root not in sys.path:
        sys.path.insert(0, tightener_root)
    try:
        from TightenerUtils.TightenerFunc import Tighten_TBA
        from InnerRepresentation.InternalUtils import create_spot
    except Exception as exc:
        if check_verbose_flag():
            print("[tight-nbw] Tightener import failed:", exc)
        return None

    try:
        base_aut = spot.translate(ltl_fml, "Buchi")
    except Exception as exc:
        if check_verbose_flag():
            print("[tight-nbw] Spot translation failed:", exc)
        return None

    if use_small:
        try:
            small_aut = base_aut.postprocess("BA", "small")
            small_aut = small_aut.postprocess("BA", "SBAcc")
            small_aut = spot.reduce_direct_sim_sba(small_aut)
            nbw = _spot_to_igraph_nbw(small_aut, alphabets, None, buddy, words=words)
            if check_verbose_flag():
                print("[tight-nbw] spot-small states:", nbw.vcount(), "edges:", nbw.ecount())
            return nbw
        except Exception as exc:
            if check_verbose_flag():
                print("[tight-nbw] spot-small failed, falling back to Tightener:", exc)

    inner_tight = Tighten_TBA(base_aut)
    tight_aut, init_states = create_spot(
        inner_tight,
        with_reduction_clemente=False,
        state_acceptance=False,
    )
    tight_aut.copy_ap_of(base_aut)

    tight_aut = _merge_initial_states_spot(tight_aut, init_states)
    tight_aut = tight_aut.postprocess("BA", "SBAcc")
    tight_aut = spot.reduce_direct_sim_sba(tight_aut)

    nbw = _spot_to_igraph_nbw(tight_aut, alphabets, None, buddy, words=words)
    if check_verbose_flag():
        print("[tight-nbw] tightener states:", nbw.vcount(), "edges:", nbw.ecount())
    return nbw


def _spot_to_igraph_nbw(aut, alphabets, init_states, buddy, words=None):
    wordset = alpha2wordset(alphabets) if words is None else set(words)

    # Register APs to get consistent BDD variables.
    ap_vars = {}
    for ap in alphabets:
        ap_vars[ap] = aut.register_ap(ap)

    word_bdds = {}
    for word in wordset:
        bdd = buddy.bddtrue
        for ap, idx in ap_vars.items():
            if ap in word:
                bdd = buddy.bdd_and(bdd, buddy.bdd_ithvar(idx))
            else:
                bdd = buddy.bdd_and(bdd, buddy.bdd_nithvar(idx))
        word_bdds[word] = bdd

    init_set = set(init_states) if init_states else {aut.get_init_state_number()}
    multi_init = len(init_set) > 1
    offset = 1 if multi_init else 0

    nbw = Graph(directed=True)
    nbw.add_vertices(aut.num_states() + offset)

    state_map = {s: s + offset for s in range(aut.num_states())}

    for s in range(aut.num_states()):
        idx = state_map[s]
        if (not multi_init) and (s in init_set):
            label = "init"
        else:
            label = str(s)
        nbw.vs[idx]["label"] = label
        nbw.vs[idx]["accepting"] = bool(aut.state_is_accepting(s))

    if multi_init:
        nbw.vs[0]["label"] = "init"
        nbw.vs[0]["accepting"] = False

    edge_keys = set()
    for s in range(aut.num_states()):
        for t in aut.out(s):
            cond = t.cond
            if cond == buddy.bddfalse:
                continue
            if cond == buddy.bddtrue:
                src = state_map[s]
                dst = state_map[t.dst]
                key = (src, dst, frozenset(["True"]))
                if key not in edge_keys:
                    nbw.add_edge(src, dst, word=set(["True"]))
                    edge_keys.add(key)
                continue

            for word, wbdd in word_bdds.items():
                if buddy.bdd_and(cond, wbdd) != buddy.bddfalse:
                    wset = set(word) if len(word) > 0 else set([""])
                    src = state_map[s]
                    dst = state_map[t.dst]
                    key = (src, dst, frozenset(wset))
                    if key in edge_keys:
                        continue
                    nbw.add_edge(src, dst, word=wset)
                    edge_keys.add(key)

    if multi_init:
        true_targets = set()
        for init_state in init_set:
            src = state_map[init_state]
            for e in nbw.es.select(_source=src):
                if e["word"] == set(["True"]):
                    true_targets.add(e.target)

        for tgt in true_targets:
            key = (0, tgt, frozenset(["True"]))
            if key in edge_keys:
                continue
            nbw.add_edge(0, tgt, word=set(["True"]))
            edge_keys.add(key)

        for word in wordset:
            wset = set(word) if len(word) > 0 else set([""])
            targets = set()
            for init_state in init_set:
                src = state_map[init_state]
                for e in nbw.es.select(_source=src):
                    if e["word"] == wset:
                        targets.add(e.target)
            for tgt in targets:
                if tgt in true_targets:
                    continue
                key = (0, tgt, frozenset(wset))
                if key in edge_keys:
                    continue
                nbw.add_edge(0, tgt, word=wset)
                edge_keys.add(key)

    return nbw


def _merge_initial_states_spot(aut, init_states):
    if not init_states or len(init_states) <= 1:
        return aut

    new_init = aut.new_state()
    for init_state in init_states:
        for t in aut.out(init_state):
            aut.new_edge(new_init, t.dst, t.cond, t.acc)

    aut.set_init_state(new_init)
    return aut
