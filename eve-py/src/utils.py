# -*- coding: utf-8 -*-
r"""Shared construction and search utilities for EVE and MRS.

Grouped by role:

  Products and acceptance
    `graph_product`, `build_streett_prod`, `Streett_emptyness` build the
    temporal equilibrium product H_W of the paper's "The MRS Problem"
    section: product states pair an arena state with the memory recording
    the objective automata, the GR(1) monitors and the punishment data.

  Winner sets
    `generate_set_W`, `get_l`, `fixed_or_enumerated_winner_sets` and
    `parse_forced_winner_set` supply the candidate payoff vectors W. MRS
    takes W as *input* (Definition 3), so the fixed-W path is the one used
    for the paper's 70 fixed-winner-set experiments; the enumerated path
    reproduces EVE's own policy of trying the largest coalition first.

  Punishing-secure restriction  (Definition 2, Algorithm 1 line 3)
    `compute_secure_edge_set_for_loser` decides the Sec_l condition and
    `build_GPar_L_from_intersections` builds hat{H}_W by intersecting the
    losers' punishing regions (vertices) with their secure edge sets.
    `build_GPar_L` is the pre-MRS behaviour, which restricts vertices only.

  Witness minimisation  (Algorithm 1 line 4)
    `compute_min_lasso` dispatches to the enabled exact backend and
    `lasso_edge_length` reports |u| + |v| in edges, the paper's length
    convention.

  Output
    `printSynthSigmaDetails_crs`, `save_lasso_to_file` and
    `write_strategy_certificate` emit the witness and the optional
    machine-readable certificate. Per the supplementary material the
    certificate carries the on-lasso actions plus available punishment data;
    correctness of the outcome rests on acceptance in hat{H}_W and the
    punishing-secure restriction, not on that payload.
"""

import itertools
import copy
from igraph import *
import json
import ast
import warnings


def jointGoal(modules):
    #    jointGoal=[]
    r"""Conjunction of all players' goal formulas."""
    for m in modules:
        #        jointGoal = jointGoal.append(list)
        print("player " + str(m[1]) + " goal is " + str(m[5]))
        for l in list(m[5])[0].split(" "):
            print(l)


def evalNBWedge(AP, word):
    r"""Decide whether an automaton edge label holds under a valuation word.

    Edge labels come from ltl2ba as boolean expressions over the alphabet;
    this is what turns them into the explicit-word encoding the products use.
    """
    for a in AP:
        if a[0] == '~':
            if a.strip('~') in word:
                return False
        else:
            if a not in word:
                return False
    return True


'''constructs the powerset of a set of alphabets'''


def alpha2wordset(alphabets):
    # Deduplicate first: parsed alphabet lists can repeat a proposition once
    # per occurrence in the formula, and enumerating combinations of the
    # duplicated list is exponentially larger than the actual word set.
    r"""Enumerate the explicit alphabet 2^|AP| as a set of letters.

    Callers that know which valuations can actually occur (the arena's
    reachable labels) pass those instead, which is why several builders take
    an optional `words` argument -- the full enumeration is exponential in
    the number of atomic propositions.
    """
    alphabets = sorted(set(alphabets))
    wordset = set()
    for n in range(len(alphabets) + 1):
        for subset in itertools.combinations(alphabets, n):
            wordset.add(subset)
    return wordset


def graph_product(GPar, DPW_prop, alphabets, cgsFlag):
    r"""Product of the equilibrium product graph with the query's parity automaton.

    Adds the query as one more acceptance dimension (named 'environment')
    alongside the players' dimensions, so a play of the result is accepted iff
    it realises the intended payoff vector *and* satisfies the query. This is
    the classical EVE route; the theta_W route in `crs` replaces it with a
    single Buchi condition.
    """
    DPW_product = Graph(directed=True)
    S = set()
    colour_dict = dict()

    '''add init state for CGS'''
    if cgsFlag:
        L_t = set(alphabets).intersection(GPar.vs[0]['val'])
        # print('>>', GPar.vs[0])
        if L_t == set([]):
            L_t = set([''])
        # print 'L_t', L_t

        q = DPW_prop.es.find(_source=0, word=L_t).target

        colour_dict = GPar.vs[0]['colour']
        colour_dict['environment'] = DPW_prop.vs[q]['colour']

        try:
            gpar_name0 = GPar.vs[0]["name"]
        except Exception:
            gpar_name0 = 0
        DPW_product.add_vertex(
            label=(0, q), colour=copy.copy(colour_dict), val=GPar.vs[0]["val"], gpar_name=gpar_name0
        )

        S.add(frozenset(['s' + str(0), 'q' + str(q)]))

        prevS = set()
        while prevS != S:
            prevS = copy.copy(S)
            for state in DPW_product.vs:
                for succ in GPar.vs[state['label'][0]].successors():
                    # print succ
                    L_t = set(alphabets).intersection(GPar.vs[succ.index]['val'])
                    if L_t == set([]):
                        L_t = set([''])
                    # print 'L_t', L_t
                    q = DPW_prop.es.find(_source=state['label'][1], word=L_t).target
                    # print q

                    colour_dict = GPar.vs[succ.index]['colour']
                    colour_dict['environment'] = DPW_prop.vs[q]['colour']

                    if not frozenset(['s' + str(succ.index), 'q' + str(q)]) in S:
                        try:
                            gpar_name = GPar.vs[succ.index]["name"]
                        except Exception:
                            gpar_name = succ.index
                        DPW_product.add_vertex(
                            label=(succ.index, q),
                            colour=copy.copy(colour_dict),
                            val=GPar.vs[succ.index]["val"],
                            gpar_name=gpar_name,
                        )
                        S.add(frozenset(['s' + str(succ.index), 'q' + str(q)]))
            # print S, prevS

        for v in DPW_product.vs:
            for e in GPar.es.select(_source=v['label'][0]):
                d = e['word']
                t = e.target
                # print GPar.vs[t]
                L_t = set(alphabets).intersection(GPar.vs[t]['val'])
                if L_t == set([]):
                    L_t = set([''])
                # print 'L_t', L_t
                r = DPW_prop.es.find(_source=v['label'][1], word=L_t).target
                # print v['label'][0], '--', d, '-->', t, '\t\tL(t)=', L_t
                # print v['label'][1], '--', L_t, '-->', r
                tr_idx = DPW_product.vs.find(label=(t, r)).index
                # print v.index, '====>', tr_idx
                '''check if there's already edge from sq_idx to tr_idx'''
                if tr_idx not in DPW_product.vs[v.index].successors():
                    DPW_product.add_edge(v.index, tr_idx, word=d)

    else:
        '''add init state for RMG'''
        colour_dict = GPar.vs[0]['colour']
        colour_dict['environment'] = DPW_prop.vs[0]['colour']

        try:
            gpar_name0 = GPar.vs[0]["name"]
        except Exception:
            gpar_name0 = 0
        DPW_product.add_vertex(
            label=(0, 0), colour=copy.copy(colour_dict), val=GPar.vs[0]["val"], gpar_name=gpar_name0
        )
        S.add(frozenset(['s' + str(0), 'q' + str(0)]))

        # for v in DPW_product.vs:
        #     print v

        prevS = set()
        while prevS != S:
            prevS = copy.copy(S)
            for state in DPW_product.vs:
                # print state
                for succ in GPar.vs[state['label'][0]].successors():
                    # print succ
                    L_t = set(alphabets).intersection(GPar.vs[succ.index]['val'])
                    if L_t == set([]):
                        L_t = set([''])
                    # print 'L_t', L_t
                    q = DPW_prop.es.find(_source=state['label'][1], word=L_t).target
                    # print '&&&&&&',q

                    colour_dict = GPar.vs[succ.index]['colour']
                    colour_dict['environment'] = DPW_prop.vs[q]['colour']

                    if not frozenset(['s' + str(succ.index), 'q' + str(q)]) in S:
                        try:
                            gpar_name = GPar.vs[succ.index]["name"]
                        except Exception:
                            gpar_name = succ.index
                        DPW_product.add_vertex(
                            label=(succ.index, q),
                            colour=copy.copy(colour_dict),
                            val=GPar.vs[succ.index]["val"],
                            gpar_name=gpar_name,
                        )
                        S.add(frozenset(['s' + str(succ.index), 'q' + str(q)]))
            # print S, prevS

        for v in DPW_product.vs:
            for e in GPar.es.select(_source=v['label'][0]):
                d = e['word']
                t = e.target
                # print GPar.vs[t]
                L_t = set(alphabets).intersection(GPar.vs[t]['val'])
                if L_t == set([]):
                    L_t = set([''])
                # print 'L_t', L_t
                r = DPW_prop.es.find(_source=v['label'][1], word=L_t).target
                # print v['label'][0], '--', d, '-->', t, '\t\tL(t)=', L_t
                # print v['label'][1], '--', L_t, '-->', r
                tr_idx = DPW_product.vs.find(label=(t, r)).index
                # print v.index,'====>',tr_idx
                '''check if there's already edge from sq_idx to tr_idx'''
                if tr_idx not in DPW_product.vs[v.index].successors():
                    DPW_product.add_edge(v.index, tr_idx, word=d)

    for v in DPW_product.vs():
        v['name'] = v.index

    # printGParDetails(DPW_product)

    return DPW_product


'''this function adds two MP players for E/A-Nash'''
'''for CGSs'''


def addMPPlayers_cgs(file_name, pf):
    r"""Write a CGS model augmented with two matching-pennies players.

    A legacy EVE encoding that reduces a query to non-emptiness by adding two
    players whose goals are the query or a coin (mis)match. The MRS pipeline
    does not use it; the theta_W construction in `crs` handles the query
    directly.
    """
    from generatepun import ensure_temp_dir
    ensure_temp_dir()
    with open("../temp/add_mp", "w") as f:
        f.write(" module matching_pennies_player_1 controls matching_pennies_player_1_var\n")
        f.write(
            "   init\n   :: true ~> matching_pennies_player_1_var' := true;\n   :: true ~> matching_pennies_player_1_var' := false;\n   update\n   :: true ~> matching_pennies_player_1_var' := true;\n   :: true ~> matching_pennies_player_1_var' := false;\n   goal\n")
        f.write("   :: (" + pf + ") or X (matching_pennies_player_1_var <-> matching_pennies_player_2_var);\n\n")

        f.write(" module matching_pennies_player_2 controls matching_pennies_player_2_var\n")
        f.write(
            "   init\n   :: true ~> matching_pennies_player_2_var' := true;\n   :: true ~> matching_pennies_player_2_var' := false;\n   update\n   :: true ~> matching_pennies_player_2_var' := true;\n   :: true ~> matching_pennies_player_2_var' := false;\n   goal\n")
        f.write("   :: (" + pf + ") or X !(matching_pennies_player_1_var <-> matching_pennies_player_2_var);\n\n")
        with open(file_name) as f_ori:
            f.write(f_ori.read())


'''for RMGs'''


def addMPPlayers_rmg(file_name, pf):
    r"""Write an RMG model augmented with two matching-pennies players.

    The RMG counterpart of `addMPPlayers_cgs`; see there. Not used by MRS.
    """
    from generatepun import ensure_temp_dir
    ensure_temp_dir()
    with open("../temp/add_mp", "w") as f:
        f.write(" module matching_pennies_player_1 controls matching_pennies_player_1_var\n")
        f.write(
            "   init\n   :: true ~> matching_pennies_player_1_var' := true;\n   :: true ~> matching_pennies_player_1_var' := false;\n   update\n   :: true ~> matching_pennies_player_1_var' := true;\n   :: true ~> matching_pennies_player_1_var' := false;\n   goal\n")
        f.write("   :: (" + pf + ") or (matching_pennies_player_1_var <-> matching_pennies_player_2_var);\n\n")

        f.write(" module matching_pennies_player_2 controls matching_pennies_player_2_var\n")
        f.write(
            "   init\n   :: true ~> matching_pennies_player_2_var' := true;\n   :: true ~> matching_pennies_player_2_var' := false;\n   update\n   :: true ~> matching_pennies_player_2_var' := true;\n   :: true ~> matching_pennies_player_2_var' := false;\n   goal\n")
        f.write("   :: (" + pf + ") or !(matching_pennies_player_1_var <-> matching_pennies_player_2_var);\n\n")
        with open(file_name) as f_ori:
            f.write(f_ori.read())


def printGParDetails(GPar):
    r"""Print vertices, colours and edges of a product graph (debugging)."""
    print("\n######## Vertex List ########")
    for v in GPar.vs():
        print(v)
    print("############################################################\n")

    print("\n######## Edge List ########")
    print(GPar.get_edgelist())
    print("############################################################\n")

    print("\n######## Edge labels ########")
    for e in GPar.es():
        print(e)
    print("############################################################\n")

    return True


def printSynthSigmaDetails(GPar):
    r"""Print the synthesised strategy profile's product graph."""
    print("\n\n######## Vertex List ########")
    for v in GPar.vs():
        # print(v)
        if v['val'] is None:
            v['val'] = []

        print("state:", v['label'], "| val:", list(v['val']))
        # try:
        #     print "state:", v['label'], "| val:", list(v['val'])
        # except TypeError:
        #     # print "state:", v['label'], "| val:", list([''])
        #     print "\n"

    print("############################################################\n")

    print("\n######## Edge List ########")
    print(GPar.get_edgelist())
    print("############################################################\n")

    # for e in GPar.es:
    #     del e['label']
    # try:
    #     del GPar.es['label']
    # except KeyError:
    #     pass
    # GPar.es['Action Profile'] = GPar.es['word']

    print("\n######## Transition Profile ########")
    for e in GPar.es():
        print(GPar.vs[e.source]['label'], " --(", list(e['word']), ")--> ", GPar.vs[e.target]['label'])
    print("############################################################\n")

    return True


def printArena(M, cgsFlag):
    r"""Print the parsed arena, states and transitions."""
    print("\n\n######## Arena Vertex List ########")
    for v in M.vs():
        print(v.index, v['label'])

    print("############################################################\n")

    print("\n######## Arena Transition Profile ########")

    if cgsFlag:
        for e in M.es():
            print(M.vs[e.source].index, " --(", (e['direction']), ")--> ", M.vs[e.target].index)
    else:
        for e in M.es():
            print(M.vs[e.source].index, " --(", (M.vs[e.target]['label'][1]), ")--> ", M.vs[e.target].index)

    print("############################################################\n")


def num2name(w, modules):
    r"""Map player indices to module names (used in all user-facing output)."""
    coal = []
    for i in w:
        coal.append(list((modules[i])[1])[0])
    return coal


def check_draw_flag():
    r"""Read the `-d` flag from its flag file."""
    with open("draw_flag", "r") as f:
        data = f.read()
        if data == "1":
            return True
        else:
            return False


def check_verbose_flag():
    r"""Read the `-v` flag from its flag file."""
    with open("verbose_flag", "r") as f:
        data = f.read()
        if data == "1":
            return True
        else:
            return False


def check_pbls_flag():
    r"""Read the `-p` (SAT lasso) flag from its flag file."""
    try:
        with open("pbls_flag", "r") as f:
            return f.read().strip() == "1"
    except FileNotFoundError:
        return False


def check_optmaxsat_flag():
    r"""Read the `-o` (OPT-MaxSAT lasso) flag from its flag file."""
    try:
        with open("optmaxsat_flag", "r") as f:
            return f.read().strip() == "1"
    except FileNotFoundError:
        return False


def check_bruteforce_flag():
    r"""Read the `-b` (brute-force lasso) flag from its flag file."""
    try:
        with open("bruteforce_flag", "r") as f:
            return f.read().strip() == "1"
    except FileNotFoundError:
        return False


def check_direct_lasso_flag():
    r"""Read the direct-lasso backend flag from its flag file."""
    try:
        with open("direct_lasso_flag", "r") as f:
            return f.read().strip() == "1"
    except FileNotFoundError:
        return False


def check_strategy_flag():
    """Enable constructive witness output (explicit on-lasso actions + punishment certificates)."""
    try:
        with open("strategy_flag", "r") as f:
            return f.read().strip() == "1"
    except FileNotFoundError:
        return False


def check_mrs_flag():
    """
    Minimal Rational Synthesis (MRS) "full claim" mode.

    In this repo we keep CLI flags as tiny files (see main.py), so this helper follows
    the existing convention.
    """
    try:
        with open("mrs_flag", "r") as f:
            return f.read().strip() == "1"
    except FileNotFoundError:
        return False


def parse_forced_winner_set(modules, raw=None):
    """
    Parse the optional fixed winner set used by the theory-facing MRS mode.

    Accepted forms:
      - indices: "0,2"
      - module names: "alice,bob"
      - empty/none/unset: no fixed winner set
      - all: every player
    """
    if raw is None:
        raw = ""
    raw = "" if raw is None else str(raw).strip()
    if raw == "" or raw.lower() in {"none", "unset", "-"}:
        return None
    if raw.lower() == "all":
        return tuple(range(len(modules)))

    name_to_idx = {}
    for idx, module in enumerate(modules):
        try:
            name = list(module[1])[0]
        except Exception:
            name = str(idx)
        name_to_idx[str(name)] = idx

    winners = []
    seen = set()
    tokens = [tok.strip() for tok in raw.replace(";", ",").split(",") if tok.strip()]
    for token in tokens:
        idx = None
        if token.isdigit() or (token.startswith("-") and token[1:].isdigit()):
            idx = int(token)
            if idx < 0 or idx >= len(modules):
                raise ValueError(f"Winner-set index {idx} is out of range for {len(modules)} players.")
        else:
            if token not in name_to_idx:
                valid = ", ".join(name_to_idx.keys())
                raise ValueError(f"Unknown winner-set player '{token}'. Valid names: {valid}")
            idx = name_to_idx[token]
        if idx in seen:
            raise ValueError(f"Duplicate winner-set player '{token}'.")
        seen.add(idx)
        winners.append(idx)
    return tuple(sorted(winners))


def fixed_or_enumerated_winner_sets(modules, descending=True, forced=None):
    r"""Return the winner sets to try, and the fixed one if there is one.

    MRS takes the winner set W as input (Definition 3), so `--winner-set`
    yields a single candidate -- this is the mode used for the paper's 70
    fixed-winner-set experiments. Without it the full lattice is enumerated
    largest-first, reproducing EVE's policy of trying a Pareto-optimal
    coalition first.
    """
    forced = None if forced is None else tuple(forced)
    if forced is not None:
        return [forced], forced
    W = generate_set_W(modules)
    if descending:
        W = list(reversed(W))
    return W, None


def compute_min_lasso(g, players, max_total_len=None):
    """
    Compute a shortest (prefix+loop) lasso in a *witness graph* `g` for the given
    parity dimensions `players`, using the enabled backend:

      - OPT-MaxSAT  (via `-o`)
      - PBLS (SAT)  (via `-p`)
      - BRUTE       (via `-b`, baseline; not complete for generalized parity)

    Returns:
      - dict result as returned by the backend, or None if no exact-backend flag is enabled.
    Raises:
      - RuntimeError / Exception from the backend if enabled but failed.
    """
    want_opt = False
    want_pbls = False
    want_brute = False
    try:
        want_opt = check_optmaxsat_flag()
        want_pbls = check_pbls_flag()
        want_brute = check_bruteforce_flag()
    except Exception:
        pass

    if not (want_opt or want_pbls or want_brute):
        return None

    # Preferred order: OPT -> PBLS -> BRUTE (with OPT falling back to PBLS even without -p).
    if want_opt:
        from pbls_opt import opt_maxsat_min_lasso
        try:
            return opt_maxsat_min_lasso(g, players, max_total_len=max_total_len, prefer_maxsat=True)
        except Exception:
            # fall back to PBLS below
            want_pbls = True

    if want_pbls:
        from pbls import pbls_min_lasso
        return pbls_min_lasso(g, players, max_total_len=max_total_len, prefer_sat=True)

    if want_brute:
        from bruteforce_lasso_bfs import bruteforce_min_lasso
        return bruteforce_min_lasso(g, players, max_total_len=max_total_len)

    return None


def lasso_edge_length(res):
    r"""Length of a lasso result in edges, i.e. |u| + |v| for u v^w.

    This is the paper's length convention ("Lassos and acceptance"), and the
    quantity minimised by MRS-Out and compared in the Lasso columns of the
    evaluation tables. A lasso stored as k+1 vertices has k edges.
    """
    try:
        lasso = res.get("lasso", None)
        if lasso is None:
            return None
        return max(0, len(lasso) - 1)
    except Exception:
        return None


def reduce_product_game_graph(g):
    """
    Reduce product game graph via safe bisimulation quotient.
    Preserves valuation, colour, and labeled transition structure.
    """
    if g.vcount() <= 1:
        return g

    # Trim unreachable vertices from initial state 0
    try:
        reachable = set(g.bfs(0)[0])
    except Exception:
        reachable = set(range(g.vcount()))
    if len(reachable) != g.vcount():
        to_delete = [v.index for v in g.vs if v.index not in reachable]
        g.delete_vertices(to_delete)

    if g.vcount() <= 1:
        return g

    def colour_key(v):
        r"""Hashable signature of a vertex's priority map, for the quotient partition."""
        try:
            colour = v["colour"]
        except KeyError:
            return None
        if colour is None:
            return None
        return tuple(sorted(colour.items()))

    # Initial partition by (val, colour)
    blocks = {}
    for v in g.vs:
        try:
            val = v["val"]
        except KeyError:
            val = None
        key = (val, colour_key(v))
        blocks.setdefault(key, []).append(v.index)

    partition = [set(blocks[k]) for k in blocks]

    # Refinement by labeled transition signatures
    changed = True
    while changed:
        changed = False
        new_partition = []
        block_of = {}
        for bi, b in enumerate(partition):
            for v in b:
                block_of[v] = bi

        for block in partition:
            sig_map = {}
            for v in block:
                trans = {}
                for e in g.es.select(_source=v):
                    w = frozenset(e["word"])
                    trans.setdefault(w, set()).add(block_of[e.target])
                sig = tuple(sorted((w, tuple(sorted(ts))) for w, ts in trans.items()))
                sig_map.setdefault(sig, set()).add(v)
            if len(sig_map) == 1:
                new_partition.append(block)
            else:
                changed = True
                new_partition.extend(sig_map.values())
        partition = new_partition

    if len(partition) == g.vcount():
        return g

    # Build reduced graph
    rep_for_block = [next(iter(b)) for b in partition]
    new_g = Graph(directed=True)
    new_g.add_vertices(len(partition))

    # copy vertex attributes from representative
    for i, rep in enumerate(rep_for_block):
        for attr in g.vs.attributes():
            new_g.vs[i][attr] = g.vs[rep][attr]

    edge_set = set()
    block_of = {}
    for bi, b in enumerate(partition):
        for v in b:
            block_of[v] = bi

    for e in g.es:
        src = block_of[e.source]
        tgt = block_of[e.target]
        word = frozenset(e["word"])
        key = (src, tgt, word)
        if key in edge_set:
            continue
        new_g.add_edge(src, tgt, word=set(word))
        edge_set.add(key)

    return new_g


def generate_set_W(modules):
    r"""Enumerate every candidate winner set (subset of players)."""
    W = []
    for n in range(len(modules) + 1):
        for subset in itertools.combinations(list(range(0, len(modules))), n):
            #            print subse t
            # W.add(subset)
            W.append(subset)
    return W


def generate_set_modules(modules):
    r"""Enumerate the corresponding subsets of module entries."""
    W = []
    for n in range(len(modules) + 1):
        for subset in itertools.combinations((modules), n):
            print(subset)
            # W.add(subset)
            W.append(subset)
    return W


def get_l(w, modules):
    r"""Losers of a winner set: N \ W, as player indices."""
    N = list(range(0, len(modules)))
    l = [item for item in N if item not in w]
    return l


def build_GPar_L(GPar, w, l, PUN_L):
    r"""Restrict the product to a set of states (pre-MRS behaviour).

    Keeps only vertices in the losers' punishing regions. Unlike
    `build_GPar_L_from_intersections` it does not apply the secure-edge
    condition of Definition 2, so it is enough to decide existence but not to
    guarantee that every accepted lasso of the result is equilibrium-valid.
    """
    GPar_L = copy.copy(GPar)
    to_del = []
    for v in GPar_L.vs:
        if v['name'] not in PUN_L:
            #                print 'VINDEX', v.index
            to_del.append(v.index)
    #                GPar_L[frozenset(l)].delete_vertices(v.index)
    GPar_L.delete_vertices(to_del)
    return GPar_L


def _mrs_controlled_vars(module_entry):
    r"""Variables controlled by one module, as a set of strings."""
    try:
        return set(str(x) for x in list(module_entry[2]))
    except Exception:
        return set()


def _mrs_intermediate_coalition_key(label):
    r"""Split an intermediate (deviation) vertex label into base state and
    coalition action.

    In the sequentialised game an intermediate vertex records the coalition's
    committed joint action before the deviator replies; the secure-edge test
    needs both halves to find the right vertex.
    """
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


def _mrs_word_set(word):
    """Normalise an edge 'word' (set/list/tuple) into a set of strings, dropping dummy ''."""
    if word is None:
        return set()
    try:
        items = list(word)
    except Exception:
        items = [word]
    out = set()
    for x in items:
        if x is None:
            continue
        sx = str(x)
        if sx == "":
            continue
        out.add(sx)
    return out


def _mrs_word_sort_key(word):
    r"""Deterministic ordering key for edge words (stable output)."""
    ws = _mrs_word_set(word)
    return (len(ws), tuple(sorted(ws)))


def _mrs_pick_edge_id(g, src_idx, dst_idx):
    """
    Pick a deterministic representative edge among (possibly) parallel edges src->dst,
    based on a stable key from the edge word.
    """
    try:
        candidates = g.es.select(_source=src_idx, _target=dst_idx)
    except Exception:
        candidates = []
    best_eid = None
    best_key = None
    for e in candidates:
        try:
            w = e["word"]
        except Exception:
            w = None
        key = (_mrs_word_sort_key(w), int(e.index))
        if best_key is None or key < best_key:
            best_key = key
            best_eid = int(e.index)
    return best_eid


def _mrs_base_state_from_vertex(v):
    """
    Recover the original GPar base-state identifier for a witness-graph vertex.
    For product graphs produced by graph_product(), prefer v['gpar_name'].
    """
    try:
        if "gpar_name" in v.attributes():
            return int(v["gpar_name"])
    except Exception:
        pass
    try:
        if "label" in v.attributes():
            lab = v["label"]
            if isinstance(lab, (tuple, list)) and len(lab) >= 1:
                return int(lab[0])
            if isinstance(lab, int):
                return int(lab)
    except Exception:
        pass
    try:
        return int(v["name"])
    except Exception:
        return None


def _mrs_jsonable(value):
    r"""Convert graph attribute values into JSON-serialisable form."""
    if isinstance(value, dict):
        return {str(k): _mrs_jsonable(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_mrs_jsonable(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_mrs_jsonable(v) for v in value]
    return value


def _mrs_freeze_state_key(value):
    r"""Hashable key for a product state label."""
    if isinstance(value, dict):
        return ("dict", tuple(sorted((str(k), _mrs_freeze_state_key(v)) for k, v in value.items())))
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted(_mrs_freeze_state_key(v) for v in value)))
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_mrs_freeze_state_key(v) for v in value))
    return value


def _mrs_goal_state_from_vertex(v, goal_name):
    r"""Extract one player's goal-automaton state from a vertex label."""
    try:
        if "gr1_state" not in v.attributes():
            return None
        gr1_state = v["gr1_state"]
    except Exception:
        return None
    if not isinstance(gr1_state, dict):
        return None
    if goal_name not in gr1_state:
        return None
    return copy.deepcopy(gr1_state[goal_name])


def _mrs_coalition_action_entry(coal_key, player_names, controlled_vars, loser_name):
    r"""Render one coalition action for the strategy certificate."""
    coal_set = set(str(x) for x in (coal_key or set()) if str(x) != "")
    per_player = {}
    for pl_name in player_names:
        if pl_name == loser_name:
            continue
        per_player[pl_name] = sorted(coal_set.intersection(set(controlled_vars.get(pl_name, []))))
    return {"coalition_true": sorted(coal_set), "per_player_true": per_player}


def _mrs_lookup_named_item(container, key):
    r"""Look up an item in an igraph-attribute container by name."""
    try:
        getter = getattr(container, "get", None)
        if callable(getter):
            value = getter(key, None)
            if value is not None:
                return value
    except Exception:
        pass
    try:
        return container[key]
    except Exception:
        return None


def compute_secure_edge_set_for_loser(GPar, TTPG_j, pun_states, pl_idx, modules):
    """
    Compute SECURE edges for a given loser (player index pl_idx):
    an edge e in GPar is SECURE for player j iff, fixing the coalition action
    of N\\{j} (the part of e["word"] controlled by the coalition), all possible
    replies of j lead to successors inside pun_states in the sequentialised game.

    Returns: set of GPar edge indices that are secure for the loser.
    """
    pun_states = set(pun_states) if pun_states is not None else set()
    coalition_vars = set()
    for k, m in enumerate(modules):
        if k == pl_idx:
            continue
        coalition_vars |= _mrs_controlled_vars(m)

    # Map (base_state_idx, coalition_action_key) -> intermediate vertex id in TTPG_j
    intermed_map = {}
    for v in TTPG_j.vs:
        try:
            if not v["itd"]:
                continue
        except KeyError:
            continue
        b_idx, coal_key = _mrs_intermediate_coalition_key(v["label"])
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
        # Project the edge's joint action onto the coalition N \ {j}: that part
        # is what the coalition commits to, and it identifies the intermediate
        # vertex of the sequentialised game at which j is about to reply.
        coal_key = frozenset(set(e["word"]).intersection(coalition_vars))
        u = intermed_map.get((s, coal_key))
        if u is None:
            continue
        # The edge is secure iff *every* reply available to j from that
        # intermediate vertex lands back in Pun_j. `all` over an empty successor
        # list would vacuously hold, so the non-empty check is load-bearing: a
        # vertex with no replies is not evidence that j stays punishable.
        succs = succ_lists[u]
        if succs and all(t in pun_states for t in succs):
            secure_edges.add(e.index)
    return secure_edges


def build_GPar_L_from_intersections(GPar, allowed_states, allowed_secure_edges=None):
    """
    Build GPar^{-L} by restricting:
      - vertices to allowed_states (GPar vertex indices / v["name"])
      - and optionally edges to allowed_secure_edges (GPar edge indices)

    IMPORTANT: edge filtering happens before vertex deletion so edge indices
    match the original GPar.
    """
    allowed_states = set(allowed_states) if allowed_states is not None else set()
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


'''
This function builds product of streett automata
'''


def build_streett_prod(GPar_L, w, modules):
    '''build streett automata from GPar_L'''
    s_Alpha = []
    max_colour = get_max_colour(GPar_L)
    #    print 'MAX',max_colour
    #     print('#####w######',w)
    for pl in w:
        Alpha = []
        for i in range(max_colour):
            j = 2 * i
            a = {}
            if i == 0:
                a['C' + str(i)] = []
            else:
                a['C' + str(i)] = copy.copy(list(Alpha[i - 1]['C' + str(i - 1)]))
            a['E' + str(i)] = []

            pl_name = list(modules[pl][1])[0]
            # print pl_name
            for v in GPar_L.vs.select(lambda vertex: vertex['colour'][pl_name] == j):
                a['C' + str(i)].append(v['name'])
            for v in GPar_L.vs.select(lambda vertex: vertex['colour'][pl_name] == j + 1):
                a['E' + str(i)].append(v['name'])
            a['C' + str(i)] = set(a['C' + str(i)])
            a['E' + str(i)] = set(a['E' + str(i)])
            Alpha.append(a)
        s_Alpha.append(Alpha)
    # print('>>>> s_ALPHA',s_Alpha)
    return s_Alpha


'''
This function check Street automaton emptiness
'''


def Streett_emptyness(GPar_L, s_Alpha, modules):
    r"""Emptiness of a Streett product: is there a play realising the payoff?

    Returns the accepting sub-structure together with the strategy-profile
    graph `*_sigma`. A non-empty result means the candidate winner set is
    realisable on the given (already restricted) graph; the returned sigma
    graph is what the lasso backends then search.
    """
    S = copy.copy(GPar_L)

    max_colour = get_max_colour(GPar_L)
    # Standard Streett emptiness fixpoint: decompose into non-trivial SCCs, drop
    # states that violate an acceptance pair, and repeat -- removing states can
    # break components apart, so a single pass is not enough. What survives is
    # the sub-structure that carries the accepted plays.
    while True:
        # Non-trivial components: a self-loop counts as one, as does any
        # component with more than one state. Trivial components cannot host a
        # loop and so cannot carry an infinite play.
        SCC = []
        for v in S.vs():
            if v in v.successors():
                SCC.append([v['name']])
        # clusters
        for c in S.components():
            if len(c) > 1:
                SCC.append([S.vs[v]['name'] for v in c])
        #            print SCC
        changed = False
        for c in SCC:
            #            print 'C',c
            del_flag = False
            #            for Alpha in s_Alpha:1
            for i in range(max_colour):
                e_to_del = []
                v_to_del = []
                #                for i,a in enumerate(Alpha):
                # A Streett pair (E, C) is satisfied by a component when the
                # component either avoids E entirely or meets C. A component
                # that meets E but not C violates the pair, so those E-states
                # are removed and the fixpoint iterates.
                for x, Alpha in enumerate(s_Alpha):
                    c_cap_E = Alpha[i]['E' + str(i)].intersection(set(c))
                    c_cap_C = Alpha[i]['C' + str(i)].intersection(set(c))
                    if c_cap_E and not c_cap_C:
                        #                        print '##',c_cap_E

                        '''need to also check if the edge exists in DSW S'''
                        if len(c_cap_E) == 1 and (
                                (name2idx(S, list(c_cap_E)[0]), name2idx(S, list(c_cap_E)[0])) in S.get_edgelist()):
                            #                        if len(c_cap_E):
                            #                            S.delete_edges((name2idx(S,list(c_cap_E)[0]),name2idx(S,list(c_cap_E)[0])))
                            e_to_del.append((name2idx(S, list(c_cap_E)[0]), name2idx(S, list(c_cap_E)[0])))
                        #                            break
                        else:
                            #                            S.delete_vertices(namelist2idxlist(S,list(c_cap_E)))
                            #                            print 'namelist2idxlist', namelist2idxlist(S,list(c_cap_E))
                            #                            v_to_del.append(namelist2idxlist(S,list(c_cap_E))[0])
                            v_to_del = v_to_del + namelist2idxlist(S, list(c_cap_E))
                        del_flag = True
                        changed = True
                #                        break
                if del_flag:
                    #                    print 'e_to_del',e_to_del
                    #                    print 'v_to_del',idxlist2namelist(S,v_to_del)
                    S.delete_edges(list(set(e_to_del)))
                    #                    try:
                    #                        S.delete_edges(list(set(e_to_del)))
                    #                    except ValueError:
                    #                        print 'e_to_del',e_to_del
                    #                        for v in S.vs():
                    #                            print v
                    #                        print S.get_edgelist()
                    #                     print('DEL', v_to_del)

                    '''
                    prevent initial state to be deleted, since if all other states are bad/deleted,
                    it does not have successors, will be deleted below anyway.
                    Need to check if this introduces false positive, e.g., "bad" init state with self-loop?
                    '''
                    if 0 in v_to_del:
                        v_to_del = list(filter(lambda x: x != 0, v_to_del))

                    S.delete_vertices(list(set(v_to_del)))
                    break
            if del_flag:
                break

        if not changed:
            break

    '''delete trivial SCC and non-SCC'''
    to_del = []
    to_del_sigma = []
    self_loop = []
    '''trivial'''
    for v in S.vs:
        if len(v.successors()) == 0:
            # print("NO SUCC", v)
            to_del.append(v.index)
            to_del_sigma.append(v.index)
        else:
            '''self-loop'''
            if v in v.successors():
                self_loop.append(v.index)

    '''non-SCC'''
    #    print 'SSSSSSLLLLLLL', self_loop
    for c in S.components():
        #        print c
        if len(c) == 1 and c[0] not in self_loop:
            to_del.append(c[0])

    '''return strategy profile \vec{sigma}'''
    S_cpy = copy.copy(S)

    # for s in S_cpy.vs:
    #     print('SCPY', s)

    S_cpy.delete_vertices(to_del_sigma)

    '''emptiness check'''
    S.delete_vertices(to_del)

    #    return S.simplify(multiple=True,loops=False)
    return S, S_cpy


def get_max_colour(GPar):
    r"""Largest priority occurring in the product graph."""
    vcolour_max = 0
    for v in GPar.vs:
        if max(v['colour'].values()) > vcolour_max:
            #            print 'asdas',max(v['colour'].values())
            vcolour_max = max(v['colour'].values())
    return vcolour_max


def idxlist2namelist(G, idxlist):
    r"""Map vertex indices to vertex names."""
    namelist = []
    for v in idxlist:
        namelist.append(G.vs[v]['name'])
    return namelist


def name2idx(G, name):
    r"""Map a vertex name to its index."""
    for v in G.vs.select(name=name):
        return v.index


def label2idx(G, label):
    r"""Map a vertex label to its index."""
    return G.vs.find(label=label).index


def namelist2idxlist(G, namelist):
    r"""Map vertex names to indices."""
    idxlist = []
    for name in namelist:
        idxlist.append(name2idx(G, name))
    return idxlist


def drawTTPG_kk(TTPG):
    r"""Draw a sequentialised deviation game (Kamada-Kawai layout)."""
    layout = TTPG.layout('kk')
    #    mc = get_max_prior(TTPG)+1
    #    r = 3*(float(TTPG.vcount())/mc)
    for v in TTPG.vs:
        v['color'] = hsv_to_rgb(float(v.index) / TTPG.vcount(), 1, 1)
        v['size'] = 20
        if v['itd']:
            v['shape'] = 'circle'
        else:
            v['shape'] = 'square'
    for e in TTPG.es:
        e['color'] = TTPG.vs[e.source]['color']
    TTPG.vs['label'] = [None for v in TTPG.vs]
    TTPG.vs[0]['label'] = 'S0'
    visual_style = {}
    visual_style['layout'] = layout
    visual_style['bbox'] = (1000, 1000)
    visual_style['margin'] = 40
    #    visual_style['vertex_label_dist']=2
    visual_style['autocurve'] = True
    visual_style['vertex_frame_width'] = 0
    plot(TTPG, **visual_style)


def replace_symbols(string):
    r"""Rewrite internal LTL syntax into the readable form used in output."""
    old = ['&&', '||', '[]', '<>']
    new = ['and', 'or', 'G', 'F']
    for i, j in enumerate(old):  ## replace symbols into 'normal' ones
        string = string.replace(j, new[i])
    return string


'''this function takes player's name and return player's index'''


def pl_name2index(pl_name, modules):
    r"""Map a module name back to its player index."""
    for i, dict_ in enumerate(modules):
        if pl_name in dict_[1]:
            # print(f"The index of {pl_name} is {i}")
            return i


'''This method synthesises a lasso witness. However, the lasso does not include punishment actions when applicable. 
Thus, in some lassos, there may seem to be a beneficial deviation by player i. 
However, such a deviation may be spurious because there exist punishment actions by the coalition -i 
that prevent the goal of i from being satisfied. Can we also extract these punishment actions? 
This is TODO...
'''
'''This method synthesises a lasso witness. However, the lasso does not include punishment actions when applicable. 
Thus, in some lassos, there may seem to be a beneficial deviation by player i. 
However, such a deviation may be spurious because there exist punishment actions by the coalition -i 
that prevent the goal of i from being satisfied. Can we also extract these punishment actions? 
This is TODO...
'''


def synth_lasso(g, s_Alpha, cgsFlag, pl_name=None, quiet=False):
    '''rectifying vertex label'''
    # if not graph_product_for_rgmFlag:
    #     for v in g.vs:
    #         v['label'] = v['name']

    # for v in g.vs:
    #     print('V:', v)

    # add environment in pl_name
    # if 'environment' not in pl_name:
    #     print('>>>', pl_name)
    #     pl_name.append('environment')

    shortest_lasso_length = float('inf')

    shortest_lasso = []
    shortest_prefix = []
    shortest_cycle = []

    '''check for each SCC in the witness graph/automaton'''
    for i in g.clusters():

        # get distance of scc i
        d = get_scc_dist(g, i)
        # print(f'CLUSTER: {i} distance is {d}')

        if d < shortest_lasso_length and g.subgraph(i).is_connected() and len(g.subgraph(i).get_edgelist()) > 0:
            prefix, cycle_path, lasso = subcyc(idxlist2namelist(g, i), s_Alpha, g, cgsFlag, d, shortest_lasso_length)
            if len(lasso) < shortest_lasso_length:
                shortest_lasso_length = len(lasso)
                shortest_lasso = lasso
                shortest_prefix = prefix
                shortest_cycle = cycle_path

        # if not graph_product_for_rgmFlag:
        # print("EE", idxlist2namelist(g,i))
        #     if subcyc(idxlist2namelist(g,i), s_Alpha, g, graph_product_for_rgmFlag):
        # break
        # else:
        # subcyc(i, s_Alpha, g, graph_product_for_rgmFlag)
        #     if subcyc(idxlist2namelist(g, i), s_Alpha, g, graph_product_for_rgmFlag):
        # break

    if not shortest_lasso:
        prefix, cycle_path, lasso = fallback_lasso(g)
        if lasso:
            shortest_lasso = lasso
            shortest_prefix = prefix
            shortest_cycle = cycle_path

    save_lasso_to_file(g, shortest_lasso)

    if not quiet:
        printSynthSigmaDetails_crs(g, shortest_lasso)
        print(f'PREFIX: {shortest_prefix}')
        print(f'CYCLE PATH: {shortest_cycle}')
        print(f'LASSO: {shortest_lasso}')


def fallback_lasso(g):
    """Fallback lasso extraction if the Streett-based search fails."""
    if g.vcount() == 0:
        return [], [], []

    try:
        init_idx = g.vs.find(name=0).index
    except Exception:
        init_idx = 0

    for comp in g.components(mode="STRONG"):
        if len(comp) == 1:
            v = comp[0]
            if g.are_connected(v, v):
                u_name = g.vs[v]["name"]
                prefix = g.get_shortest_paths(init_idx, to=v, mode=OUT, output="vpath")[0]
                prefix_names = [g.vs[x]["name"] for x in prefix]
                cycle = [u_name, u_name]
                lasso = prefix_names[:-1] + cycle
                return prefix_names, cycle, lasso
            continue

        sub = g.subgraph(comp)
        if sub.ecount() == 0:
            continue
        e = sub.es[0]
        u = sub.vs[e.source]["name"]
        v = sub.vs[e.target]["name"]

        path_idx = sub.get_shortest_paths(e.target, to=e.source, mode=OUT, output="vpath")[0]
        if not path_idx:
            continue
        path_names = [sub.vs[x]["name"] for x in path_idx]
        cycle = [u] + path_names

        try:
            prefix = g.get_shortest_paths(init_idx, to=g.vs.find(name=u).index, mode=OUT, output="vpath")[0]
            prefix_names = [g.vs[x]["name"] for x in prefix]
        except Exception:
            prefix_names = [u]

        lasso = prefix_names[:-1] + cycle
        return prefix_names, cycle, lasso

    return [], [], []


'''this method checks for a good subset of a given SCC'''


def subcyc(scc, s_Alpha, g, cgsFlag, d, shortest_lasso_length):
    r"""Search a strongly connected component for an accepting sub-cycle.

    Part of the legacy (non-optimising) witness extractor. It returns some
    accepting cycle, not a shortest one -- which is exactly the gap MRS
    closes; see `direct_lasso` and `pbls_opt` for the exact procedures.
    """
    scc_shortest_lasso = []
    scc_shortest_prefix = []
    scc_shortest_cycle = []

    '''iterate through each subset, starting from the smallest, producing (probably) the smallest lasso'''
    for n in range(1, len(scc) + 1):

        # print(f'shortest_lasso_length: {shortest_lasso_length}, n: {n}, d: {d}')
        if d + n >= shortest_lasso_length:
            return scc_shortest_prefix, scc_shortest_cycle, scc_shortest_lasso
        else:
            for subset in itertools.combinations((scc), n):
                # print('SUBSET:', subset)
                # if not graphprodFlag:
                subset = g.vs.select(name_in=subset)
                subset_labels = []
                for v in subset:
                    # print('>>', v)
                    subset_labels.append(v['label'])

                subg = g.subgraph(subset)

                '''if the subset is strong connected, then check it whether it is good wrt the Streett condition'''
                if g.subgraph(subset).is_connected() and len(subg.get_edgelist()) > 0:
                    prefix, cycle_path, lasso = check_good(subset, s_Alpha, g, subset_labels, cgsFlag)
                    if lasso and len(lasso) < shortest_lasso_length:
                        shortest_lasso_length = len(lasso)
                        scc_shortest_lasso = lasso
                        scc_shortest_prefix = prefix
                        scc_shortest_cycle = cycle_path

    '''return empty lists'''
    return scc_shortest_prefix, scc_shortest_cycle, scc_shortest_lasso

def brute_force_min_lasso(g):
    """
    Very simple baseline:
    - outer loop on total lasso length L = 1..|E(g).|
    - inner DFS enumerates all paths of length L starting from init
    - treat a suffix v_j..v_L with v_j == v_L as the cycle
    - check parity colours on the cycle
    - prefix = v_0..v_j, lasso = prefix[:-1] + cycle

    Returns (prefix_labels, cycle_labels, lasso_names).
    All lists are in terms of vertex 'name's.
    """
    if g.vcount() == 0:
        raise ValueError("Graph is empty, cannot search for a lasso.")

    # initial vertex is assumed to be index 0
    init_name = g.vs[0]["name"]

    # precompute adjacency by vertex name for speed / clarity
    succ_by_name = {}
    for v in g.vs:
        v_name = v["name"]
        succ_by_name[v_name] = [g.vs[s]["name"] for s in g.successors(v)]

    max_total_len = g.ecount()  # as requested

    best_prefix = None
    best_cycle = None
    best_lasso = None

    def cycle_parity_ok(cycle_names):
        """
        Check parity on the cycle:
        for every player/environment key k,
        min colour on the cycle must be even.
        """
        min_col = {}
        for name in cycle_names:
            v = g.vs.find(name=name)
            colours = v["colour"]
            for k, c in colours.items():
                if k not in min_col or c < min_col[k]:
                    min_col[k] = c
        # all minimal colours must be even
        for c in min_col.values():
            if c % 2 == 1:
                return False
        return True

    # Outer loop: total lasso length in edges
    for total_len in range(1, max_total_len + 1):
        found_for_this_L = False

        def dfs(path_names):
            r"""Depth-first enumeration of candidate cycles at a bounded length."""
            nonlocal best_prefix, best_cycle, best_lasso, found_for_this_L

            if found_for_this_L:
                return

            # path length in edges = len(path_names) - 1
            if len(path_names) - 1 > total_len:
                return

            current = path_names[-1]

            # If we have exactly total_len edges, try to close a lasso
            if len(path_names) - 1 == total_len:
                # last node must coincide with some earlier node to form a cycle
                last = path_names[-1]
                for j in range(len(path_names) - 1):
                    if path_names[j] == last:
                        # prefix = 0..j, cycle = j..end
                        prefix = path_names[:j + 1]
                        cycle = path_names[j:]
                        # Need at least one edge in the cycle (otherwise no loop)
                        if len(cycle) < 2:
                            continue
                        if cycle_parity_ok(cycle):
                            # Build lasso: prefix without repeated meet-state + cycle
                            lasso = prefix[:-1] + cycle
                            best_prefix = prefix
                            best_cycle = cycle
                            best_lasso = lasso
                            found_for_this_L = True
                            return
                return  # cannot form a valid lasso of this exact length

            # Still space left: extend path
            for succ in succ_by_name[current]:
                dfs(path_names + [succ])

        # start DFS from initial state
        dfs([init_name])

        if found_for_this_L:
            break

    if best_lasso is None:
        raise ValueError("No accepting lasso found by brute-force baseline.")

    # Convert prefix to labels (for printing consistency with synth_lasso)
    prefix_labels = []
    if best_prefix is not None:
        for name in best_prefix:
            v = g.vs.find(name=name)
            prefix_labels.append(v["label"])

    # For cycle we keep names; caller can strip last element if they want a simple cycle path
    return prefix_labels, best_cycle, best_lasso



def check_good(component, s_Alpha, g, subset_labels, cgsFlag):
    r"""Test whether a component satisfies the Streett acceptance condition.

    For every pair, either the component avoids the E-set or it meets the
    C-set; used to decide whether a component can carry an accepted play.
    """
    max_col = get_max_colour(g)

    # print("MAX COL", max_col)

    '''for each index of the Streett condition, check if it is good/satisfying'''
    for i in range(max_col):
        for a in s_Alpha:
            # print("COMP:", subset_labels)
            # print(a[i])
            c_cap_E = a[i]['E' + str(i)].intersection(set(subset_labels))
            c_cap_C = a[i]['C' + str(i)].intersection(set(subset_labels))

            '''if bad/unsatisfying then return false'''
            if c_cap_E and not c_cap_C:
                # print("BAD")
                # return False
                return [], [], []

    '''if the subset/component is strongly connected, then build the subgraph from it'''
    if g.subgraph(component).is_connected() and len(g.subgraph(component).get_edgelist()) > 0:
        prefix, cycle_path, lasso = build_subgraph(component, g, subset_labels, cgsFlag)
        return prefix, cycle_path, lasso
    else:
        return [], [], []


def build_subgraph(component, g, subset_labels, cgsFlag):
    # print(component)
    r"""Induced subgraph on a component, preserving labels, colours and words."""
    vertex_set = set(subset_labels)
    # print('VERTEX SET', vertex_set)
    # print(f'component: {component}')
    subg = g.subgraph(component)
    # plot(subg, target="subg.png")
    # build_cycle(subg,vertex_set)

    '''find a cycle within the subgraph'''
    cycle = subgraph_traversal(subg, vertex_set)
    # print("CYCLE:", cycle)

    '''build the path of the cycle in the subgraph'''
    cycle_path, cycle_edges = get_cycle_path(cycle, subg, g)

    # print("CYCLE PATH:", cycle_path)

    # for v in cycle_path:
    #     print(g.vs.select(label_eq=v)[0])

    # for v in g.vs:
    #     print(v)

    '''if the initial state is not part of the cycle, then we need to find the shortest prefix'''
    component_names = set()
    try:
        component_names = set(component["name"])
    except Exception:
        component_names = {v["name"] for v in component}
    if 0 not in component_names:
        prefix, pref_edges = find_prefix(g, cycle)
        # print("LASSO:", prefix, cycle_path)
        lasso = prefix[:-1] + cycle_path
    else:
        pref_edges = []
        lasso = cycle_path

    # print("LASSO:", lasso)

    '''the edges of the lasso path are composed from the cycle and the prefix edges'''
    included_edges = cycle_edges + pref_edges

    '''build a subgraph that includes only those edges inlcuded in the lasso'''
    lasso_graph_edges = g.subgraph_edges(included_edges, delete_vertices=False)
    plot(lasso_graph_edges, target="edges.png")

    # if not graphprodFlag:
    lasso_fig = g.vs.select(name_in=lasso)

    '''delete vertices that are not in the lasso'''
    lasso_graph = lasso_graph_edges.subgraph(lasso_fig)

    '''plot the lasso'''
    plot(lasso_graph, target="lasso.png")

    '''save lasso in a txt file'''
    with open('list_lasso.txt', 'w') as f:
        for v in lasso:
            f.write("%s\n" % v)

    return prefix, cycle_path, lasso


def get_cycle_path(cycle, subg, g):
    r"""Recover the concrete vertex sequence of a cycle inside a subgraph."""
    path = [cycle[0]]
    edges = []

    '''iterate through each pair of connected vertices, and get the edges connecting them'''
    for i in range(len(cycle)):

        '''if the pair of vertices are adjacent/neighbours, then only need 1 edge'''
        if subg.are_connected(subg.vs.select(name_eq=cycle[i])[0],
                              subg.vs.select(name_eq=cycle[(i + 1) % len(cycle)])[0]):
            path.append(cycle[(i + 1) % len(cycle)])
            edges.append(
                g.get_eid(g.vs.select(name_eq=cycle[i])[0], g.vs.select(name_eq=cycle[(i + 1) % len(cycle)])[0],
                          directed=True))
        else:
            '''else, they are not adjacent/neighbours, then get the set of edges connecting them'''
            spath = subg.get_shortest_paths(subg.vs.select(name_eq=cycle[i])[0],
                                            to=subg.vs.select(name_eq=cycle[(i + 1) % len(cycle)])[0], mode=OUT,
                                            output='vpath')[0]

            # Convert indices to names
            path_names = [subg.vs[i]["name"] for i in spath]

            path.extend(path_names[1:])

            for i in range(len(path_names) - 1):
                edges.append(g.get_eid(g.vs.select(name_eq=path_names[i])[0],
                                       g.vs.select(name_eq=path_names[(i + 1) % len(path_names)])[0], directed=True))

    return path, edges


'''this method traverses the given vertex set using DFS to find the cycle path'''


def subgraph_traversal(subg, vertex_set):
    r"""Walk a subgraph visiting a required vertex set, returning the path."""
    result = subg.dfs(0)
    cycle = []

    for v in result[0]:
        try:
            cycle.append(subg.vs[v]['name'])
        except KeyError:
            cycle.append(vertex_set[v].index)

    return cycle


'''this method find the shortest prefix connecting the initial state with the cycle in the lasso'''


def find_prefix(g, cycle):
    r"""Shortest path from the initial state to a cycle, i.e. the lasso's prefix."""
    paths = {}
    edges = []

    for v in cycle:
        v = g.vs.select(name_eq=v)[0].index
        paths[v] = g.get_shortest_paths(0, to=v, mode=OUT, output='vpath')

    # get the shortest path
    shortest_prefix = min(paths, key=lambda x: len(paths[x]))

    prefix_vertices = paths[shortest_prefix][0]
    prefix = [g.vs[v]['name'] for v in prefix_vertices]

    # print("PREFIX:", prefix)

    # get the edges
    for u, v in zip(prefix_vertices, prefix_vertices[1:]):
        edges.append(g.get_eid(u, v, directed=True))

    return prefix, edges


def lasso2dict(g):
    r"""Serialise a lasso as a dict for the WHY-NOT and explanation tools."""
    ldict = {}

    '''read list_lasso.txt file and turn it into a list'''
    with open('list_lasso.txt', 'r') as f:
        lasso = [int(line.strip()) for line in f]

    # for v in lasso:
    #     print(g.vs.select(name_eq=v)[0])

    for v, w in zip(lasso, lasso[1:]):
        #     print(v,w)

        '''from vertex id to name'''
        v_id = g.vs.find(name=v).index
        w_id = g.vs.find(name=w).index

        # print("ID:", v_id, w_id)

        # print(str(g.es.select(_source=v_id, _target=w_id)[0]['word']))

        transition = {str(g.es.select(_source=v_id, _target=w_id)[0]['word']): w}

        ldict[v] = transition

    # print(ldict)

    '''write into a txt file via json'''
    with open('dfa_lasso.txt', 'w') as f:
        json.dump(ldict, f)


def whynot():
    r"""Prompt the user whether to run the WHY-NOT explanation (interactive)."""
    try:
        usr_in = input("Ask WHY_NOT query (Y/N): ").upper()
    except EOFError:
        return False

    if usr_in == 'Y':
        print("Y")
        return True
    else:
        return False


def argue():
    r"""Prompt the user whether to run the dialogical explanation (interactive)."""
    try:
        usr_in = input("Investigate the new lasso (Y/N): ").upper()
    except EOFError:
        return False

    if usr_in == 'Y':
        print("Y")
        return True
    else:
        return False


# def dialog():
#     subprocess.call(["python", "arg/arg.py"])

def load_sigma_prime(filename):
    r"""Read a user-proposed strategy profile sigma' from file, for WHY-NOT."""
    with open(filename, 'r') as f:
        data = f.read()

    ldict = json.loads(data)

    # Check if '{}' is a key in the dictionary
    for key, val in ldict.items():
        if '{}' in val:
            # Add a new key 'set()' with the old key's value
            val['set()'] = val['{}']
            # Delete the old key
            del val['{}']

    return ldict


def get_winlose(GPar, strprof):
    # print(GPar)

    # act_sequence = []
    #
    # for v in GPar.vs():
    #     print(v)
    # # print(GPar.vs[0])
    #
    # for e in GPar.es():
    #     print(e)
    # ac_prof = []

    # for qstate in strprof:
    #     for act in strprof[qstate]:
    #         print(act)
    #         act_sequence.append(ast.literal_eval(act))
    #
    # print(act_sequence)
    #
    # visited_vert = [0]
    # cur_vert = 0
    #
    # for act in act_sequence:
    #     edges = GPar.es.select(_source=cur_vert, word=act)
    #     if not edges:
    #         break
    #     cur_vert = edges[0].target
    #     visited_vert.append(cur_vert)
    #
    # print(visited_vert)

    # sub_gpar = GPar.subgraph(visited_vert)

    r"""Determine which players win under a given strategy profile.

    Replays the profile on the product and reads the priorities occurring
    infinitely often, which yields the profile's payoff vector.
    """
    sub_gpar = product_automata(GPar, strprof)

    # for v in sub_gpar.vs:
    # v['name'] = v.index
    # print(v)
    # print(sub_gpar)

    '''get the SCC'''
    components = sub_gpar.clusters(mode='strong')

    # Get the size of the largest SCC
    max_size = max(len(component) for component in components)

    # print("MAX: ", max_size)

    # Get all SCCs of maximum size
    max_sccs = [component for component in components if len(component) == max_size]

    # print(max_sccs)

    non_trivial_components = [component for component in max_sccs if
                              len(component) > 1 or component[0] in sub_gpar.neighbors(component[0])]

    # print('non_trivial_components', non_trivial_components)

    cycle_sub_gpar = sub_gpar.subgraph(non_trivial_components[0])

    # for v in cycle_sub_gpar.vs():
    #     print('cycle_sub_gpar', v)
    # for c in max_sccs:
    #     print(c[0])
    #     # print(sub_gpar.neighbors(c[0]))
    #     if c[0] in sub_gpar.neighbors(c[0]):
    #         print(c)

    # print(non_trivial_components)

    # for v in sub_gpar.vs():
    #     print(v)
    #
    # for e in sub_gpar.es():
    #     print(e)

    losing_players = []

    '''check min colours'''
    min_values = {}

    for v in cycle_sub_gpar.vs:
        colours = v['colour']
        for key in colours:
            # print(key)
            if key not in min_values or colours[key] < min_values[key]:
                min_values[key] = colours[key]

    for key, value in min_values.items():
        print(f"The minimum value for {key} is {value}")
        if value % 2 == 0:
            # print(f"{key} wins")
            pass
        else:
            losing_players.append(key)

    # print(losing_players)

    return losing_players, sub_gpar


def product_automata(GPar, strprof):
    r"""Product of the arena with a proposed strategy profile (WHY-NOT replay)."""
    product_graph = Graph(directed=True)

    # Create a mapping of vertex pairs to vertex indices in the product graph
    vertex_map = {}

    for vertex1 in GPar.vs:
        for vertex2 in strprof:
            # print(vertex1,vertex2)

            new_vertex = product_graph.add_vertex(label=(vertex1['name'], int(vertex2)), name=vertex1['name'],
                                                  colour=vertex1['colour'], val=vertex1['val'])
            # print(new_vertex)
            vertex_map[(vertex1['name'], int(vertex2))] = new_vertex.index

    # print(product_graph)
    # for v in product_graph.vs:
    #     print(v)
    #
    # print(vertex_map)

    for vertex2 in strprof:
        for act in strprof[vertex2]:
            # print(act, strprof[vertex2][act], type(act))
            for edge in GPar.es:
                # print(">>>>", ast.literal_eval(act), edge['word'])
                if ast.literal_eval(act) == edge['word']:
                    # print("SAMA")
                    source = vertex_map[(edge.source, int(vertex2))]
                    target = vertex_map[(edge.target, int(strprof[vertex2][act]))]
                    product_graph.add_edge(source, target, word=edge['word'])

    # print(product_graph)
    # for v in product_graph.vs:
    #     print("V", v)

    '''remove unreachable vertices'''
    # Perform a BFS from the initial state (vertex 0)
    reachable_vertices = product_graph.bfs(0)[0]

    # Find the unreachable vertices
    unreachable_vertices = [v.index for v in product_graph.vs if v.index not in reachable_vertices]

    # Delete the unreachable vertices
    product_graph.delete_vertices(unreachable_vertices)

    # print(product_graph)
    # for v in product_graph.vs:
    #     print(v)

    return product_graph


'this function gets the set of controlled variables for a given agent name'


def get_con_vars(pl_name, modules):
    r"""Variables controlled by a named player."""
    for d in modules:
        if pl_name in d.get(1, {}):
            # print(f'd {d}')
            return d.get(2)


def find_prefix_ynot(g, cycle):
    r"""Prefix search variant used by the WHY-NOT replay."""
    paths = {}
    edges = []

    for v in cycle:
        v = g.vs.select(name_eq=v)[0].index
        paths[v] = g.get_shortest_paths(0, to=v, mode=OUT, output='vpath')[0]

    # get the shortest path
    # print(f"PATHS: {paths}")
    shortest_prefix = min(paths, key=lambda x: len(paths[x]))

    prefix = paths[shortest_prefix]

    prefix = [g.vs[v]['name'] for v in prefix]

    # print("PREFIX:", prefix)

    # get the edges
    for i in range(len(prefix) - 1):
        edges.append(g.get_eid(g.vs.select(name_eq=prefix[i])[0],
                               g.vs.select(name_eq=prefix[(i + 1) % len(prefix)])[0], directed=True))

    return prefix, edges


def short_cyc(g, v):
    r"""Shortest cycle through a given vertex."""
    l = g.vcount()
    spath = []

    for n in g.successors(v):
        # print(f'N: {n}')
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            path = g.get_shortest_paths(n, to=v, output='vpath')
            if len(path[0]) < l:
                l = len(path[0])
                spath = path

    # print(spath)

    return spath


def get_scc_dist(g, c):
    r"""Distance from the initial state to a strongly connected component."""
    d = g.vcount()
    for v in c:
        # print(v, g.get_shortest_paths(0, to=v))
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            path = g.get_shortest_paths(0, to=v)
        if len(path[0]) < d:
            d = len(path[0])

    return d


def printSynthSigmaDetails_crs(g, lasso, lasso_display=None, length_lasso=None):
    r"""Print the witness lasso: prefix, loop, and the joint action on each edge.

    This is the human-readable form of the ultimately periodic outcome
    pi = u v^w that MRS returns.
    """
    print("\n######## Vertex List ########\n")
    vertex_seq = lasso_display if lasso_display is not None else lasso
    for v in vertex_seq:

        vertex = g.vs.find(name=v)

        if vertex['val'] is None:
            vertex['val'] = []
        # Write the output to the file
        print(f"state: {g.vs[vertex.index]['name']} | val: {list(g.vs[vertex.index]['val'])}")

    print("############################################################\n")

    print("\n######## Transition Profile ########\n")
    for pair in zip(lasso[:], lasso[1:]):
        # Write the output to the file

        source_vertex = g.vs.find(name=pair[0])
        target_vertex = g.vs.find(name=pair[1])
        edge_id = _mrs_pick_edge_id(g, source_vertex.index, target_vertex.index)
        # if g.vs[e.source]['name'] in lasso and g.vs[e.target]['name'] in lasso:
        word = []
        if edge_id is not None:
            try:
                word = sorted(_mrs_word_set(g.es[edge_id]["word"]))
            except Exception:
                word = []
        print(
            f"{g.vs[source_vertex.index]['name']}  --( {word} )-->  {g.vs[target_vertex.index]['name']}")
    print("############################################################\n")

    display = lasso_display if lasso_display is not None else lasso
    print(f"LASSO: {display}")
    # Reported lengths are those of the concrete product lasso (the object the
    # optimisation minimises), even when an abstracted display is shown.
    measured = length_lasso if length_lasso is not None else lasso
    lasso_len = len(measured)
    edge_len = (len(measured) - 1) if len(measured) > 0 else 0
    # print(f"LASSO LENGTH (states): {lasso_len}")
    print(f"LASSO LENGTH (edges): {edge_len}")

    return True


def save_lasso_to_file(g, lasso, lasso_display=None):
    # Open the file in write mode
    r"""Persist the witness lasso for the explanation and plotting tools."""
    with open('arg/eve.txt', 'w') as f:
        f.write("\n\n######## Vertex List ########\n")
        vertex_seq = lasso_display if lasso_display is not None else lasso
        for v in vertex_seq:

            vertex = g.vs.find(name=v)

            if vertex['val'] is None:
                vertex['val'] = []
            # Write the output to the file
            f.write(f"state: {g.vs[vertex.index]['name']} | val: {list(g.vs[vertex.index]['val'])}\n")

        f.write("############################################################\n")

        f.write("\n######## Transition Profile ########\n")
        for pair in zip(lasso[:], lasso[1:]):
            # Write the output to the file

            source_vertex = g.vs.find(name=pair[0])
            target_vertex = g.vs.find(name=pair[1])
            edge_id = _mrs_pick_edge_id(g, source_vertex.index, target_vertex.index)
            # if g.vs[e.source]['name'] in lasso and g.vs[e.target]['name'] in lasso:
            word = []
            if edge_id is not None:
                try:
                    word = sorted(_mrs_word_set(g.es[edge_id]["word"]))
                except Exception:
                    word = []
            f.write(
                f"{g.vs[source_vertex.index]['name']}  --( {word} )-->  {g.vs[target_vertex.index]['name']}\n")
        f.write("############################################################\n")

        display = lasso_display if lasso_display is not None else lasso
        f.write(f"LASSO: {display}\n")
        lasso_len = len(display)
        edge_len = (len(lasso) - 1) if len(lasso) > 0 else 0
        # f.write(f"LASSO LENGTH (states): {lasso_len}\n")
        f.write(f"LASSO LENGTH (edges): {edge_len}\n")


def write_strategy_certificate(
    witness_graph,
    lasso,
    modules,
    winner_set=None,
    TTPG=None,
    PUN_STRAT=None,
    out_path="arg/mrs_strategy_certificate.json",
    query=None,
    property_formula=None,
):
    """
    Emit a *constructive* strategy certificate that closes the "lasso != strategy" gap:
      - explicit on-lasso joint actions (edge words), decomposed per player;
      - punishment strategies for each loser, using pgsolver's Player-0 strategy on the sequentialised TTPG.

    The certificate is intended for debugging / explainability and is best-effort:
    for non-LTL punishments (e.g., GR(1) Streett(1) solver), punishment strategies may be unavailable.
    """
    if witness_graph is None or lasso is None:
        return None

    # Player names + controlled vars
    player_names = []
    controlled_vars = {}
    for m in modules:
        try:
            pl_name = list(m[1])[0]
        except Exception:
            pl_name = str(m)
        player_names.append(pl_name)
        controlled_vars[pl_name] = sorted(_mrs_controlled_vars(m))

    winners = []
    losers = []
    loser_indices = []
    if winner_set is not None:
        try:
            winners = num2name(winner_set, modules)
        except Exception:
            winners = []
        try:
            loser_indices = get_l(list(winner_set), modules)
            losers = [list(modules[i][1])[0] for i in loser_indices]
        except Exception:
            loser_indices = []
            losers = []

    # Lasso vertices (annotated with original GPar base state when available)
    lasso_vertices = []
    for s in lasso:
        try:
            v = witness_graph.vs.find(name=s)
        except Exception:
            continue
        entry = {
            "witness_state": s,
            "gpar_state": _mrs_base_state_from_vertex(v),
        }
        try:
            if "gr1_state" in v.attributes():
                entry["gr1_state"] = _mrs_jsonable(v["gr1_state"])
        except Exception:
            pass
        try:
            if "spec_gr1_state" in v.attributes():
                entry["spec_gr1_state"] = _mrs_jsonable(v["spec_gr1_state"])
        except Exception:
            pass
        lasso_vertices.append(entry)

    # Lasso edges with explicit action words (deterministic edge choice)
    lasso_edges = []
    for src_name, dst_name in zip(lasso[:], lasso[1:]):
        try:
            src_v = witness_graph.vs.find(name=src_name)
            dst_v = witness_graph.vs.find(name=dst_name)
        except Exception:
            continue

        eid = _mrs_pick_edge_id(witness_graph, src_v.index, dst_v.index)
        word_set = set()
        if eid is not None:
            try:
                word_set = _mrs_word_set(witness_graph.es[eid]["word"])
            except Exception:
                word_set = set()

        per_player_true = {}
        for pl_name in player_names:
            per_player_true[pl_name] = sorted(word_set.intersection(set(controlled_vars.get(pl_name, []))))

        lasso_edges.append(
            {
                "src": src_name,
                "dst": dst_name,
                "src_gpar": _mrs_base_state_from_vertex(src_v),
                "dst_gpar": _mrs_base_state_from_vertex(dst_v),
                "word": sorted(word_set),
                "per_player_true": per_player_true,
            }
        )

    punishments = {}
    if winner_set is not None and TTPG is not None and PUN_STRAT is not None:
        for pl_idx in loser_indices:
            try:
                loser_name = list(modules[pl_idx][1])[0]
            except Exception:
                continue

            entry = {"available": False}
            game = _mrs_lookup_named_item(TTPG, loser_name)

            strat_map = None
            try:
                strat_map = PUN_STRAT.get(loser_name, None)
            except Exception:
                strat_map = None

            if game is None:
                entry["reason"] = "missing_TTPG"
                punishments[loser_name] = entry
                continue
            if strat_map is None:
                entry["reason"] = "missing_punishment_strategy"
                punishments[loser_name] = entry
                continue

            # Coalition controlled vars (all players except the deviator)
            coalition_vars = set()
            for k, m in enumerate(modules):
                if k == pl_idx:
                    continue
                coalition_vars |= _mrs_controlled_vars(m)

            if isinstance(strat_map, dict) and strat_map.get("__kind__") == "gr1_product_pgsolver":
                prod = strat_map.get("product_graph")
                prod_strategy = strat_map.get("strategy", {})
                state_lookup = strat_map.get("state_lookup", {})
                if prod is None:
                    entry["reason"] = "missing_gr1_product_graph"
                    punishments[loser_name] = entry
                    continue

                entry["available"] = True
                entry["strategy_type"] = "gr1_streett1_product_pgsolver"
                entry["player0_strategy_size"] = len(prod_strategy)

                decoded = {}
                for prod_state in sorted(prod_strategy.keys()):
                    try:
                        nxt_prod = int(prod_strategy.get(prod_state))
                        src_prod_v = prod.vs[int(prod_state)]
                        nxt_prod_v = prod.vs[nxt_prod]
                        src_game = int(src_prod_v["game_state"])
                        nxt_game = int(nxt_prod_v["game_state"])
                        _, coal_key = _mrs_intermediate_coalition_key(game.vs[nxt_game]["label"])
                    except Exception:
                        continue
                    move_entry = _mrs_coalition_action_entry(coal_key, player_names, controlled_vars, loser_name)
                    move_entry.update(
                        {
                            "product_state": int(prod_state),
                            "game_state": src_game,
                            "goal_state": _mrs_jsonable(src_prod_v["dsw_state"]),
                            "next_product_state": nxt_prod,
                            "next_game_state": nxt_game,
                            "next_goal_state": _mrs_jsonable(nxt_prod_v["dsw_state"]),
                        }
                    )
                    decoded[str(prod_state)] = move_entry
                entry["coalition_strategy"] = decoded

                dev_cert = []
                current_prod = None
                if lasso_edges:
                    first_s = lasso_edges[0].get("src_gpar")
                    try:
                        if first_s is not None and int(prod.vs[0]["game_state"]) == int(first_s):
                            current_prod = 0
                    except Exception:
                        current_prod = None
                    if current_prod is None and first_s is not None:
                        try:
                            first_v = witness_graph.vs.find(name=lasso_edges[0].get("src"))
                        except Exception:
                            first_v = None
                        q0 = _mrs_goal_state_from_vertex(first_v, loser_name) if first_v is not None else None
                        if q0 is not None:
                            current_prod = state_lookup.get((int(first_s), _mrs_freeze_state_key(q0)))
                    if current_prod is None and first_s is not None:
                        for vtx in prod.vs:
                            try:
                                if int(vtx["game_state"]) == int(first_s):
                                    current_prod = int(vtx.index)
                                    break
                            except Exception:
                                continue
                for e in lasso_edges:
                    s = e.get("src_gpar")
                    t = e.get("dst_gpar")
                    if s is None or t is None:
                        continue
                    if current_prod is None:
                        dev_cert.append(
                            {
                                "from_state": int(s),
                                "eq_to_state": int(t),
                                "coalition_eq_true": sorted(set(e.get("word", [])).intersection(coalition_vars)),
                                "successors": [],
                                "note": "missing_current_product_state",
                            }
                        )
                        continue

                    try:
                        curr_prod_v = prod.vs[int(current_prod)]
                        curr_game = int(curr_prod_v["game_state"])
                        q_src = curr_prod_v["dsw_state"]
                    except Exception:
                        curr_prod_v = None
                        curr_game = None
                        q_src = None
                    coal_eq = set(e.get("word", [])).intersection(coalition_vars)
                    coal_eq_key = frozenset(str(x) for x in coal_eq if str(x) != "")
                    if curr_game != int(s):
                        dev_cert.append(
                            {
                                "from_state": int(s),
                                "from_goal_state": _mrs_jsonable(q_src),
                                "eq_to_state": int(t),
                                "coalition_eq_true": sorted(coal_eq),
                                "successors": [],
                                "note": "product_state_mismatch_for_lasso_source",
                            }
                        )
                        continue

                    try:
                        intermed_candidates = prod.successors(int(current_prod))
                    except Exception:
                        intermed_candidates = []
                    intermed_prod = None
                    for cand in intermed_candidates:
                        try:
                            cand_game = int(prod.vs[int(cand)]["game_state"])
                            cand_base, cand_coal = _mrs_intermediate_coalition_key(game.vs[cand_game]["label"])
                            cand_norm = frozenset(str(x) for x in (cand_coal or set()) if str(x) != "")
                            if cand_base == int(s) and cand_norm == coal_eq_key:
                                intermed_prod = int(cand)
                                break
                        except Exception:
                            continue
                    if intermed_prod is None:
                        dev_cert.append(
                            {
                                "from_state": int(s),
                                "from_goal_state": _mrs_jsonable(q_src),
                                "eq_to_state": int(t),
                                "coalition_eq_true": sorted(coal_eq),
                                "successors": [],
                                "note": "no_matching_product_intermediate_for_equilibrium_coalition_action",
                            }
                        )
                        continue

                    try:
                        succs = sorted(set(int(x) for x in prod.successors(intermed_prod)))
                    except Exception:
                        succs = []
                    eq_next_prod = None

                    succ_entries = []
                    for nxt_prod in succs:
                        try:
                            nxt_prod_v = prod.vs[nxt_prod]
                            nxt_game = int(nxt_prod_v["game_state"])
                            if eq_next_prod is None and nxt_game == int(t):
                                eq_next_prod = int(nxt_prod)
                            punish_prod = prod_strategy.get(nxt_prod)
                            punish_move = None
                            if punish_prod is not None:
                                punish_prod = int(punish_prod)
                                punish_game = int(prod.vs[punish_prod]["game_state"])
                                _, punish_coal = _mrs_intermediate_coalition_key(game.vs[punish_game]["label"])
                                punish_move = _mrs_coalition_action_entry(
                                    punish_coal, player_names, controlled_vars, loser_name
                                )
                                punish_move.update(
                                    {
                                        "product_state": nxt_prod,
                                        "goal_state": _mrs_jsonable(nxt_prod_v["dsw_state"]),
                                        "next_product_state": punish_prod,
                                        "next_game_state": punish_game,
                                        "next_goal_state": _mrs_jsonable(prod.vs[punish_prod]["dsw_state"]),
                                    }
                                )
                        except Exception:
                            nxt_game = None
                            punish_move = None
                            nxt_prod_v = None
                        succ_entries.append(
                            {
                                "next_state": nxt_game,
                                "next_product_state": nxt_prod,
                                "next_goal_state": _mrs_jsonable(nxt_prod_v["dsw_state"]) if nxt_prod_v is not None else None,
                                "is_equilibrium": bool(nxt_game == int(t)) if nxt_game is not None else False,
                                "punish_move": punish_move,
                            }
                        )
                    dev_cert.append(
                        {
                            "from_state": int(s),
                            "from_product_state": int(current_prod),
                            "from_goal_state": _mrs_jsonable(q_src),
                            "eq_to_state": int(t),
                            "coalition_eq_true": sorted(coal_eq),
                            "eq_intermediate_product_state": intermed_prod,
                            "eq_next_product_state": eq_next_prod,
                            "successors": succ_entries,
                        }
                    )
                    current_prod = eq_next_prod
                entry["lasso_deviation_certificate"] = dev_cert
            else:
                if not strat_map:
                    entry["reason"] = "missing_pgsolver_strategy"
                    punishments[loser_name] = entry
                    continue

                entry["available"] = True
                entry["strategy_type"] = "pgsolver_player0_memoryless"
                entry["player0_strategy_size"] = len(strat_map)

                # Decode pgsolver base->intermediate mapping into base->coalition action
                decoded = {}
                for base_state in sorted(strat_map.keys()):
                    intermed = strat_map.get(base_state)
                    if intermed is None:
                        continue
                    try:
                        _, coal_key = _mrs_intermediate_coalition_key(game.vs[intermed]["label"])
                    except Exception:
                        coal_key = None
                    decoded[str(base_state)] = _mrs_coalition_action_entry(
                        coal_key, player_names, controlled_vars, loser_name
                    )
                entry["coalition_strategy"] = decoded

                # One-step deviation certificate along the output lasso:
                # for each lasso step, fix the equilibrium coalition part and list all deviator replies + the coalition response.
                intermed_map = {}
                for v in game.vs:
                    try:
                        if not v["itd"]:
                            continue
                    except Exception:
                        continue
                    b_idx, coal_key = _mrs_intermediate_coalition_key(v["label"])
                    if b_idx is None or coal_key is None:
                        continue
                    coal_norm = frozenset(str(x) for x in coal_key if str(x) != "")
                    intermed_map[(int(b_idx), coal_norm)] = int(v.index)

                dev_cert = []
                for e in lasso_edges:
                    s = e.get("src_gpar")
                    t = e.get("dst_gpar")
                    if s is None or t is None:
                        continue

                    coal_eq = set(e.get("word", [])).intersection(coalition_vars)
                    coal_eq_key = frozenset(str(x) for x in coal_eq if str(x) != "")
                    intermed = intermed_map.get((int(s), coal_eq_key))
                    if intermed is None:
                        dev_cert.append(
                            {
                                "from_state": int(s),
                                "eq_to_state": int(t),
                                "coalition_eq_true": sorted(coal_eq),
                                "successors": [],
                                "note": "no_intermediate_state_for_equilibrium_coalition_action",
                            }
                        )
                        continue

                    try:
                        succs = game.successors(intermed)
                    except Exception:
                        succs = []

                    succ_entries = []
                    for nxt in sorted(set(int(x) for x in succs)):
                        succ_entries.append(
                            {
                                "next_state": nxt,
                                "is_equilibrium": bool(nxt == int(t)),
                                "punish_move": decoded.get(str(nxt)),
                            }
                        )
                    dev_cert.append(
                        {
                            "from_state": int(s),
                            "eq_to_state": int(t),
                            "coalition_eq_true": sorted(coal_eq),
                            "successors": succ_entries,
                        }
                    )
                entry["lasso_deviation_certificate"] = dev_cert

            punishments[loser_name] = entry

    cert = {
        "version": 1,
        "query": query,
        "property": property_formula,
        "players": player_names,
        "controlled_vars": controlled_vars,
        "winners": winners,
        "losers": losers,
        "strategy_semantics": (
            "Trigger profile: follow the on-lasso joint actions; upon deviation by a loser i, "
            "the coalition N\\{i} switches to the extracted punishment strategy for that loser "
            "(pgsolver TTPG strategy for LTL punishments, product-state Streett(1) strategy for GR(1) punishments)."
        ),
        "lasso": {"states": list(lasso), "vertices": lasso_vertices, "edges": lasso_edges},
        "punishments": punishments,
    }

    try:
        with open(out_path, "w") as f:
            json.dump(cert, f, indent=2, sort_keys=True)
        return out_path
    except FileNotFoundError:
        alt = "mrs_strategy_certificate.json"
        with open(alt, "w") as f:
            json.dump(cert, f, indent=2, sort_keys=True)
        return alt
