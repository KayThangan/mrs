# -*- coding: utf-8 -*-
r"""Punishing regions Pun_l -- line 2 of Algorithm 1.

For a loser l, Pun_l is the set of product states from which the coalition
N \ {l} has a strategy ensuring that every consistent continuation violates
gamma_l (Definition 2). Computing it means solving, for that single player,
the sequentialised unilateral-deviation game built by
`gltl2gpar.sequencer_*_single`, in which the coalition moves first and the
deviator replies.

Two solvers, matching the fragment split of the paper:

  * `compute_pun` -- LTL goals. The deviation game is a parity game and is
    handed to PGSolver (Friedmann & Lange 2009) via the `.gm` format; the
    winning region of the coalition is Pun_l. This is the machinery whose
    cost gives the LTL--LTL lower bound of Theorem 2.

  * `compute_pun_gr1` -- GR(1) goals. No LTL determinisation: the goal is
    kept as a recurrence implication, a GR(1) product game is built
    (`gr1_game`) and solved through the standard Rabin/Streett duality for
    winning regions (Piterman & Pnueli 2006), so Pun_l is computable in
    polynomial time in the arena and monitor sizes (Gutierrez et al. 2023).
    `_reduce_gr1_punishment_product` optionally quotients the product first.

When a strategy certificate is requested, both solvers also record the
coalition's punishment strategy, which is what Theorem 1 replays off-lasso
to extend the returned outcome to a finite-memory Nash-equilibrium profile.
"""

from gltl2gpar import get_max_prior, sequencer_cgs_single, sequencer_rmg_single
from streett_game import owners_from_itd, rabin1_winning
from gr1_game import build_gr1_product_game
from gr1 import is_gr1
from igraph import Graph
import os
import subprocess as sp
import tempfile

# Scratch directory for the PGSolver input files. It holds nothing that has to
# survive a run, so it is not checked in; create it on demand rather than making
# a fresh checkout fail on the first punishment computation.
TEMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "temp")


def ensure_temp_dir():
    r"""Create the scratch directory used for PGSolver input files, if missing."""
    os.makedirs(TEMP_DIR, exist_ok=True)
    return TEMP_DIR


PGSOLVER_BIN = "../pgsolver/bin/pgsolver"


def require_pgsolver():
    r"""Fail with an actionable message when the PGSolver binary is not built.

    Punishment for LTL goals is a parity game handed to PGSolver (Friedmann &
    Lange 2009), so LTL--LTL runs cannot proceed without it. The repository
    ships PGSolver as sources only, and a bare `FileNotFoundError` from the
    subprocess call gives no hint about that.
    """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), PGSOLVER_BIN)
    if os.path.exists(path) or os.path.exists(PGSOLVER_BIN):
        return
    raise RuntimeError(
        "PGSolver binary not found at " + PGSOLVER_BIN + ". It is needed to compute "
        "punishing regions for LTL player goals; build it from eve-py/pgsolver "
        "(see its README) before running LTL--LTL queries. Models whose goals are "
        "all in GR(1) use the native Streett/Rabin solver and do not need it."
    )


'''this generates input file for PGSolver from TTPG igraph structure'''
def ttpg2gm(TTPG,pl):
    r"""Serialise a sequentialised deviation game into PGSolver's `.gm` format.

    Vertices carry their parity priority and their owner (coalition vs the
    deviating player, recovered from the `itd` marking). Solving this parity
    game is how Pun_l is obtained for LTL goals.
    """
    max_idt=TTPG[pl].vcount() - 1 #highest occuring identifier
    max_prior = get_max_prior(TTPG[pl])
#    print 'parity '+str(max_idt)+';'
    tofile = 'parity '+str(max_idt)+';'
    for v in TTPG[pl].vs:
#        to_file=str(v.index)+' '+
        if v['itd']==True:
            own=1
        else:
            own=0
            
#        if len(v.successors())==1:
#            suc_list = str(v.successors()[0].index)
#        else:
#            for suc in v.successors():
#                suc_list = suc_list+','+
            
        for num,suc in enumerate(v.successors()):
            if num==0:
                suc_list = str(suc.index)
            else:
                suc_list = suc_list+','+str(suc.index)
#        print str(v.index)+' '+str(v['prior'])+' '+str(own)+' '+suc_list+';'
        tofile = tofile+'\n'+str(v.index)+' '+str((2*max_prior)-v['prior'])+' '+str(own)+' '+suc_list+';'
    ensure_temp_dir()
    f = open('../temp/ttpg_'+pl,'w')
    f.write(tofile)
    f.close()
    
def _parse_pgsolver_strategy_map(text):
    """
    Parse a pgsolver strategy mapping of the form:
      [0->7,1->15,2->25]
    Returns dict {0: 7, 1: 15, 2: 25}.
    """
    text = (text or "").strip()
    if not text:
        return {}
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    text = text.strip()
    if not text:
        return {}
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "->" not in part:
            continue
        a, b = part.split("->", 1)
        try:
            out[int(a.strip())] = int(b.strip())
        except Exception:
            continue
    return out


def compute_pun(pl_name, PUN, TTPG, PUN_STRAT=None):
    '''From TTPG to PGSolver representation'''
    require_pgsolver()
    ttpg2gm(TTPG,pl_name)

    '''Call PGSolver subroutine to compute Pun_i'''
    lines = sp.Popen([PGSOLVER_BIN, '-global', 'recursive', '../temp/ttpg_%s' % pl_name], stdout=sp.PIPE, stderr=sp.PIPE, encoding='utf8')
    out, err = lines.communicate()

    # Parse pgsolver output: winning region + (optional) strategy.
    current_player = None
    region_text = {}
    strategy_text = {}
    expect_strat = False
    strat_buf = ""

    for raw in out.splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.startswith("Player "):
            # flush any buffered strategy
            if current_player is not None and strat_buf:
                strategy_text[current_player] = strat_buf
                strat_buf = ""
            parts = line.split()
            try:
                current_player = int(parts[1])
            except Exception:
                current_player = None
            expect_strat = False
            continue

        if current_player is None:
            continue

        if line.startswith("{") and line.endswith("}"):
            region_text[current_player] = line
            continue

        if line.startswith("with strategy"):
            expect_strat = True
            # pgsolver may print "with strategy [..]" on one line, or wrap the mapping.
            rest = line[len("with strategy") :].strip()
            if rest.startswith(":"):
                rest = rest[1:].strip()
            strat_buf = rest
            if rest and "]" in rest:
                strategy_text[current_player] = strat_buf
                strat_buf = ""
                expect_strat = False
            continue

        if expect_strat:
            # accumulate until closing bracket (pgsolver may wrap long strategies)
            strat_buf = (strat_buf + " " + line).strip() if strat_buf else line
            if "]" in line:
                strategy_text[current_player] = strat_buf
                strat_buf = ""
                expect_strat = False

    if current_player is not None and strat_buf:
        strategy_text[current_player] = strat_buf

    # Coalition is player 0 in our sequentialised encoding.
    reg0 = region_text.get(0, "{}")
    try:
        PUN[pl_name] = list(map(int, reg0.strip()[1:-1].replace(" ", "").split(",")))
    except ValueError:
        PUN[pl_name] = []

    if PUN_STRAT is not None:
        strat0 = strategy_text.get(0, "")
        PUN_STRAT[pl_name] = _parse_pgsolver_strategy_map(strat0)
    return PUN


def _freeze_gr1_state_key(x):
    r"""Hashable key for a GR(1) product state."""
    if isinstance(x, dict):
        return ("dict", tuple(sorted((str(k), _freeze_gr1_state_key(v)) for k, v in x.items())))
    if isinstance(x, (set, frozenset)):
        return ("set", tuple(sorted(_freeze_gr1_state_key(v) for v in x)))
    if isinstance(x, (list, tuple)):
        return ("seq", tuple(_freeze_gr1_state_key(v) for v in x))
    return x


def _streett1_priority(v_idx, E, C):
    r"""Parity priority encoding a single Streett pair (E, C).

    A one-pair Streett condition is expressible as a three-priority parity
    condition, which is what lets the GR(1) punishment product be handed to
    the same parity solver as the LTL route.
    """
    if v_idx in C:
        return 0
    if v_idx in E:
        return 1
    return 2


def _streett1_product_to_pgsolver(prod, E, C, owners, out_path):
    r"""Write a one-pair Streett product game in PGSolver's `.gm` format."""
    max_id = max(0, prod.vcount() - 1)
    lines = [f"parity {max_id};"]
    for v in prod.vs:
        succs = [int(t) for t in prod.successors(v.index)]
        if not succs:
            succs = [int(v.index)]
        prio = _streett1_priority(v.index, E, C)
        own = int(owners[v.index]) if v.index < len(owners) else 0
        lines.append(f"{v.index} {prio} {own} {','.join(str(t) for t in succs)};")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))


def _parse_pgsolver_printsol(text):
    r"""Parse PGSolver's `--printsolonly` output into a winning region and strategy."""
    winners = {}
    strategy = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line or line.startswith("paritysol "):
            continue
        if line.endswith(";"):
            line = line[:-1]
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            node = int(parts[0])
            winners[node] = int(parts[1])
            if len(parts) >= 3:
                strategy[node] = int(parts[2])
        except Exception:
            continue
    return winners, strategy


def _solve_streett1_product_with_pgsolver(prod, E, C, owners, tmp_prefix="gr1_pun_"):
    r"""Solve the GR(1) punishment product with PGSolver via the parity encoding.

    Used when the native Streett/Rabin solver is not applicable; returns the
    winning region and, when requested, the coalition's punishment strategy.
    """
    temp_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "temp"))
    if not os.path.isdir(temp_dir):
        temp_dir = None
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        delete=False,
        dir=temp_dir,
        prefix=tmp_prefix,
        suffix=".pg",
    )
    tmp_path = tmp.name
    tmp.close()
    try:
        require_pgsolver()
        _streett1_product_to_pgsolver(prod, E, C, owners, tmp_path)
        proc = sp.Popen(
            [PGSOLVER_BIN, "--printsolonly", "-global", "recursive", tmp_path],
            stdout=sp.PIPE,
            stderr=sp.PIPE,
            encoding="utf8",
        )
        out, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(err.strip() or out.strip() or "pgsolver failed on GR(1) punishment product")
        winners, strategy = _parse_pgsolver_printsol(out)
        win_p0 = set(v for v, pl in winners.items() if pl == 0)
        strat_p0 = {}
        for v, nxt in strategy.items():
            if winners.get(v) != 0:
                continue
            if v >= len(owners) or owners[v] != 0:
                continue
            strat_p0[int(v)] = int(nxt)
        return win_p0, strat_p0
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _build_gr1_pun_strategy_payload(prod, strategy_map):
    r"""Package a GR(1) punishment strategy for the strategy certificate.

    Theorem 1 extends a returned lasso to a finite-memory Nash equilibrium by
    switching to this strategy after a deviation; the payload records enough
    of it to replay that argument.
    """
    state_lookup = {}
    for v in prod.vs:
        try:
            game_state = int(v["game_state"])
        except Exception:
            continue
        try:
            q_key = _freeze_gr1_state_key(v["dsw_state"])
        except Exception:
            continue
        state_lookup[(game_state, q_key)] = int(v.index)
    return {
        "__kind__": "gr1_product_pgsolver",
        "product_graph": prod,
        "strategy": dict(strategy_map),
        "state_lookup": state_lookup,
    }


def _reduce_gr1_punishment_product(prod, E, C, owners_prod, mode=None):
    """
    Reduce GR(1) punishment product using an unlabeled Streett-game-safe quotient.
    Partition key preserves:
    - owner (for game solving)
    - DSW monitor state (for Streett E/C sets)
    """
    if mode not in ("tight", "small"):
        return prod, E, C, owners_prod
    if prod.vcount() <= 1:
        return prod, E, C, owners_prod

    try:
        reachable = set(prod.bfs(0)[0])
    except Exception:
        reachable = set(range(prod.vcount()))

    if len(reachable) != prod.vcount():
        keep = sorted(reachable)
        prod = prod.induced_subgraph(keep)
        old_to_new = {old: i for i, old in enumerate(keep)}
        owners_prod = [owners_prod[old] for old in keep]
        E = set(old_to_new[x] for x in E if x in old_to_new)
        C = set(old_to_new[x] for x in C if x in old_to_new)
        if prod.vcount() <= 1:
            return prod, E, C, owners_prod

    out = [set() for _ in range(prod.vcount())]
    for e in prod.es:
        out[e.source].add(e.target)

    blocks = {}
    for v in prod.vs:
        key = (owners_prod[v.index], v["dsw_state"])
        blocks.setdefault(key, []).append(v.index)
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
                sig = tuple(sorted(block_of[t] for t in out[u]))
                sig_map.setdefault(sig, set()).add(u)
            if len(sig_map) == 1:
                new_partition.append(block)
            else:
                changed = True
                new_partition.extend(sig_map.values())
        partition = new_partition

    if len(partition) == prod.vcount():
        return prod, E, C, owners_prod

    rep_for_block = [next(iter(b)) for b in partition]
    q = Graph(directed=True)
    q.add_vertices(len(partition))

    dsw_states = []
    game_state_reps = []
    game_state_sets = []
    owners_q = []
    for rep, block in zip(rep_for_block, partition):
        dsw_states.append(prod.vs[rep]["dsw_state"])
        game_state_reps.append(prod.vs[rep]["game_state"])
        game_state_sets.append(set(prod.vs[u]["game_state"] for u in block))
        owners_q.append(owners_prod[rep])
    q.vs["dsw_state"] = dsw_states
    q.vs["game_state"] = game_state_reps
    q.vs["game_states_set"] = game_state_sets

    block_of = {}
    for bi, b in enumerate(partition):
        for u in b:
            block_of[u] = bi

    edge_seen = set()
    edges = []
    for e in prod.es:
        src = block_of[e.source]
        tgt = block_of[e.target]
        if (src, tgt) in edge_seen:
            continue
        edge_seen.add((src, tgt))
        edges.append((src, tgt))
    if edges:
        q.add_edges(edges)

    E_q = set()
    C_q = set()
    for bi, rep in enumerate(rep_for_block):
        if rep in E:
            E_q.add(bi)
        if rep in C:
            C_q.add(bi)
    return q, E_q, C_q, owners_q


def compute_pun_gr1(pl_idx, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag, streett_mode=None, PUN_STRAT=None):
    """
    Compute the GR(1) punishment region for a single deviator.

    A GR(1) goal is represented as Streett(E, C). Punishment must make the
    deviator lose that objective, so the punishing coalition plays the dual
    Rabin(E, C) objective: visit E infinitely often while visiting C only
    finitely often.
    """
    # Ensure player sequentialization exists
    try:
        TTPG[pl_name]
    except KeyError:
        if cgsFlag:
            sequencer_cgs_single(pl_idx, GPar, TTPG, modules)
        else:
            sequencer_rmg_single(pl_idx, GPar, TTPG, modules)

    game = TTPG[pl_name]
    owners = owners_from_itd(game)

    # Native fast path: when GPar already embeds each player's GR(1)
    # recurrence monitor, the punishment objective (violation of the
    # prefix-independent goal) can be evaluated directly on the
    # sequentialised game by reading the Rabin sets off the embedded
    # monitor states, instead of re-monitoring the goal on a second
    # product. Intermediate (itd) vertices carry no monitor state and
    # belong to neither set, which leaves the infinitely-often conditions
    # unchanged since base states recur on every play.
    gr1_states = None
    if "gr1_state" in GPar.vs.attributes():
        try:
            gr1_states = GPar.vs["gr1_state"]
        except Exception:
            gr1_states = None
    if gr1_states is not None and any(
        isinstance(st, dict) and pl_name in st for st in gr1_states
    ):
        from gr1 import parse_gr1

        goal = list(modules[pl_idx][5])[0]
        assumptions, guarantees = parse_gr1(goal)
        m_cnt, n_cnt = len(assumptions), len(guarantees)
        base_n = min(GPar.vcount(), game.vcount())
        E = set()
        C = set()
        for v_idx in range(base_n):
            st_map = gr1_states[v_idx]
            if not isinstance(st_map, dict) or pl_name not in st_map:
                continue
            st = st_map[pl_name]
            if m_cnt == 0 or st[0] == 0:
                E.add(v_idx)
            if n_cnt == 0 or st[1] == 0:
                C.add(v_idx)
        if PUN_STRAT is not None:
            # Constructive Rabin strategies are extracted elsewhere; keep
            # certificates honest (same policy as the product-based path).
            PUN_STRAT[pl_name] = None
        pun = rabin1_winning(game, E, C, owners, player=0)
        PUN[pl_name] = list(sorted(pun))
        return PUN

    def _base_idx_from_label(label):
        r"""Base product index carried in a sequentialised vertex label."""
        for x in label:
            if isinstance(x, int):
                return x
        return None

    def _action_profile_from_label(label):
        r"""Coalition action profile carried in an intermediate vertex label."""
        for x in label:
            if isinstance(x, (set, frozenset, tuple, list)) and not isinstance(x, str):
                return list(x)
        return []

    def _m_label_from_gpar(base_idx):
        r"""Arena valuation behind a product vertex, via its 'M-<index>' token."""
        if base_idx is None:
            return []
        for item in GPar.vs[base_idx]["label"]:
            if isinstance(item, str) and item.startswith("M-"):
                midx = int(item.split("-")[1])
                return list(M.vs[midx]["label"])
        return []

    def valuation_fn(v_idx):
        r"""Valuation of a deviation-game vertex, for the GR(1) punishment monitor.

        Base vertices carry the arena valuation; intermediate vertices carry the
        coalition's committed action on top of it, since punishment is decided
        after the coalition has moved and before the deviator replies.
        """
        v = game.vs[v_idx]
        if v["itd"]:
            base_idx = _base_idx_from_label(v["label"])
            if cgsFlag:
                env_label = list(GPar.vs[base_idx]["val"]) if base_idx is not None else []
                actions = _action_profile_from_label(v["label"])
                return list(set(env_label).union(set(actions)))
            return _m_label_from_gpar(base_idx)
        if cgsFlag:
            if "val" in v.attributes() and v["val"] is not None:
                return list(v["val"])
            return []
        return _m_label_from_gpar(v_idx)

    g = list(modules[pl_idx][5])[0]
    alph = list(modules[pl_idx][6])
    prod, (E, C) = build_gr1_product_game(game, g, alph, valuation_fn)
    owners_prod = [owners[v["game_state"]] for v in prod.vs]
    if PUN_STRAT is not None:
        # The old constructive helper extracts a Streett strategy, which is the
        # wrong objective for punishment here. Keep certificates honest until a
        # Rabin-strategy extractor is added.
        PUN_STRAT[pl_name] = None

    prod, E, C, owners_prod = _reduce_gr1_punishment_product(prod, E, C, owners_prod, mode=streett_mode)
    pun = set(rabin1_winning(prod, E, C, owners_prod, player=0))

    # Map product winning set back to game states
    pun_game = set()
    for v in pun:
        attrs = set(prod.vs[v].attributes())
        if "game_states_set" in attrs:
            pun_game |= set(prod.vs[v]["game_states_set"])
        else:
            pun_game.add(prod.vs[v]["game_state"])
    PUN[pl_name] = list(sorted(pun_game))
    return PUN
