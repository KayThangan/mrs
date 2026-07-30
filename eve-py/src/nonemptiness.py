# -*- coding: utf-8 -*-
r"""Non-emptiness: does the game have any Nash equilibrium at all?

The cheapest of the four queries -- no queried specification is involved, so
no query automaton is built. It still needs the full punishment construction,
because a winner set is only realisable when every loser stays punishable
(the Pun_l regions of Definition 2), so this module doubles as the smallest
end-to-end exercise of `generatepun`.
"""

from igraph import *
from utils import *
from gltl2gpar import drawGPar,sequencer_rmg_single,sequencer_cgs_single
from generatepun import compute_pun, compute_pun_gr1
from gr1 import is_gr1
import time

def nonemptiness(modules,GPar,draw_flag,cgsFlag, M):
    r"""Decide whether the game has any Nash equilibrium.

    No queried specification and hence no query automaton: for each winner
    set it computes the losers' punishing regions, restricts the product to
    them, and checks whether the restricted graph still admits a play
    realising that payoff vector.

    Returns (PGSolver time in ms, max TTPG vertices, max TTPG edges).
    """
    TTPG_vmax=0 #count the max number of vertices in TTPG/GPar sequentialisation
    TTPG_emax=0 #count the max number of edges in TTPG/GPar sequentialisation
    TTPG = Graph(directed=True) #init GPar sequentialisation
    perfPGSolver = 0.0

    '''
    generate W (winning coalitions)
    reverse the list to generate from big to small
    hence always gets pareto optimal if NE exists    
    '''
    W = list(reversed(generate_set_W(modules)))
    '''Compute G^{-L}_{PAR}'''
    GPar_L = Graph(directed=True)
    NE_flag=False
    PUN = {}
    SECURE = {}
    exact_witness_flags = False
    try:
        exact_witness_flags = (
            check_pbls_flag()
            or check_optmaxsat_flag()
            or check_bruteforce_flag()
            or check_direct_lasso_flag()
        )
    except Exception:
        exact_witness_flags = False
    mrs_full = False
    try:
        mrs_full = check_mrs_flag()
    except Exception:
        mrs_full = False
    for w in W:
        if len(w)==len(modules):
            '''trivial cases all win/lose'''
            s_Alpha = build_streett_prod(GPar,w,modules)
            L,L_sigma = Streett_emptyness(GPar,s_Alpha,modules)

            '''if not empty'''
            if L.vcount()!=0:
                print('>>> YES, there exists NE <<<')
                NE_flag=True
                if draw_flag:
                    '''draw & printout strategy progile \vec{sigma}'''
                    drawGPar(L_sigma)
                    printSynthSigmaDetails(L_sigma)
                    '''this method synthesise the lasso corresponding to a strategy profile in NE'''
                    synth_lasso(L_sigma, s_Alpha, True)
                break
        else:
            l = get_l(list(w),modules)
            allowed_states = set([v.index for v in GPar.vs])
            allowed_secure_edges = None
            for pl in l:
                pl_name = list(modules[pl][1])[0]
                try:
                    if TTPG[pl_name]:
                        pass
                except KeyError:
                    if check_verbose_flag():
                        print("\n Sequentialising GPar for punishing <"+pl_name+">")
                    if not cgsFlag:
                        startPGSolver = time.time()*1000
                        sequencer_rmg_single(pl,GPar,TTPG,modules)
                        perfPGSolver = perfPGSolver + time.time()*1000 - startPGSolver
                        if TTPG_vmax<TTPG[pl_name].vcount():
                            TTPG_vmax=TTPG[pl_name].vcount()
                        if TTPG_emax<TTPG[pl_name].ecount():
                            TTPG_emax=TTPG[pl_name].ecount()
                    else:
                        startPGSolver = time.time()*1000
                        sequencer_cgs_single(pl,GPar,TTPG,modules)
                        perfPGSolver = perfPGSolver + time.time()*1000 - startPGSolver
                        if TTPG_vmax<TTPG[pl_name].vcount():
                            TTPG_vmax=TTPG[pl_name].vcount()
                        if TTPG_emax<TTPG[pl_name].ecount():
                            TTPG_emax=TTPG[pl_name].ecount()
                            
                '''compute pl_name pun region'''
                if pl_name not in PUN:
                    if check_verbose_flag():
                        print("\n Computing punishing region for <"+pl_name+">")
                    if is_gr1(list(modules[pl][5])[0]):
                        PUN = compute_pun_gr1(pl, pl_name, PUN, TTPG, GPar, M, modules, cgsFlag)
                    else:
                        PUN = compute_pun(pl_name, PUN, TTPG)
                if mrs_full and pl_name not in SECURE:
                    try:
                        SECURE[pl_name] = compute_secure_edge_set_for_loser(
                            GPar, TTPG[pl_name], PUN.get(pl_name, []), pl, modules
                        )
                    except Exception:
                        SECURE[pl_name] = set()

                allowed_states = allowed_states.intersection(set(PUN.get(pl_name, [])))
                if mrs_full:
                    se = set(SECURE.get(pl_name, set()))
                    allowed_secure_edges = se if allowed_secure_edges is None else (allowed_secure_edges & se)

            '''init state s0 not included in allowed_states'''
            if 0 in allowed_states:
                if mrs_full:
                    GPar_L[frozenset(l)] = build_GPar_L_from_intersections(GPar, allowed_states, allowed_secure_edges)
                else:
                    GPar_L[frozenset(l)]=build_GPar_L(GPar,w,l,allowed_states)
            else:
                GPar_L[frozenset(l)]=Graph(directed=True)

            if GPar_L[frozenset(l)].vcount()!=0:
                '''build the product of streett automata'''
                s_Alpha = build_streett_prod(GPar_L[frozenset(l)],w,modules)
                '''check street automaton emptiness'''
                L,L_sigma = Streett_emptyness(GPar_L[frozenset(l)],s_Alpha,modules)

                '''if not empty'''
                if L.vcount()!=0:    
                    print('>>> YES, there exists NE <<<')
                    if draw_flag:
                        '''draw & printout strategy progile \vec{sigma}'''
                        drawGPar(L_sigma)
                        printSynthSigmaDetails(L_sigma)

                        '''this method synthesise the lasso corresponding to a strategy profile in NE'''
                        synth_lasso(L_sigma, s_Alpha, True)
                    NE_flag=True

                    break
                
    if not NE_flag:
        print('>>> NO, there exists no NE <<<')
    return perfPGSolver,TTPG_vmax,TTPG_emax
