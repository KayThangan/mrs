r"""WHY-NOT: interactive explanation of a rejected strategy profile.

After a witness is reported the user may propose an alternative profile
sigma'; this module replays it against the product, identifies which player
can profitably deviate, and rebuilds the punishment data needed to explain
why the proposal is not an equilibrium. It is an explanation facility layered
on the same Pun_l machinery Algorithm 1 uses, not part of the MRS
construction itself, and none of the paper's reported measurements go
through it.
"""

import ast
import itertools

from igraph import *
from utils import *
from generatepun import compute_pun
from gltl2gpar import sequencer_rmg_single, sequencer_cgs_single
from arg.arg import dialog

'''This function implements WHY NOT'''

def compute_whynot(E_sigma, filename, GPar, PUN, modules, TTPG, cgsFlag, TTPG_vmax, TTPG_emax, pf):

    'read the list_lasso.txt and convert into a dict, then write into dfa_lasso.txt'
    lasso2dict(E_sigma)

    print("Modify dfa_lasso.txt and press Enter...")
    input()

    'load dfa_lasso.txt and extract the (new) strategy profile'
    strprof = load_sigma_prime(filename)

    'get the set of losing players from the (new) strategy profile/lasso'
    losing_players, new_lasso = get_winlose(GPar, strprof)


    for v in new_lasso.vs:
        v['gpar_name'] = v['name']
        v['name'] = v.index


    # # print("New Strategy Profile Lasso", new_lasso)
    # for v in new_lasso.vs:
    #     # print(v)

    #     if v['val'] is None:
    #         v['val'] = []

    #     print(f"state {v['name']} | val: {list(v['val'])}")

    # for e in new_lasso.es:
    #     print(f'{new_lasso.vs[e.source]["name"]} --( {e["word"]} )--> {new_lasso.vs[e.target]["name"]}')


    suggested_lasso = [0]
    for i in range(0, new_lasso.vcount()):
        suggested_lasso.append(new_lasso.successors(suggested_lasso[i])[0])

    printSynthSigmaDetails_crs(new_lasso,suggested_lasso)

    save_lasso_to_file(new_lasso,suggested_lasso)

    print("The set of losing players in the new lasso", losing_players)

    #dialogical explanation for \sigma' (suggested lasso) only
    # if argue():
    #     dialog()

    # print(losing_players, new_lasso)
    # for v in new_lasso.vs():
    #     print(v)

    new_lasso_states = {v['name'] for v in new_lasso.vs}
    print(f'new lasso states {new_lasso_states}')

    'if all players are winning then no need to compute punishment region'
    if len(losing_players) > 0:

        deviation_flag = False

        'below we compute punishment region for each losing player under the new (suggested) strategy profile'

        for pl_name in losing_players:
            # print(pl_name)
            if pl_name != "environment":
                # print(pl_name, "NOT IN PUN")
                # print("Compute PUN for", pl_name)
                pl = pl_name2index(pl_name, modules)
                print(f"Compute PUN for {pl} {pl_name}")
                try:
                    if TTPG[pl_name]:
                        pass
                except KeyError:
                    if not cgsFlag:
                        # startPGSolver = time.time() * 1000
                        sequencer_rmg_single(pl, GPar, TTPG, modules)
                        # perfPGSolver = perfPGSolver + time.time() * 1000 - startPGSolver
                        if TTPG_vmax < TTPG[pl_name].vcount():
                            TTPG_vmax = TTPG[pl_name].vcount()
                        if TTPG_emax < TTPG[pl_name].ecount():
                            TTPG_emax = TTPG[pl_name].ecount()
                    else:
                        # startPGSolver = time.time() * 1000
                        sequencer_cgs_single(pl, GPar, TTPG, modules)
                        # perfPGSolver = perfPGSolver + time.time() * 1000 - startPGSolver
                        if TTPG_vmax < TTPG[pl_name].vcount():
                            TTPG_vmax = TTPG[pl_name].vcount()
                        if TTPG_emax < TTPG[pl_name].ecount():
                            TTPG_emax = TTPG[pl_name].ecount()



                PUN = compute_pun(pl_name, PUN, TTPG)
                print(f"PUN for {pl_name}", PUN[pl_name])

                if not new_lasso_states.issubset(PUN[pl_name]):
                    print(f'{pl_name} can beneficially deviate!!!')
                    print('The new Strategy Profile is not a NE')

                    'compute the alternative strategy for pl_name'
                    deviation_flag = sigma_minus(GPar,strprof,pl_name, modules, E_sigma)

                    break
            # else:
            #     print('No losing player can beneficially deviate')
            #     print('The new Strategy Profile is a NE')n

        if not deviation_flag:
            print('No losing player can beneficially deviate')
            print('The new Strategy Profile is a NE')

            if 'environment' in losing_players:
                print(f'BUT the new Strategy Profile does not satisfy the property {replace_symbols(pf)}!')

            else:
                print(f'AND The new Strategy Profile satisfies the property {replace_symbols(pf)}')
    else:
        print('All players are winning')
        print('The new Strategy Profile is a NE')

    #dialogical explanation for \sigma' or \sigma''
    if argue():
        dialog()

    return PUN, TTPG_vmax, TTPG_emax

def sigma_minus(GPar, strprof, pl_name, modules, E_sigma):

    r"""Strategy profile with one player's strategy removed.

    Used by WHY-NOT to test a proposed profile against a single player's
    unilateral deviations.
    """
    convar = get_con_vars(pl_name,modules)

    # updated_strpof = {}

    # print(f'CONVAR {convar}')

    # for v in strprof:
    #     for act in strprof[v]:
    #         # print(f'acprof: {act}')
    #
    #         set_act = eval(act)
    #
    #         'remove convar'
    #         set_act.difference_update(convar)
    #
    #         # print(f'acprof prime: {set_act}')
    #
    #     updated_strpof[v] = {str(set_act): list(strprof[v].values())[0]}
    #
    # print(updated_strpof)

    vertex_map = {}
    sigma_min_pl_name = Graph(directed=True)

    for vertex1 in GPar.vs:
        for vertex2 in strprof:
            # print(f'VERTEX2: {vertex2}')
            new_vertex = sigma_min_pl_name.add_vertex(label=(vertex1['name'], int(vertex2)),
                                                  colour=vertex1['colour'], val=vertex1['val'])
            # print(new_vertex)
            vertex_map[(vertex1['name'], int(vertex2))] = new_vertex.index

    for vertex2 in strprof:
        for act in strprof[vertex2]:
            for edge in GPar.es:
                # print(">>>>", ast.literal_eval(act), edge['word'], '////', edge['word'].difference(convar))
                if ast.literal_eval(act).difference(convar) == edge['word'].difference(convar):
                    # print('SAMA')
                    source = vertex_map[(edge.source, int(vertex2))]
                    target = vertex_map[(edge.target, int(strprof[vertex2][act]))]
                    # print(f'SOURCE: {source}')
                    # print(f'TARGET: {target}')
                    sigma_min_pl_name.add_edge(source, target, word=edge['word'])

    '''remove unreachable vertices'''
    # Perform a BFS from the initial state (vertex 0)
    reachable_vertices = sigma_min_pl_name.bfs(0)[0]

    # Find the unreachable vertices
    unreachable_vertices = [v.index for v in sigma_min_pl_name.vs if v.index not in reachable_vertices]

    # Delete the unreachable vertices
    sigma_min_pl_name.delete_vertices(unreachable_vertices)

    # print(sigma_min_pl_name)

    # print(GPar)

    # for v in GPar.vs:
    #     print(f'***** {v}')


    for v in sigma_min_pl_name.vs:
        v['name'] = v.index
        # v['name'] = v['label'][1]
        # print(v)

    # for e in sigma_min_pl_name.es:
    #     print(e)

    # print(sigma_min_pl_name)

    #get the colours
    clrs = []
    for v in sigma_min_pl_name.vs:
        clrs.append(v['colour'][pl_name])

    # print(set(clrs))

    even_nums = sorted([num for num in set(clrs) if num % 2 == 0])

    # print(f'even numbers: {even_nums}')


    good_vert = []


    lasso_len = sigma_min_pl_name.vcount()

    shortest_prefix = []
    shortest_cycle = []

    for num in even_nums:
        for v in sigma_min_pl_name.vs:
            if v['colour'][pl_name] == num:
                good_vert.append(v.index)

        # print(f'good_vert: {good_vert}')

        for v in good_vert:
            # print(v)
            cycle = short_cyc(sigma_min_pl_name,v)[0]

            # print(f'CYCLE: {cycle}')

            if 0 not in good_vert and len(cycle)>0:
                prefix, pref_edges = find_prefix_ynot(sigma_min_pl_name, cycle)
                # print("prefix:", prefix)

                if (len(prefix)+len(cycle)) < lasso_len:
                    lasso_len = (len(prefix)+len(cycle))
                    # print(f'Lasso lenght: {lasso_len}')
                    shortest_prefix = prefix
                    shortest_cycle = cycle


    #get the index of last vertex in the prefix
    #print(shortest_prefix)
    index = shortest_cycle.index(shortest_prefix[-1])

    #rotate cycle
    rotated_shortest_cycle = shortest_cycle[index+1:] + shortest_cycle[:index+1]

    # print(f'rotated cycle: {rotated_shortest_cycle}')

    lasso = shortest_prefix + rotated_shortest_cycle

    # print(f'LASSO {shortest_prefix + rotated_shortest_cycle}')

    'convert to original state name'
    ori_lasso = []
    for v in lasso:
        ori_lasso.append(sigma_min_pl_name.vs[v]['label'][1])
        # ori_lasso.append(sigma_min_pl_name.vs[v]['name'])

        # for v in lasso:
        #     print(sigma_min_pl_name.vs[v])

        print(f"BECAUSE {pl_name} can beneficially deviate by taking the following lasso: {lasso}")

        print("\n\n######## Vertex List ########")
        for v in lasso:
            # print(v)
            #if v['val'] is None:
            #    v['val'] = []

            print("state:", sigma_min_pl_name.vs[v]['name'], "| val:", list(sigma_min_pl_name.vs[v]['val']))

        print("############################################################\n")

        print("\n######## Transition Profile ########")
        for e in sigma_min_pl_name.es():
            if sigma_min_pl_name.vs[e.source]['name'] in lasso and sigma_min_pl_name.vs[e.target]['name'] in lasso:
                print(sigma_min_pl_name.vs[e.source]['name'], " --(", list(e['word']), ")--> ",
                                  sigma_min_pl_name.vs[e.target]['name'])
        print("############################################################\n")

        print(f"LASSO: {lasso}")

        save_lasso_to_file(sigma_min_pl_name,lasso)

        # Open the file in write mode
        # with open('arg/eve.txt', 'w') as f:
        #     f.write("\n\n######## Vertex List ########\n")
        #     for v in lasso:
        #         # Write the output to the file
        #         f.write(f"state: {sigma_min_pl_name.vs[v]['name']} | val: {list(sigma_min_pl_name.vs[v]['val'])}\n")

        #     f.write("############################################################\n")

        #     f.write("\n######## Transition Profile ########\n")
        #     for e in sigma_min_pl_name.es():
        #         # Write the output to the file
        #         if sigma_min_pl_name.vs[e.source]['name'] in lasso and sigma_min_pl_name.vs[e.target]['name'] in lasso:
        #             f.write(f"{sigma_min_pl_name.vs[e.source]['name']}  --( {list(e['word'])} )-->  {sigma_min_pl_name.vs[e.target]['name']}\n")
        #     f.write("############################################################\n")

        #     f.write(f"LASSO: {lasso}")

        return True

    # init_vertex = 0
    # find_best_response(sigma_min_pl_name, pl_name, init_vertex)
    # find_cyc(sigma_min_pl_name,0)

    # for c in sigma_min_pl_name.clusters():
    #     print('CLUSTER', c)
    #     for n in range(1, len(c)+1):
    #         for subset in itertools.combinations(c,n):
    #             print(f'SUBSET: {subset}')
    #             S = sigma_min_pl_name.vs.select(subset)
    #             S_names = []
    #             S_colours = []
    #             for v in S:
    #                 S_colours.append(v['colour'][pl_name])
    #                 S_names.append(v['name'])

    #             # print(f'S_colours = {S_colours}')

    #             if min(S_colours) %2 == 0:
    #                 subg = sigma_min_pl_name.subgraph(S)

    #                 # print(subg)

    #                 if subg.is_connected() and len(subg.get_edgelist()) > 0:
    #                     # print('FOUND GOOD:', S)
    #                     # for s in S:
    #                     #     print(s)

    #                     '''find a cycle within the subgraph'''
    #                     cycle = subgraph_traversal(subg, S)
    #                     # print("CYCLE:", cycle)

    #                     '''build the path of the cycle in the subgraph'''
    #                     cycle_path, cycle_edges = get_cycle_path(cycle, subg, sigma_min_pl_name)

    #                     # print("CYCLE PATH:", cycle_path)

    #                     '''if the initial state is not part of the cycle, then we need to find the shortest prefix'''
    #                     if 0 not in S_names:
    #                         prefix, pref_edges = find_prefix_ynot(sigma_min_pl_name, cycle)
    #                         # print("LASSO:", prefix, cycle_path)
    #                         lasso = prefix[:-1] + cycle_path
    #                     else:
    #                         pref_edges = []
    #                         lasso = cycle_path

                        # for v in lasso:
                        #     print(sigma_min_pl_name.vs[v])

    #                     'convert to original state name'
    #                     ori_lasso = []
    #                     for v in lasso:
    #                         ori_lasso.append(sigma_min_pl_name.vs[v]['label'][1])
    #                         # ori_lasso.append(sigma_min_pl_name.vs[v]['name'])

    #                     # for v in lasso:
    #                     #     print(sigma_min_pl_name.vs[v])

    #                     print(f"BECAUSE {pl_name} can beneficially deviate by taking the following lasso: {lasso}")

    #                     print("\n\n######## Vertex List ########")
    #                     for v in lasso:
    #                         # print(v)
    #                         #if v['val'] is None:
    #                         #    v['val'] = []

    #                         print("state:", sigma_min_pl_name.vs[v]['name'], "| val:", list(sigma_min_pl_name.vs[v]['val']))

    #                     print("############################################################\n")

    #                     print("\n######## Transition Profile ########")
    #                     for e in sigma_min_pl_name.es():
    #                         if sigma_min_pl_name.vs[e.source]['name'] in lasso and sigma_min_pl_name.vs[e.target]['name'] in lasso:
    #                             print(sigma_min_pl_name.vs[e.source]['name'], " --(", list(e['word']), ")--> ",
    #                               sigma_min_pl_name.vs[e.target]['name'])
    #                     print("############################################################\n")

    #                     print(f"LASSO: {lasso}")

    #                     # Open the file in write mode
    #                     with open('arg/eve.txt', 'w') as f:
    #                         f.write("\n\n######## Vertex List ########\n")
    #                         for v in lasso:
    #                             # Write the output to the file
    #                             f.write(f"state: {sigma_min_pl_name.vs[v]['name']} | val: {list(sigma_min_pl_name.vs[v]['val'])}\n")

    #                         f.write("############################################################\n")

    #                         f.write("\n######## Transition Profile ########\n")
    #                         for e in sigma_min_pl_name.es():
    #                             # Write the output to the file
    #                             if sigma_min_pl_name.vs[e.source]['name'] in lasso and sigma_min_pl_name.vs[e.target]['name'] in lasso:
    #                                 f.write(f"{sigma_min_pl_name.vs[e.source]['name']}  --( {list(e['word'])} )-->  {sigma_min_pl_name.vs[e.target]['name']}\n")
    #                         f.write("############################################################\n")

    #                         f.write(f"LASSO: {lasso}")

    #                     return True





