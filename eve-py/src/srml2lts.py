# -*- coding: utf-8 -*-
r"""SRML arena -> labelled transition system, for Concurrent Game Structures.

A CGS input has an explicit `environment` module holding the state variables;
the players' modules contribute actions, and the environment's guarded
commands give the deterministic transition function delta(s, a-vector). The
client-server (Dispatch Centre) benchmarks are the CGS family of the paper's
evaluation.

(Original file header: created Sun Jul 16 17:12:52 2017.)
"""

from parsrml import *
from srmlutil import *

'''translate SRML arena to LTS for Concurrent Games'''
def Arena2LTS(mdl):
    r"""Build the arena of a Concurrent Game Structure as a labelled transition
    system.

    The `environment` module holds the state variables and its guarded
    commands give the transition function delta(s, a-vector); the players'
    modules contribute the actions labelling each edge. Because delta is
    deterministic in the joint action, each edge of the downstream product
    projects onto exactly one arena transition, which is what makes the
    projection of a product lasso preserve its edge count.
    """
    M = Graph(directed=True)
    Q0 = set()
    Q = set()
    vertex_by_label = {}

    def _normalise_label(label):
        r"""Canonical form of a state label, so equal states share one vertex."""
        return [] if label is None else list(label)

    def _label_key(label):
        r"""Hashable key of a normalised label."""
        return frozenset(_normalise_label(label))

    def _add_vertex_once(label):
        r"""Add a state on first sight, returning the existing vertex otherwise."""
        label = _normalise_label(label)
        key = _label_key(label)
        if key in vertex_by_label:
            return vertex_by_label[key]
        M.add_vertex(label=label)
        idx = M.vcount() - 1
        vertex_by_label[key] = idx
        Q.add(key)
        return idx

    def _direction_from_update(updateCommand, state_label):
        r"""The joint action labelling a transition, read off the update command."""
        commands = []
        for k, v in updateCommand:
            updateCommand_noguard = without_keys(v, 'guard')
            for key, l in updateCommand_noguard.items():
                commands.append(str({key: parse_rpn(state_label, l)}))
        return getValuation(commands)

    def _env_next_label(state_label, direction):
        r"""Successor state under a joint action.

        The environment's guarded commands are the CGS transition function
        delta(s, a-vector), which is deterministic in the joint action -- the
        property that makes each product edge project onto exactly one arena
        transition.
        """
        state_label = _normalise_label(state_label)
        try:
            env_input = _normalise_label(direction) + state_label
            t = envTransition(env_input, environment[0])
        except TypeError:
            t = envTransition(state_label, environment[0])

        nextState = []
        if len(t) == 1:
            for k, v in without_keys(dict(t[0][0][1]), 'guard').items():
                nextState.append(str({k: parse_rpn(state_label, v)}))

        nextLabel = _normalise_label(getValuation(nextState))
        if direction is not None:
            if 'matching_pennies_player_1_var' in direction:
                nextLabel.append('matching_pennies_player_1_var')
            if 'matching_pennies_player_2_var' in direction:
                nextLabel.append('matching_pennies_player_2_var')
        return nextLabel

    '''get the (macro) state labelling from module arena'''
#    stateLabel = environment[0][2]
    check_init = 0
    for s in productInit(environment):
        label = getValuation(s)
        _add_vertex_once(label)
        '''add s0 to valuation table dict'''
        Q0.add(_label_key(label))
        check_init += 1
    
    '''init state can only be 1'''
    if check_init != 1:
        print("ERROR: Init state cannot be more than 1!!!")
        sys.exit()

    for d in productInit(mdl):
        direction = getValuation(d)
        nextLabel = _env_next_label(label, direction)
        _add_vertex_once(nextLabel)
        Q0.add(_label_key(nextLabel))


    prevQ = set()
    while prevQ != Q:
        prevQ = copy.copy(Q)
        for state in prevQ:
#            print state
            state_label = list(state)
            for updateCommand in jointEnabled(guardEval(state_label,mdl)):
#                print 'updateCommand', updateCommand
                direction = _direction_from_update(updateCommand, state_label)
                nextLabel = _env_next_label(state_label, direction)
#                print 'nextLabel', nextLabel
                if _label_key(nextLabel) not in Q:
                    _add_vertex_once(nextLabel)
                    
        '''
        maybe we can use faster method of adding edges just like in arena2kripke?
        '''
    edge_pairs = []
    edge_directions = []
    for currentState in M.vs:
        current_label = _normalise_label(currentState['label'])
#        print (currentState['label'],nextState['label'])
        for updateCommand in jointEnabled(guardEval(current_label,mdl)):
#            print updateCommand
            direction = _direction_from_update(updateCommand, current_label)
#            print direction
            nextLabel = _env_next_label(current_label, direction)
#            print nextLabel
            target = vertex_by_label.get(_label_key(nextLabel))
            if target is not None:
#                if direction not in valuation_table[frozenset(nextLabel)]:
#                    valuation_table[frozenset(nextLabel)].append(direction)
                edge_pairs.append((currentState.index, target))
                edge_directions.append(direction)
    if edge_pairs:
        M.add_edges(edge_pairs)
        M.es['direction'] = edge_directions
#    print valuation_table
                                    
    return M
