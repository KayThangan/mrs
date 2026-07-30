r"""SRML semantics: guarded-command evaluation and joint-action enumeration.

Turns the parsed guarded commands into the transition relation of the arena:
which commands are enabled at a valuation, what each one assigns, and which
joint actions are available at a state. The caches here (`_GUARD_EVAL_CACHE`,
`_ENV_TRANSITION_CACHE`, ...) exist because the same guard is re-evaluated
across every state of an arena that is exponential in the number of players,
which is the growth axis of the paper's agent-scaling suites.
"""

from itertools import product
import ast
from igraph import *
from subprocess import call

_UPDATE_ITEMS_CACHE = {}
_GUARD_EVAL_CACHE = {}
_ENV_TRANSITION_CACHE = {}
_LITERAL_ITEMS_CACHE = {}


def _update_items(update_blob):
    r"""Parse and cache one guarded command's assignment list."""
    cached = _UPDATE_ITEMS_CACHE.get(update_blob)
    if cached is not None:
        return cached
    items = list(eval(update_blob).items())
    _UPDATE_ITEMS_CACHE[update_blob] = items
    return items


def _module_cache_key(m):
    r"""Hashable cache key for a single module."""
    return (tuple(m[2]), tuple(m[4]))


def _mdl_cache_key(mdl):
    r"""Hashable cache key for a list of modules."""
    return tuple(_module_cache_key(m) for m in mdl)


def _valuation_key(s):
    r"""Hashable cache key for a valuation."""
    if s is None:
        return frozenset()
    return frozenset(s)


def _literal_items(atom):
    r"""Parse and cache a literal assignment blob."""
    if isinstance(atom, dict):
        return list(atom.items())

    cached = _LITERAL_ITEMS_CACHE.get(atom)
    if cached is not None:
        return cached
    items = list(ast.literal_eval(atom).items())
    _LITERAL_ITEMS_CACHE[atom] = items
    return items


'''returns set of init states'''
def productInit(mdl):
    r"""Enumerate the arena's initial states as the product of the modules' `init` blocks."""
    initSet=[]
    for m in mdl:
        for n in m[3]:
            initStates=[]
            for p in eval(n):
#                print p
                for q in p:
#                    print (">>"+q)
                    initStates.append(q)
            initSet.append(initStates) 
#    print ("initset: ", initSet)
    return jointEnabled(initSet)
                     
'''returns cartesian product/joint actions'''
def jointEnabled(action):
    r"""Cartesian product of the modules' enabled commands: the joint actions."""
    return product(*action)

'''returns list of variables that are true'''
def getValuation(s):
    r"""Turn an assignment set into the set of propositions true at that state."""
    invert_dict={}
    for var in s:
        for k, v in _literal_items(var):
            invert_dict[v] = invert_dict.get(v, [])
            invert_dict[v].append(k)
#    print (invert_dict.get(True))
    return (invert_dict.get(True))
    
'''returns guard evaluation wrt current state'''
def guardEval(s,mdl):
    r"""Commands enabled at a valuation, per module.

    Cached, because the same guard is re-evaluated at every state of an arena
    that is exponential in the number of players -- the growth axis of the
    agent-scaling suites.
    """
    cache_key = (_mdl_cache_key(mdl), _valuation_key(s))
    cached = _GUARD_EVAL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    enabled=[]
    for m in mdl:
#        print ('fstack',readGuard(m))
        commands=[]
        for u in m[4]:
#            print ('updates',u)
            for command in _update_items(u):
                gEvaluation = parse_rpn(s,command[1]['guard'])
#                print gEvaluation
                if gEvaluation:                
                    commands.append(command)
                    
        '''if no update command is enabled, then skip'''
        if len(commands)==0:
            enabled.append([(-1,merge_two_dicts({'guard':['true']},gSkip(s,m)))])
        else:
            enabled.append(commands)
    _GUARD_EVAL_CACHE[cache_key] = enabled
    return enabled

def envTransition(s,env):
    r"""Enabled commands of the `environment` module at a valuation (CGS inputs)."""
    cache_key = (_module_cache_key(env), _valuation_key(s))
    cached = _ENV_TRANSITION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    enabled=[]
    commands=[]
    for u in env[4]:
#            print ('updates',u)
        for command in _update_items(u):
            gEvaluation = parse_rpn(s,command[1]['guard'])
#                print gEvaluation
            if gEvaluation:                
                commands.append(command)
                
    '''if no update command is enabled, then skip'''
    if len(commands)==0:
        enabled.append([(-1,merge_two_dicts({'guard':['true']},gSkip(s,env)))])
    else:
        enabled.append(commands)
    _ENV_TRANSITION_CACHE[cache_key] = enabled
    return enabled
    
            
'''implements gskip'''
def gSkip(s,m):
    r"""Skip command: keep a module's controlled variables unchanged."""
    assignSkip={}
    for var in m[2]:
        '''if var is true in s'''        
        if var in s:
            assignSkip[var]=['true']
        else:
            assignSkip[var]=['false']
    return assignSkip
   
       
'''return dictionary contents without keys'''
def without_keys(d, keys):
    r"""Dictionary minus a set of keys."""
    return {k: v for k, v in d.items() if (k != keys)}
    
'''evaluate propositional formula (in: guard)'''
def parse_rpn(s,xprs):
    r"""Evaluate an RPN guard expression under a valuation."""
    stack = []
#    print s,xprs
    for l in xprs:
#        print ('L',l)
#        print ('stack: ',stack)
        if l in ['or', 'and', '->','<->']:
            l1 = stack.pop()
            l2 = stack.pop()
            if l=='or': result = l2 or l1
            if l=='and': result = l2 and l1
            if l=='->': result = l1 or (not l2)
            if l=='<->': result = (l1 or (not l2)) and ((not l1) or l2)
            stack.append(result)
        elif l=='!':
            l1 = stack.pop()
            result = (not l1)
            stack.append(result)
        elif l=='true':
            stack.append(True)
        elif l=='false':
            stack.append(False)
        else:
            try:
                if str(l) not in s:
#                    print (l,'IS FALSE')
                    stack.append(False)
                else:
#                    print (l,'is TRUE')
                    stack.append(True)
            except TypeError:
#                print (l,'IS FALSE')
                stack.append(False)
 
    return stack.pop()

def merge_two_dicts(x, y):
    """Given two dicts, merge them into a new dict as a shallow copy."""
    z = x.copy()
    z.update(y)
    return z
    
def drawM(M, cgsFlag):
    r"""Draw the arena."""
    layout = M.layout("kk")

    if cgsFlag:
        M.es["label"] = [direction for direction in M.es["direction"]]
    out = plot(M, layout=layout, bbox =(800,800), margin=40, color="white")
    out.save('arena.png')
    # Plot.__init__(M)
    # out.save('coba.png')

def updateLabM(M):
    r"""Relabel arena states as ('M-<index>', valuation) for use in product labels."""
    M.vs['label']=[('M-'+str(v.index),list(v['label'])) for v in M.vs]
