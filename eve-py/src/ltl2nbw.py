# -*- coding: utf-8 -*-
r"""LTL -> nondeterministic Buchi automaton via the external `ltl2ba` tool.

The baseline translation (Gastin & Oddoux 2001). Edge labels are expanded
into explicit valuation words over the formula's alphabet; passing `words`
restricts that expansion to the letters that can actually occur in the arena
instead of enumerating all 2^|AP| of them, which matters because the theta_W
product is only ever synchronised against arena valuations.
"""

import subprocess as sp
from igraph import *
from utils import alpha2wordset,evalNBWedge

def ltl2nbw(ltl_fml,alphabets,words=None):

        r"""Translate an LTL formula to a nondeterministic Buchi automaton via ltl2ba.

        Runs the external `ltl2ba` binary (Gastin & Oddoux 2001) and parses its
        output into an igraph automaton whose edges carry explicit valuation
        words. `words` restricts that expansion to letters that can actually
        occur, avoiding the full 2^|AP| enumeration.

        This is the baseline construction; `-t` and `-m` route through
        `ltl2nbw_tight` for a tight or reduced automaton instead. Which one is
        used changes the product-lasso space and hence the reported optimum
        (Remark 1 in the paper), so the compact construction is part of the
        reproduction command rather than an optional extra.
        """
        lines = sp.Popen(['../ltl2ba/ltl2ba', '-f', '"%s"' % ltl_fml], stdout=sp.PIPE, stderr=sp.PIPE, encoding='utf8')

        out, err = lines.communicate()
        # `words` optionally restricts the explicit alphabet to the valuation
        # letters that can actually occur (e.g. the arena's reachable
        # valuations); by default the full 2^|AP| word set is enumerated.
        wordset = alpha2wordset(alphabets) if words is None else set(words)

        out = out.splitlines()
        NBW = Graph(directed=True)
        for line in out:
            line = line.split(" ")
            if line[0] =="state":
                if line[2]=="acc":
                    acc = True
                else:
                    acc = False
                try:
                    NBW.vs.find(label=line[1])
                except (KeyError,ValueError):
                    NBW.add_vertex(label=line[1],accepting=acc)

        edge_seen = set()
        for line in out:
            line = line.split(" ")
            if line[0] =="state":
                current_state = line[1]
            if line[0]=="<tr>":
                next_state = line[3]
                AP = str(line[1]).strip('[]').split(',')
                src = NBW.vs.find(label=current_state).index
                dst = NBW.vs.find(label=next_state).index
                if AP[0]=="True":
                    '''wildcard edge: add once, not once per word'''
                    key = (src, dst, frozenset(AP))
                    if key not in edge_seen:
                        edge_seen.add(key)
                        NBW.add_edge(src, dst, word=set(AP))
                    continue
                '''eval for each word'''
                for w in wordset:
                    if evalNBWedge(AP,w):
                        if len(w)==0:
                            w=set([''])
                        key = (src, dst, frozenset(w))
                        if key in edge_seen:
                            continue
                        edge_seen.add(key)
                        NBW.add_edge(src, dst, word=set(w))

        return NBW
        
def drawnbw(NBW):
    r"""Draw a nondeterministic Buchi automaton."""
    layout = NBW.layout("kamada_kawai")
    color_dict = {True:"green", False:"red"}
    # NBW.es['label'] = [word for word in NBW.es["word"]]
    for v in NBW.vs():
        v['color'] = color_dict[v['accepting']]
    for e in NBW.es():
        e['label'] = e['word']
    visual_style = {}
    visual_style['layout'] = layout
    visual_style['bbox'] = (600, 600)
    visual_style['margin'] = 80
    visual_style['vertex_label_dist'] = 2
    visual_style['autocurve'] = True
    # visual_style['vertex_label_dist']=2
    plot(NBW,**visual_style)