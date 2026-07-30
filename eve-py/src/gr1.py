# -*- coding: utf-8 -*-
r"""Syntactic recognition and parsing of the GR(1) fragment.

`is_gr1` decides whether a formula is in the recurrence fragment the paper
uses,

    AND_a G F alpha_a  ->  AND_g G F beta_g

with each alpha_a and beta_g propositional. This single predicate is what
places a run in the LTL--LTL, GR(1)--LTL or GR(1)--GR(1) case: `main` calls
it once on every player goal and once on the queried specification, and the
resulting pair is the "Case" column of the evaluation tables. Note that the
classification follows formula *shape*, so a query written as a bare
conjunction `(G F p) and (G F q)` is not a GR(1) implication and is handled
as an LTL query.

`parse_gr1` splits a recognised formula into its assumption and guarantee
lists for the monitor and game constructions; `strengthen_gr1` rewrites a
GR(1) implication into the equivalent formula used when the goal has to go
through the LTL automata route after all, so that both routes accept the
same language.
"""

import re


BOOL_OPS = {"!", "&&", "||", "->", "<->"}


def tokenize_formula(formula):
    r"""Tokenise an LTL formula string (operators, parentheses, identifiers)."""
    tokens = []
    i = 0
    while i < len(formula):
        c = formula[i]
        if c.isspace():
            i += 1
            continue
        if formula.startswith("<->", i):
            tokens.append("<->")
            i += 3
            continue
        if formula.startswith("->", i):
            tokens.append("->")
            i += 2
            continue
        if formula.startswith("&&", i):
            tokens.append("&&")
            i += 2
            continue
        if formula.startswith("||", i):
            tokens.append("||")
            i += 2
            continue
        if formula.startswith("[]", i):
            tokens.append("[]")
            i += 2
            continue
        if formula.startswith("<>", i):
            tokens.append("<>")
            i += 2
            continue
        if c in "()!":
            tokens.append(c)
            i += 1
            continue
        # identifier
        j = i
        while j < len(formula) and (formula[j].isalnum() or formula[j] == "_"):
            j += 1
        tokens.append(formula[i:j])
        i = j
    return tokens


def normalize_tokens(tokens):
    r"""Normalise operator spellings ([]/G, <>/F, and/&&, ...) to one form."""
    out = []
    for t in tokens:
        tl = t.lower()
        if tl == "and":
            out.append("&&")
        elif tl == "or":
            out.append("||")
        elif tl == "not":
            out.append("!")
        elif tl == "true":
            out.append("true")
        elif tl == "false":
            out.append("false")
        else:
            out.append(t)
    return out


def strip_outer_parens(tokens):
    r"""Remove redundant outermost parentheses from a token list."""
    while tokens and tokens[0] == "(" and tokens[-1] == ")":
        depth = 0
        ok = True
        for i, t in enumerate(tokens):
            if t == "(":
                depth += 1
            elif t == ")":
                depth -= 1
                if depth == 0 and i != len(tokens) - 1:
                    ok = False
                    break
        if ok:
            tokens = tokens[1:-1]
        else:
            break
    return tokens


def split_top_level(tokens, sep):
    r"""Split a token list on a separator at parenthesis depth zero."""
    parts = []
    depth = 0
    start = 0
    for i, t in enumerate(tokens):
        if t == "(":
            depth += 1
        elif t == ")":
            depth -= 1
        elif depth == 0 and t == sep:
            parts.append(tokens[start:i])
            start = i + 1
    parts.append(tokens[start:])
    return parts


def infix_to_rpn(tokens):
    r"""Shunting-yard conversion of a propositional token list to RPN."""
    prec = {"!": 4, "&&": 3, "||": 2, "->": 1, "<->": 0}
    assoc = {"!": "right", "&&": "left", "||": "left", "->": "right", "<->": "right"}
    out = []
    stack = []
    for t in tokens:
        if t in ("true", "false") or re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", t):
            out.append(t)
        elif t in prec:
            while stack and stack[-1] in prec:
                top = stack[-1]
                if (assoc[t] == "left" and prec[top] >= prec[t]) or (assoc[t] == "right" and prec[top] > prec[t]):
                    out.append(stack.pop())
                else:
                    break
            stack.append(t)
        elif t == "(":
            stack.append(t)
        elif t == ")":
            while stack and stack[-1] != "(":
                out.append(stack.pop())
            if stack and stack[-1] == "(":
                stack.pop()
        else:
            raise ValueError(f"Unknown token in boolean formula: {t}")
    while stack:
        out.append(stack.pop())
    return out


def eval_rpn(rpn, valuation):
    r"""Evaluate an RPN propositional formula under a valuation."""
    stack = []
    for t in rpn:
        if t == "true":
            stack.append(True)
        elif t == "false":
            stack.append(False)
        elif t == "!":
            if not stack:
                raise ValueError("Malformed RPN: missing operand for !")
            stack.append(not stack.pop())
        elif t in ("&&", "||", "->", "<->"):
            if len(stack) < 2:
                raise ValueError("Malformed RPN: missing operands for binary op")
            b = stack.pop()
            a = stack.pop()
            if t == "&&":
                stack.append(a and b)
            elif t == "||":
                stack.append(a or b)
            elif t == "->":
                stack.append((not a) or b)
            elif t == "<->":
                stack.append((a and b) or ((not a) and (not b)))
        else:
            stack.append(t in valuation)
    if len(stack) != 1:
        raise ValueError("Malformed RPN: stack has extra values")
    return stack[0]


def parse_gf_term(tokens):
    r"""Parse a single `G F <propositional>` conjunct.

    Rejects anything with a nested temporal operator: GR(1) requires the body
    of each GF to be a boolean combination of atomic propositions.
    """
    tokens = strip_outer_parens(tokens)
    if len(tokens) >= 2 and tokens[0] in ("[]", "G") and tokens[1] in ("<>", "F"):
        body = strip_outer_parens(tokens[2:])
        if not body:
            raise ValueError("Empty GF body")
        # GR(1) requires the GF body to be a boolean combination of APs (no temporal ops)
        for t in body:
            if t in ("G", "F", "X", "U", "[]", "<>"):
                raise ValueError("Temporal operator inside GF body")
        return infix_to_rpn(body)
    raise ValueError("Expected GF term in GR(1) formula")


def parse_gf_conjunction(tokens):
    r"""Parse a conjunction of `G F` terms into a list of RPN bodies."""
    tokens = strip_outer_parens(tokens)
    if not tokens or tokens == ["true"]:
        return []
    parts = split_top_level(tokens, "&&")
    return [parse_gf_term(p) for p in parts]


def parse_gr1(formula):
    r"""Parse a GR(1) formula into (assumptions, guarantees).

    Accepts AND_a G F alpha_a -> AND_g G F beta_g, the recurrence fragment
    the paper uses, and raises when the formula is not of that shape. An
    implication-free conjunction of GF terms is read as a vacuous-antecedent
    instance.
    """
    tokens = normalize_tokens(tokenize_formula(formula))
    tokens = strip_outer_parens(tokens)
    parts = split_top_level(tokens, "->")
    if len(parts) == 2:
        left, right = parts
    else:
        # Strict GR(1): require an explicit top-level implication A -> G.
        raise ValueError("GR(1) formula must be of the form A -> G (single top-level implication)")
    assumptions = parse_gf_conjunction(left)
    guarantees = parse_gf_conjunction(right)
    return assumptions, guarantees


def update_index(idx, formulas, valuation):
    r"""Advance a monitor index over a list of recurrence conjuncts.

    The monitor cycles through the conjuncts, moving on whenever the current
    one is satisfied; visiting index 0 infinitely often therefore witnesses
    that every conjunct recurs. This is the whole state of a GR(1) monitor,
    which is why it is polynomial where an LTL automaton would not be.
    """
    if not formulas:
        return 0
    if idx == 0:
        return 1
    if eval_rpn(formulas[idx - 1], valuation):
        return (idx + 1) % (len(formulas) + 1)
    return idx


def is_gr1(formula):
    r"""True when the formula is in the GR(1) recurrence fragment.

    Called once per player goal and once on the queried specification; the
    resulting pair is the fragment case (LTL--LTL, GR(1)--LTL, GR(1)--GR(1))
    that selects the construction, the punishment machinery and the exact
    lasso procedure. Classification is by formula shape, so a query written
    as `(G F p) and (G F q)` is not a GR(1) implication and is treated as an
    LTL query.
    """
    try:
        parse_gr1(formula)
        return True
    except Exception:
        return False


def _is_identifier(tok):
    r"""True when a token is an atomic proposition name."""
    return re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", tok) is not None


def rpn_to_infix(rpn):
    r"""Render an RPN formula back into infix syntax (for output and re-parsing)."""
    stack = []
    for t in rpn:
        if t in ("true", "false") or _is_identifier(t):
            stack.append(t)
        elif t == "!":
            if not stack:
                raise ValueError("Malformed RPN for infix conversion")
            a = stack.pop()
            stack.append(f"! ( {a} )")
        elif t in ("&&", "||", "->", "<->"):
            if len(stack) < 2:
                raise ValueError("Malformed RPN for infix conversion")
            b = stack.pop()
            a = stack.pop()
            stack.append(f"( {a} {t} {b} )")
        else:
            raise ValueError(f"Unknown token in RPN for infix conversion: {t}")
    if len(stack) != 1:
        raise ValueError("Malformed RPN for infix conversion: stack has extra values")
    return stack[0]


def strengthen_gr1(formula):
    """
    Enforce GR(1) assumptions (avoid vacuity) by turning:
        (GF a1 ^ ... ^ GF am) -> (GF g1 ^ ... ^ GF gn)
    into:
        GF a1 ^ ... ^ GF am ^ GF g1 ^ ... ^ GF gn
    Returns an LTL string using [] <> notation.
    """
    assumptions, guarantees = parse_gr1(formula)
    terms = list(assumptions) + list(guarantees)
    if not terms:
        return "true"
    gf_terms = []
    for t in terms:
        body = rpn_to_infix(t)
        gf_terms.append(f" [] <> ( {body} ) ")
    return " && ".join(gf_terms)
