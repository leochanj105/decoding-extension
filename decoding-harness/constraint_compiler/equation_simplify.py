"""Lightweight simplification of completion equations (equations.py).

    simplified = simplify_system(system)    # `system` itself is unchanged

Per branch, repeated until nothing changes:
- duplicate atoms are removed (the first occurrence is kept);
- an equality whose sides are identical is true and is removed;
- an equality of two ground terms with different values is false: the branch is removed;
- an equality of list structures is split: [h1 | t1] = [h2 | t2] becomes h1 = h2 and
  t1 = t2; [h | t] = [] is false; [h | t] = a ground list is split element-wise;
- equality substitution: v = t, where v is a projected (non-head) variable that does not
  occur in t, replaces v by t in every atom and removes the equality.
Per equation, a branch identical to an earlier one (same head, same set of atoms) is removed.

What is preserved: the head terms are never rewritten (only projected variables are
substituted), so head patterns, constants and repeated head variables stay; variable scope
stays per branch; domain guards are never removed: substitution rewrites a guard's term
(InDomain(k, v) becomes InDomain(k, t)), which keeps the same condition.
Each step replaces a conjunction by an equivalent one, so the least fixed point is unchanged.
"""

from .equations import Apply, Branch, Equation, EquationSystem, InDomain, StartsWith
from .source import Cons, Constant, Equal, Nil, Variable

_NOT_GROUND = object()


def simplify_system(system):
    return EquationSystem(tuple(simplify_equation(e) for e in system.equations))


def simplify_equation(equation):
    branches, seen = [], set()
    for branch in equation.branches:
        simplified = simplify_branch(branch)
        if simplified is None:
            continue
        key = (simplified.head, frozenset(simplified.atoms))
        if key not in seen:
            seen.add(key)
            branches.append(simplified)
    return Equation(equation.summary, equation.parameter_kinds, tuple(branches))


def simplify_branch(branch):
    """The simplified branch, or None if one of its conditions is false."""
    head_names = _names(branch.head)
    atoms = list(dict.fromkeys(branch.atoms))
    changed = True
    while changed:
        changed = False
        for i, atom in enumerate(atoms):
            if not isinstance(atom, Equal):
                continue
            outcome = _equality(atom, head_names)
            if outcome is None:
                continue
            kind, payload = outcome
            if kind == "false":
                return None
            rest = atoms[:i] + atoms[i + 1:]
            if kind == "true":
                atoms = rest
            elif kind == "split":
                atoms = atoms[:i] + payload + atoms[i + 1:]
            else:  # substitute
                name, term = payload
                atoms = [_substitute(a, name, term) for a in rest]
            atoms = list(dict.fromkeys(atoms))
            changed = True
            break
    used = set().union(*(_names(a) for a in atoms)) if atoms else set()
    return Branch(branch.head, tuple(atoms), tuple(sorted(used - head_names)))


def _equality(e, head_names):
    """None (keep), ("true", None), ("false", None), ("split", [Equal, ...]) or
    ("substitute", (name, term))."""
    left, right = e.left, e.right
    if left == right:
        return "true", None
    lv, rv = _ground_value(left), _ground_value(right)
    if lv is not _NOT_GROUND and rv is not _NOT_GROUND:
        return ("true", None) if lv == rv else ("false", None)
    for a, b in ((left, right), (right, left)):
        if isinstance(a, Cons):
            if isinstance(b, Cons):
                return "split", [Equal(a.head, b.head), Equal(a.tail, b.tail)]
            if isinstance(b, Nil):
                return "false", None
            if isinstance(b, Constant) and isinstance(b.value, tuple):
                if not b.value:
                    return "false", None
                return "split", [Equal(a.head, Constant(b.value[0], b.kind.element)),
                                 Equal(a.tail, Constant(b.value[1:], b.kind))]
    for a, b in ((left, right), (right, left)):
        if isinstance(a, Variable) and a.name not in head_names and a.name not in _names(b):
            return "substitute", (a.name, b)
    return None


def _ground_value(term):
    if isinstance(term, Constant):
        return term.value
    if isinstance(term, Nil):
        return ()
    if isinstance(term, Cons):
        head, tail = _ground_value(term.head), _ground_value(term.tail)
        if head is _NOT_GROUND or not isinstance(tail, tuple):
            return _NOT_GROUND
        return (head,) + tail
    return _NOT_GROUND


def _substitute(x, name, term):
    if isinstance(x, Variable):
        return term if x.name == name else x
    if isinstance(x, Cons):
        return Cons(_substitute(x.head, name, term), _substitute(x.tail, name, term))
    if isinstance(x, Apply):
        return Apply(x.relation, tuple(_substitute(a, name, term) for a in x.args))
    if isinstance(x, Equal):
        return Equal(_substitute(x.left, name, term), _substitute(x.right, name, term))
    if isinstance(x, InDomain):
        return InDomain(x.kind, _substitute(x.term, name, term))
    if isinstance(x, StartsWith):
        return StartsWith(_substitute(x.term, name, term), x.prefix)
    return x


def _names(x):
    """Variable names in a term, atom, or tuple of them."""
    if isinstance(x, Variable):
        return {x.name}
    if isinstance(x, Cons):
        return _names(x.head) | _names(x.tail)
    if isinstance(x, Apply):
        return _names(x.args)
    if isinstance(x, Equal):
        return _names(x.left) | _names(x.right)
    if isinstance(x, (InDomain, StartsWith)):
        return _names(x.term)
    if isinstance(x, tuple):
        return set().union(*(_names(t) for t in x)) if x else set()
    return set()
