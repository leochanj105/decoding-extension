"""Completion queries: the set of legal remaining completion strings at a parser state.

    Query(outputs, text, condition) = { text[s] | s assigns the outputs, condition[s] holds }
    Residual(Q, w) = { suffix | w ++ suffix belongs to Q }
    a token w is allowed iff NonEmpty(Residual(Q, w))

completion_query builds Q directly from the prefixification of the active frame (its own
unknowns become the outputs, its suffix text the text) and, for each enclosing frame, the
inherited requirement's later binders (hoisted out of their Any into the outputs) and text
after the child. The condition is then lowered: scope resolution, guarded lookups to Row, and
operand checks; anything else raises LoweringError. optimize rewrites only the condition, by
equivalences over the outputs, so the string set is unchanged. Nothing is evaluated here.
"""

import re
from dataclasses import replace

from .grammar import is_lexical
from .ir import ENV, ENV_TABLES, After, And, Any, Concat, Const, Eq, HasKey, LetIn, Lookup, Match, NonEmpty, Or, Query, Ref, Residual, Row, StartsWith, Tuple, Unknown, Var
from .prefix import LeafItem, LiteralItem, PrefixState, SuffixConstraint, complete_condition, leaf_sequence, prefixify
from .summary import concat


class LoweringError(Exception):
    """The constraint is outside the supported fragment, or a conversion would be unsafe."""


_FIELDS = {
    Tuple: ("items",), Concat: ("parts",), And: ("conditions",), Or: ("conditions",), Match: ("text",),
    HasKey: ("table", "key"), Lookup: ("table", "key"), Row: ("table", "key", "value"),
    Eq: ("left", "right"), LetIn: ("value", "body"), Any: ("condition",),
    After: ("text", "prefix"), StartsWith: ("text", "prefix"),
}


def _map_children(expr, f):
    """`expr` with f applied to each child expression (Any's bound are declarations, kept)."""
    if isinstance(expr, (Const, Ref, Unknown, Var)):
        return expr
    if type(expr) not in _FIELDS:
        raise LoweringError(f"unsupported node {type(expr).__name__}: {expr!r}")
    changes = {}
    for name in _FIELDS[type(expr)]:
        value = getattr(expr, name)
        changes[name] = tuple(f(v) for v in value) if isinstance(value, tuple) else f(value)
    return replace(expr, **changes)


# Construction


def _parts(items, binders, rule):
    """Text parts for leaf_sequence items: each literal as a Const, each lexical leaf as its
    binder (matched by path)."""
    by_path = {u.path: u for u in binders}
    for item in items:
        if isinstance(item, LeafItem) and item.path not in by_path:
            raise LoweringError(f"no binder for leaf {item.path} of {rule!r}")
    return [Const(item.text) if isinstance(item, LiteralItem) else by_path[item.path] for item in items]


def _active(grammar, summaries, frame):
    """(prefixification of the active frame at its next leaf, its remaining text parts)."""
    summary = summaries.summary(frame.rule)
    if is_lexical(grammar, frame.rule):
        suffix = prefixify(grammar, summary, PrefixState({}, (), frame.scanned), frame.inherited)
        return suffix, [suffix.suffix_text]
    items = leaf_sequence(grammar, frame.rule, start=frame.position, offset=frame.offset)
    leaves = [item.path for item in items if isinstance(item, LeafItem)]
    if leaves:
        suffix = prefixify(grammar, summary, PrefixState(frame.completed, leaves[0], ""), frame.inherited)
    else:
        suffix = SuffixConstraint((), Const(True), complete_condition(grammar, summary, frame.completed, frame.inherited), Const(""))
    return suffix, _parts(items, suffix.unknowns, frame.rule)


def _binds(expr, name):
    """Whether some Any inside `expr` binds `name`."""
    found = []

    def visit(node):
        if isinstance(node, Any) and any(u.name == name for u in node.bound):
            found.append(node)
        return _map_children(node, visit)

    visit(expr)
    return bool(found)


def hoist(condition, binder, taken):
    """`condition` with `binder` (an inherited Unknown) removed from the Any that binds it, so
    that it becomes free. That Any must be reached through And/Any only and bind it exactly
    once; the name must not occur outside it, be bound again inside it, or be in `taken`."""
    if binder.name in {u.name for u in taken}:
        raise LoweringError(f"inherited binder {binder.name!r} has the name of another output")
    found = []

    def visit(expr, reachable):
        if isinstance(expr, Unknown) and expr.name == binder.name:
            found.append("free")
        if isinstance(expr, Any) and any(u.name == binder.name for u in expr.bound):
            found.append("hoistable" if reachable and expr.bound.count(binder) == 1 and not _binds(expr.condition, binder.name) else "bad")
            rest = tuple(u for u in expr.bound if u != binder)
            return Any(rest, expr.condition) if rest else expr.condition
        return _map_children(expr, lambda child: visit(child, reachable and isinstance(expr, (And, Any))))

    result = visit(condition, True)
    if found != ["hoistable"]:
        raise LoweringError(f"inherited binder {binder.name!r} is not bound exactly once by an Any reached through And/Any only")
    return result


def completion_query(grammar, summaries, state):
    """The lowered (not yet optimized) Query of the legal remaining completion strings at
    `state` (a next_token.ParseState). Its text is the active frame's remaining production,
    then each ancestor's production after the child it is in, innermost first: every
    unconsumed literal once, every lexical leaf as its binder."""
    suffix, texts = _active(grammar, summaries, state.stack[-1])
    outputs = suffix.unknowns
    condition = And((suffix.grammar_condition, suffix.semantic_condition))
    for parent, child in reversed(tuple(zip(state.stack, state.stack[1:]))):
        later = child.inherited.later  # the parent's leaves after the child, bound inside condition
        for binder in later:
            condition = hoist(condition, binder, outputs)
            outputs += (binder,)
        texts += _parts(leaf_sequence(grammar, parent.rule, start=parent.position + 1), later, parent.rule)
    return Query(outputs, concat(tuple(t for t in texts if t != Const(""))), lower(condition, outputs))


# Lowering: scope resolution, guarded lookups to Row, operand checks.


def _fresh(name, taken):
    new, k = name, 1
    while new in taken:
        k += 1
        new = f"{name}@{k}"
    taken.add(new)
    return new


def _table(expr):
    if not (isinstance(expr, Ref) and expr.name == ENV and expr.attr in ENV_TABLES):
        raise LoweringError(f"not an Env table: {expr!r}")
    return expr


def _text(expr, scope):
    """A string-valued term: a string Const, an Unknown in scope, or a Concat of these."""
    if isinstance(expr, Const) and isinstance(expr.value, str):
        return expr
    if isinstance(expr, Unknown):
        declared = scope.get(expr.name)
        if not (isinstance(declared, Unknown) and (declared.path, declared.part) == (expr.path, expr.part)):
            raise LoweringError(f"Unknown {expr.name!r} is neither an output nor bound by an Any")
        return declared
    if isinstance(expr, Concat):
        return concat(tuple(_text(part, scope) for part in expr.parts))
    raise LoweringError(f"not a text: {expr!r}")


def _scalar(expr, scope):
    """A hashable scalar term: a text, a scalar Const, or a converted temporary (Var)."""
    if isinstance(expr, Const) and isinstance(expr.value, (str, int, bool)):
        return expr
    if isinstance(expr, Ref) and expr.attr is None and isinstance(scope.get(expr.name), Var):
        return scope[expr.name]
    return _text(expr, scope)


def _key(expr, scope):
    if isinstance(expr, Tuple):
        return Tuple(tuple(_scalar(item, scope) for item in expr.items))
    return _scalar(expr, scope)


def _guards(condition):
    """The HasKey facts that a true lowered condition establishes, through And only."""
    if isinstance(condition, And):
        return set().union(*(_guards(c) for c in condition.conditions))
    if isinstance(condition, HasKey):
        return {condition}
    return set()


def _condition(expr, scope, facts, taken):
    if isinstance(expr, Const) and isinstance(expr.value, bool):
        return expr
    if isinstance(expr, And):
        lowered, known = [], set(facts)
        for c in expr.conditions:  # a conjunct may rely on the guards before it
            lowered.append(_condition(c, scope, frozenset(known), taken))
            known |= _guards(lowered[-1])
        return And(tuple(lowered))
    if isinstance(expr, Or):  # each branch sees only the facts from outside the Or
        return Or(tuple(_condition(c, scope, facts, taken) for c in expr.conditions))
    if isinstance(expr, Any):
        if not all(isinstance(u, Unknown) for u in expr.bound):
            raise LoweringError(f"Any binds something other than Unknowns: {expr!r}")
        bound = tuple(Unknown(_fresh(u.name, taken), u.path, u.part) for u in expr.bound)
        inner = {**scope, **{u.name: b for u, b in zip(expr.bound, bound)}}
        return Any(bound, _condition(expr.condition, inner, facts, taken))
    if isinstance(expr, LetIn):
        if not isinstance(expr.value, Lookup):
            raise LoweringError(f"LetIn of something other than a Lookup: {expr!r}")
        table, key = _table(expr.value.table), _key(expr.value.key, scope)
        if HasKey(table, key) not in facts:
            raise LoweringError(f"unguarded lookup: no HasKey({table!r}, {key!r}) before it")
        var = Var(_fresh(expr.name, taken))
        body = _condition(expr.body, {**scope, expr.name: var}, facts, taken)
        return Any((var,), And((Row(table, key, var), body)))
    if isinstance(expr, HasKey):
        return HasKey(_table(expr.table), _key(expr.key, scope))
    if isinstance(expr, Match):
        try:
            re.compile(expr.pattern)
        except re.error as error:
            raise LoweringError(f"bad pattern {expr.pattern!r}: {error}") from None
        return Match(expr.pattern, _text(expr.text, scope))
    if isinstance(expr, Eq):
        return Eq(_scalar(expr.left, scope), _scalar(expr.right, scope))
    raise LoweringError(f"unsupported condition {type(expr).__name__}: {expr!r}")


def lower(condition, outputs):
    """`condition` over the free `outputs`, lowered: every Any/LetIn binder gets a unique name,
    each guarded LetIn(t, Lookup(T, k), B) becomes Any(t, Row(T, k, t) and B), and every operand
    is checked. The result is well-typed and cannot raise. Raises LoweringError otherwise."""
    taken = {u.name for u in outputs}
    return _condition(condition, {u.name: u for u in outputs}, frozenset(), taken)


# Optimization of Query.condition. Every rewrite is an equivalence over the outputs, valid
# because the lowered atoms cannot raise and every binder name is unique.


def _normalize(expr):
    """Flatten And/Or and nested Any, drop units and repeated conjuncts or disjuncts."""
    expr = _map_children(expr, _normalize)
    if isinstance(expr, (And, Or)):
        unit = Const(isinstance(expr, And))
        items = []
        for c in expr.conditions:
            for item in (c.conditions if type(c) is type(expr) else (c,)):
                if item != unit and item not in items:
                    items.append(item)
        if len(items) < 2:
            return items[0] if items else unit
        return type(expr)(tuple(items))
    if isinstance(expr, Any):
        if isinstance(expr.condition, Any):
            return Any(expr.bound + expr.condition.bound, expr.condition.condition)
        return expr if expr.bound else expr.condition
    return expr


def _prenex(expr):
    """And(..., Any(X, B), ...) -> Any(X, And(..., B, ...)); never across Or."""
    expr = _map_children(expr, _prenex)
    if isinstance(expr, And) and any(isinstance(c, Any) for c in expr.conditions):
        bound = tuple(u for c in expr.conditions if isinstance(c, Any) for u in c.bound)
        return Any(bound, And(tuple(c.condition if isinstance(c, Any) else c for c in expr.conditions)))
    return expr


def _absorb(expr):
    """Drop HasKey(T, k) from an And that has Row(T, k, v)."""
    expr = _map_children(expr, _absorb)
    if isinstance(expr, And):
        rows = {(c.table, c.key) for c in expr.conditions if isinstance(c, Row)}
        return And(tuple(c for c in expr.conditions if not (isinstance(c, HasKey) and (c.table, c.key) in rows)))
    return expr


def _substitute(expr, old, new):
    return new if expr == old else _map_children(expr, lambda c: _substitute(c, old, new))


def _merge_rows(expr):
    """Any(X, And(... Row(T, k, v1) ... Row(T, k, v2) ...)) with v2 a Var in X: v2 := v1."""
    expr = _map_children(expr, _merge_rows)
    if isinstance(expr, Any) and isinstance(expr.condition, And):
        first = {}
        for c in expr.condition.conditions:
            if isinstance(c, Row) and isinstance(c.value, Var):
                v1 = first.setdefault((c.table, c.key), c.value)
                if c.value != v1 and c.value in expr.bound:
                    bound = tuple(u for u in expr.bound if u != c.value)
                    return Any(bound, _substitute(expr.condition, c.value, v1))
    return expr


def optimize(query):
    """The same Query with its condition rewritten to a fixpoint; outputs and text unchanged."""
    condition = query.condition
    while True:
        new = _normalize(_merge_rows(_absorb(_normalize(_prenex(_normalize(condition))))))
        if new == condition:
            return replace(query, condition=new)
        condition = new


def token_condition(query, token):
    """Whether `token` (a text expression, e.g. TokenChars, or a string) is allowed."""
    return NonEmpty(Residual(query, Const(token) if isinstance(token, str) else token))
