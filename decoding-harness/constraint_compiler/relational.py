"""Relational token queries: completion queries (compact.py) without Any.

    lower_relational(Q)    Query(o, T, Any(X, And(atoms)))  ->  ProjectText(R, T')
    residual(Q', w)        Residual(Q', w) as ProjectText(Select(R, P), After(T', w))
    token_check(Q', w)     NonEmpty(Residual(Q', w)) as a Boolean over NonEmpty(Select(R, P))

R is a Join of Scans of Env tables, with single-column Selects pushed onto the scans. A
quantified variable becomes a column, and existence is projection: ProjectText exposes only
the columns its text uses, NonEmpty none. The token w is a tuple of one-character terms
(TokenChars or one-character Consts); it adds only the quantifier-free predicate P, built by
splitting StartsWith at the text's boundaries. R is never copied per token case.

lower_relational and residual preserve the remaining-string set; token_check's extra steps
(dropping the text, lifting token-only checks, pruning columns) preserve only the Boolean.
Shapes outside the supported fragment raise LoweringError naming the shape.
"""

import re

from .compact import LoweringError, _fresh, _map_children
from .ir import After, And, Any, Concat, Const, Eq, HasKey, IRError, Join, Match, Materialized, NonEmpty, Or, ProjectText, Query, Row, Scan, Select, StartsWith, TokenChar, Tuple, Unknown, Var
from .summary import concat

TRUE, FALSE = Const(True), Const(False)


# Symbols and substitution


def _map(node, f):
    """compact._map_children, with TokenChar as a leaf (token predicates contain them)."""
    return node if isinstance(node, TokenChar) else _map_children(node, f)


def _symbols(expr, found):
    """Adds every Unknown and Var in `expr` (free or bound, including Scan patterns)."""
    if isinstance(expr, (Unknown, Var)):
        found.add(expr)
    elif isinstance(expr, tuple):
        for item in expr:
            _symbols(item, found)
    elif hasattr(expr, "__dataclass_fields__") and not isinstance(expr, Const):
        for name in expr.__dataclass_fields__:
            _symbols(getattr(expr, name), found)
    return found


def _is_text(term):
    if isinstance(term, Const):
        return isinstance(term.value, str)
    if isinstance(term, Concat):
        return all(_is_text(p) for p in term.parts)
    if isinstance(term, After):
        return _is_text(term.text) and _is_text(term.prefix)
    return isinstance(term, (Unknown, TokenChar))


def _free(expr, symbol):
    """Whether `symbol` occurs free in `expr`."""
    if expr == symbol:
        return True
    if isinstance(expr, Any) and symbol in expr.bound:
        return False
    found = []
    _map(expr, lambda child: found.append(_free(child, symbol)) or child)
    return any(found)


def substitute(expr, mapping, taken=()):
    """`expr` with every free occurrence of each symbol in `mapping` replaced by its term,
    simultaneously (a replacement is never substituted again, so {s: r, r: s} swaps).
    Type-preserving: an Unknown takes only a text term, a Var only a Var or a non-string Const
    (IRError otherwise). Capture-avoiding: an Any that rebinds a symbol stops it there; an Any
    binding a symbol that occurs in a replacement is renamed fresh first (fresh names avoid
    `taken` and every name in `expr` and the terms). Concats are flattened."""
    for symbol, term in mapping.items():
        if isinstance(symbol, Unknown):
            ok = _is_text(term)
        else:
            ok = isinstance(term, Var) or (isinstance(term, Const) and not isinstance(term.value, str))
        if not ok:
            raise IRError(f"type mismatch: {symbol!r} := {term!r}")
    names = set(taken) | {s.name for s in _symbols((expr, tuple(mapping.values())), set())}
    in_terms = _symbols(tuple(mapping.values()), set())

    def fresh(symbol):
        name = _fresh(symbol.name, names)
        return Unknown(name, symbol.path, symbol.part) if isinstance(symbol, Unknown) else Var(name)

    def visit(node, m):
        if isinstance(node, (Unknown, Var)):
            return m.get(node, node)
        if isinstance(node, Any):
            renames = {b: fresh(b) for b in node.bound if b in in_terms}
            body = visit(node.condition, renames) if renames else node.condition
            inner = {s: t for s, t in m.items() if s not in node.bound}
            return Any(tuple(renames.get(b, b) for b in node.bound), visit(body, inner))
        if isinstance(node, Concat):
            return concat(tuple(visit(p, m) for p in node.parts))
        return _map(node, lambda child: visit(child, m))

    return visit(expr, dict(mapping))


# Texts and predicates. `facts` are atoms that hold on every row of R.


def _text(term, facts):
    """C1: flatten, drop "", merge adjacent string Consts. A1: After(x, "") -> x.
    C2: p ++ After(N, p) -> N when StartsWith(N, p) is a fact."""
    if isinstance(term, After):
        text, prefix = _text(term.text, facts), _text(term.prefix, facts)
        return text if prefix == Const("") else After(text, prefix)
    if not isinstance(term, Concat):
        return term
    out = []
    for part in _split_text(concat(tuple(_text(p, facts) for p in term.parts))):
        if part == Const(""):
            continue
        if (isinstance(part, After) and isinstance(part.prefix, Const) and StartsWith(part.text, part.prefix) in facts
                and out and isinstance(out[-1], Const) and out[-1].value.endswith(part.prefix.value)):
            value = out.pop().value
            head = value[: len(value) - len(part.prefix.value)]
            if head:
                out.append(Const(head))
            part = part.text
        if isinstance(part, Const) and out and isinstance(out[-1], Const):
            out[-1] = Const(out[-1].value + part.value)
        else:
            out.append(part)
    return concat(tuple(out))


def _starts(parts, w):
    """StartsWith(concat(parts), concat(w)) as a quantifier-free predicate.
    P1: an empty token holds. P2: a literal head becomes character equalities. P3: any other
    head h splits by |h| = k < n (h equals the first k token characters, the rest continues
    the token) or |h| >= n (h starts with the whole token). No variable is introduced."""
    if not w:
        return TRUE
    if not parts:
        return FALSE
    head, rest = parts[0], parts[1:]
    if isinstance(head, Const):
        a = head.value
        checks = tuple(Eq(w[i], Const(a[i])) for i in range(min(len(w), len(a))))
        return And(checks + ((_starts(rest, w[len(a):]),) if len(w) > len(a) else ()))
    cases = tuple(And((Eq(head, concat(w[:k])), _starts(rest, w[k:]))) for k in range(len(w))) if rest else ()
    return Or(cases + (StartsWith(head, concat(w)),))


def _refuted(column, value, facts):
    """E1: a fact Match(pattern, column) rejects the constant `value`."""
    return any(isinstance(f, Match) and f.text == column and re.fullmatch(f.pattern, value) is None for f in facts)


def _predicate(p, facts):
    """Simplifies a predicate bottom-up (A2, E1, E2, C1 and constant folding)."""
    if isinstance(p, (And, Or)):
        unit, zero = (TRUE, FALSE) if isinstance(p, And) else (FALSE, TRUE)
        items = []
        for c in p.conditions:
            c = _predicate(c, facts)
            for item in c.conditions if type(c) is type(p) else (c,):
                if item == zero:
                    return zero
                if item != unit and item not in items:
                    items.append(item)
        if isinstance(p, And):  # E2: X = "" fixes X in the other conjuncts
            for item in items:
                if isinstance(item, Eq) and isinstance(item.left, Unknown) and item.right == Const(""):
                    others = tuple(i for i in items if i is not item)
                    if any(_free(o, item.left) for o in others):
                        return _predicate(And((item, substitute(And(others), {item.left: Const("")}))), facts)
        if len(items) < 2:
            return items[0] if items else unit
        return type(p)(tuple(items))
    if isinstance(p, Eq):
        left, right = _text(p.left, facts), _text(p.right, facts)
        if isinstance(left, After) and StartsWith(left.text, left.prefix) in facts:  # A2
            left, right = left.text, _text(concat((left.prefix, right)), facts)
        if isinstance(left, Const) and isinstance(right, Const):
            return Const(left == right)
        if isinstance(right, Const) and isinstance(right.value, str) and _refuted(left, right.value, facts):
            return FALSE
        return Eq(left, right)
    if isinstance(p, StartsWith):
        text, prefix = _text(p.text, facts), _text(p.prefix, facts)
        if prefix == Const(""):
            return TRUE
        if isinstance(text, After) and StartsWith(text.text, text.prefix) in facts:  # A2
            text, prefix = text.text, _text(concat((text.prefix, prefix)), facts)
        return StartsWith(text, prefix)
    if isinstance(p, Match):
        text = _text(p.text, facts)
        return Const(re.fullmatch(p.pattern, text.value) is not None) if isinstance(text, Const) else Match(p.pattern, text)
    return p


# Relations


def _columns(relation):
    """The columns a relation supplies."""
    if isinstance(relation, Scan):
        return {c for c in relation.pattern if isinstance(c, (Unknown, Var))}
    if isinstance(relation, (Select, Materialized)):
        return _columns(relation.relation)
    return set().union(*(_columns(r) for r in relation.relations))


def _facts(relation):
    """The atoms that hold on every row: the conjuncts of every Select in a relation built
    by lower_relational (no Select there has a disjunction)."""
    if isinstance(relation, Scan):
        return set()
    if isinstance(relation, Join):
        return set().union(*(_facts(r) for r in relation.relations))
    if isinstance(relation, Materialized):
        return _facts(relation.relation)
    p = relation.predicate
    own = set(p.conditions) if isinstance(p, And) else {p}
    return {a for a in own if not isinstance(a, Or)} | _facts(relation.relation)


def _conjuncts(p):
    return p.conditions if isinstance(p, And) else () if p == TRUE else (p,)


def select(relation, predicate):
    """Select(relation, predicate) with pushdown (PD): a conjunct c that mentions columns, all
    of them supplied by one member S of a Join, moves onto the first such S; the other
    conjuncts stay above the Join:  Select(Join(S, R), c and P) -> Select(Join(Select(S, c), R), P)."""
    rest = []
    if isinstance(relation, Join):
        members = list(relation.relations)
        for c in _conjuncts(predicate):
            used = _symbols(c, set())
            target = next((i for i, m in enumerate(members) if used and used <= _columns(m)), None)
            if target is None:
                rest.append(c)
            elif isinstance(members[target], Select):
                inner = members[target]
                members[target] = Select(inner.relation, And(_conjuncts(inner.predicate) + (c,)))
            else:
                members[target] = Select(members[target], c)
        relation = Join(tuple(members))
    else:
        rest = list(_conjuncts(predicate))
    if not rest:
        return relation
    return Select(relation, rest[0] if len(rest) == 1 else And(tuple(rest)))


def prune(relation, used):
    """N3: a column that appears exactly once across all Scan patterns and is not in `used`
    (the predicates' and the output text's columns) becomes None. A column that appears twice
    is an equality (a join, or e.g. Scan(F, (t, name, t))) and is kept. A Materialized
    relation is left unchanged; each of its columns counts once."""
    counts = {}

    def count(r):
        if isinstance(r, Materialized):
            for c in _columns(r):
                counts[c] = counts.get(c, 0) + 1
        elif isinstance(r, Scan):
            for c in r.pattern:
                if isinstance(c, (Unknown, Var)):
                    counts[c] = counts.get(c, 0) + 1
        elif isinstance(r, Select):
            used.update(_symbols(r.predicate, set()))
            count(r.relation)
        else:
            for m in r.relations:
                count(m)

    used = set(used)
    count(relation)
    drop = {c for c, k in counts.items() if k == 1 and c not in used}

    def rebuild(r):
        if isinstance(r, Materialized):
            return r
        if isinstance(r, Scan):
            return Scan(r.table, tuple(None if c in drop else c for c in r.pattern))
        if isinstance(r, Select):
            return Select(rebuild(r.relation), r.predicate)
        return Join(tuple(rebuild(m) for m in r.relations))

    return rebuild(relation)


# Precomputation boundaries (used by precompute.py)


def independent_relations(relation):
    """The maximal token-independent Join and Select subtrees of `relation`, top-down. A
    subtree is token-independent when it contains no TokenChar (the token is the only external
    input; context parameters are fixed per Continuation) and each Select inside it uses only
    columns bound by Scans inside that Select. A bare Scan is not returned (execute already
    caches it)."""

    def independent(r):
        if any(True for _ in _token_chars(r)):
            return False
        return all(_symbols(s.predicate, set()) <= _columns(s.relation) for s in _selects(r))

    if isinstance(relation, Scan):
        return []
    if independent(relation):
        return [relation]
    if isinstance(relation, Join):
        return [s for m in relation.relations for s in independent_relations(m)]
    if isinstance(relation, Select):
        return independent_relations(relation.relation)
    return []


def _selects(r):
    if isinstance(r, Select):
        yield r
        yield from _selects(r.relation)
    elif isinstance(r, Join):
        for m in r.relations:
            yield from _selects(m)


def _token_chars(expr):
    if isinstance(expr, TokenChar):
        yield expr
    elif isinstance(expr, tuple):
        for item in expr:
            yield from _token_chars(item)
    elif hasattr(expr, "__dataclass_fields__") and not isinstance(expr, Const):
        for name in expr.__dataclass_fields__:
            yield from _token_chars(getattr(expr, name))


def with_boundaries(query, subtrees):
    """`query` (ProjectText) with each relation subtree in `subtrees` wrapped in Materialized."""
    subtrees = set(subtrees)

    def wrap(r):
        if r in subtrees:
            return Materialized(r)
        if isinstance(r, Join):
            return Join(tuple(wrap(m) for m in r.relations))
        if isinstance(r, Select):
            return Select(wrap(r.relation), r.predicate)
        return r

    return ProjectText(wrap(query.relation), query.text)


# Lowering a completion query


def _key_parts(atom):
    return atom.key.items if isinstance(atom.key, Tuple) else (atom.key,)


def _change_of_variables(atoms, text, symbols, taken):
    """L1: a text symbol s that occurs in keys only as p ++ s (p one constant string) gets a
    fresh column N; s := After(N, p) everywhere; StartsWith(N, p) becomes a fact."""
    keys = [part for a in atoms if isinstance(a, (Row, HasKey)) for part in _key_parts(a)]
    mapping, facts = {}, []
    for s in symbols:
        if not isinstance(s, Unknown):
            continue
        composite = [k for k in keys if isinstance(k, Concat) and s in _symbols(k, set())]
        alone = s in keys
        if not composite:
            continue
        prefixes = set()
        for k in composite:
            head = concat(k.parts[:-1])
            if k.parts[-1] != s or not (isinstance(head, Const) and isinstance(head.value, str)):
                raise LoweringError(f"composite key term {k!r}: only a constant prefix before one symbol is supported")
            prefixes.add(head.value)
        if alone or len(prefixes) > 1:
            raise LoweringError(f"conflicting change of variables for {s.name!r}: keys use it alone or with different prefixes")
        p = Const(prefixes.pop())
        column = Unknown(_fresh(f"{s.name}_full", taken), s.path, "whole")
        mapping[s] = After(column, p)
        facts.append(StartsWith(column, p))
    if not mapping:
        return atoms, text, (), set()
    folded = tuple(facts)
    atoms = tuple(_predicate(a, folded) if not isinstance(a, (Row, HasKey)) else a for a in substitute(And(atoms), mapping, taken).conditions)
    atoms = tuple(_fold_key(a, folded) for a in atoms)
    text = _text(substitute(text, mapping, taken), folded)
    for s in mapping:  # each eliminated suffix symbol is gone
        if _free(And(atoms), s) or _free(text, s):
            raise LoweringError(f"{s.name!r} remains after the change of variables")
    return atoms, text, folded, set(mapping)


def _fold_key(atom, facts):
    if not isinstance(atom, (Row, HasKey)):
        return atom
    parts = tuple(_text(p, facts) for p in _key_parts(atom))
    key = Tuple(parts) if isinstance(atom.key, Tuple) else parts[0]
    return Row(atom.table, key, atom.value) if isinstance(atom, Row) else HasKey(atom.table, key)


def lower_relational(query):
    """ProjectText(R, T') for an optimized completion Query whose condition is one conjunctive
    query, Any(X, And(atoms)) or And(atoms). Set-preserving. Raises LoweringError for the
    unsupported shapes: a disjunction or nested quantifier, a composite key term, a
    conflicting change of variables, or a symbol in no table key (not range-restricted)."""
    if not isinstance(query, Query):
        raise LoweringError(f"not a Query: {query!r}")
    condition, bound = query.condition, ()
    if isinstance(condition, Any):
        condition, bound = condition.condition, condition.bound
    atoms = _conjuncts(condition)
    for a in atoms:
        if isinstance(a, (Or, Any)):
            raise LoweringError(f"{type(a).__name__} inside the conjunctive query: {a!r}")
        if not isinstance(a, (Row, HasKey, Match, Eq, StartsWith)):
            raise LoweringError(f"unsupported atom {a!r}")
    taken = {s.name for s in _symbols((query, condition), set())}
    atoms, text, facts, replaced = _change_of_variables(atoms, query.text, query.outputs + bound, taken)

    scans, predicates = [], list(facts)
    for a in atoms:
        if isinstance(a, (Row, HasKey)):
            parts = _key_parts(a)
            for part in parts:
                if not (isinstance(part, (Unknown, Var)) or (isinstance(part, Const) and not isinstance(part.value, (list, dict)))):
                    raise LoweringError(f"composite key term {part!r}: only a constant prefix before one symbol is supported")
            scans.append(Scan(a.table, parts + ((a.value,) if isinstance(a, Row) else (None,))))
        else:
            predicates.append(a)
    columns = set().union(*(_columns(s) for s in scans)) if scans else set()
    loose = (_symbols((text, tuple(predicates)), set()) | set(query.outputs) | set(bound)) - replaced - columns
    if loose:
        raise LoweringError(f"not range-restricted: {sorted(s.name for s in loose)} occur in no table key")
    relation = scans[0] if len(scans) == 1 else Join(tuple(scans))
    return ProjectText(select(relation, And(tuple(predicates)) if predicates else TRUE), text)


# The token


def _token(w):
    if not all(isinstance(c, TokenChar) or (isinstance(c, Const) and isinstance(c.value, str) and len(c.value) == 1) for c in w):
        raise LoweringError(f"a token must be a tuple of one-character terms: {w!r}")
    return tuple(w)


def _split_text(text):
    return list(text.parts) if isinstance(text, Concat) else [] if text == Const("") else [text]


def _token_predicate(relation, text, w):
    facts = _facts(relation)
    return _predicate(_starts(_split_text(text), w), facts)


def residual(query, w):
    """S1: Residual(ProjectText(R, T), w) = ProjectText(Select(R, StartsWith(T, w)), After(T, w)),
    with the predicate simplified. Preserves the remaining-string set."""
    w = _token(w)
    predicate = _token_predicate(query.relation, query.text, w)
    return ProjectText(select(query.relation, predicate), _text(After(query.text, concat(w)), _facts(query.relation)))


def token_check(query, w):
    """NonEmpty(Residual(query, w)) as a Boolean. N1: the residual text is dropped. N2: the
    conjuncts that mention no column are lifted out of NonEmpty. N3: unused columns pruned."""
    w = _token(w)
    predicate = _token_predicate(query.relation, query.text, w)
    lifted = tuple(c for c in _conjuncts(predicate) if not _symbols(c, set()))
    rest = tuple(c for c in _conjuncts(predicate) if c not in lifted)
    if predicate == FALSE:
        return FALSE
    rest_predicate = rest[0] if len(rest) == 1 else And(rest) if rest else TRUE
    used = _symbols(rest_predicate, set())
    check = NonEmpty(prune(select(query.relation, rest_predicate), used))
    return And(lifted + (check,)) if lifted else check
