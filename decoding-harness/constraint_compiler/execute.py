"""Direct evaluation of relational token checks, with lazy reuse across tokens.

    prepared = prepare(check, env, context, length)    once per (check, Env snapshot, context, length)
    accepted = accepts(prepared, token)                once per token of that length
    prepare(..., caches=shared)                        several checks share one cache dictionary

`length` is explicit: the number of token characters the check was built for (TokenChar(0)
.. TokenChar(length - 1)). It is not inferred from the TokenChars that survive in the
check, since simplification may remove some or all of them.

`check` is a Boolean over relations, as relational.token_check builds it: Const, And, Or,
token-only atoms, NonEmpty(relation), with relations made of Scan, Join and Select.

prepare
    Fixes the Env (an Env is already an immutable snapshot: its tables are copied and wrapped
    read-only). Replaces each context parameter Ref(name) with Const(context[name]); keeps the
    token characters TokenChar(0 .. length - 1), the columns (Unknown, Var) and the relational structure.
    Removes Materialized markers (precomputation boundaries; the relation stays as is).
    Folds an operator whose operands are all constants (evaluation errors are left to run
    time) and Boolean constants in And/Or without skipping an operand that would have run
    before the constant decided the result. HasKey/Lookup/Row are not folded.
    Rejects an unresolved parameter, a column outside any relation, a relation inside a
    predicate (a correlated subquery), a Select predicate using a column its relation does
    not bind, and any other unsupported node, with LoweringError.

accepts
    Interprets the operators directly. Scan: the table's records, matching the pattern
    (constants and repeated columns must agree). Select: the records of its relation for
    which the predicate holds. Join: the members in query-tree order, nested; a record pair
    is merged only when the columns they share agree. NonEmpty: stops at the first record.
    And/Or: left to right, short-circuiting. Records map column symbols (not names) to
    values; they are never mutated after being produced.

Lazy reuse
    A relation whose only external dependencies (the token characters; columns it binds
    itself do not count) are none gets a Cache in the prepared check: a buffer of produced
    records, one suspended producer, an exhausted flag. Each consumer reads through its own
    cursor: buffered records first, then the shared producer advanced one record at a time
    (each one buffered), then end of stream. The producer runs without a token, so it cannot
    capture token bindings; an early success leaves it suspended for later tokens. Equal
    relation nodes share one cache. Checks prepared with the same `caches` dictionary (the
    same Env and context: one mask.Continuation) also share their caches: a cache is created
    only for a relation that has none there yet.

A correctness and reuse baseline: a cache may eventually buffer a whole join.
"""

from dataclasses import dataclass, field

from .compact import LoweringError, _map_children
from .evaluate import EvalError, check_bool, eval_expr
from .ir import ENV, And, Const, Env, HasKey, Join, Lookup, Materialized, NonEmpty, Or, Ref, Row, Scan, Select, TokenChar, Unknown, Var
from .relational import _symbols

_RELATIONS = (Scan, Join, Select)

# Optional profiling counters (bench_masks.py). None in normal runs; when a
# collections.Counter, evaluation increments: scan_rows (base-table records visited),
# select_predicates, join_pairs (candidate record pairs a join examines), produced_cached
# and produced_token (records a producer yields, without / with a token), cache_appends,
# cache_reads (records read through cursors; replayed = cache_reads - cache_appends).
STATS = None


@dataclass
class Cache:
    producer: object  # the suspended generator of records, run without a token
    buffer: list = field(default_factory=list)
    exhausted: bool = False
    error: Exception = None  # a producer that raised is not exhausted: every reader re-raises


@dataclass
class Prepared:
    check: object  # the specialized check
    length: int  # the number of token characters
    env: Env
    caches: dict  # relation node -> Cache


# Specialization


def _nodes(expr, kinds):
    """Every node of the given types in `expr` (dataclass fields and tuples, recursively)."""
    if isinstance(expr, kinds):
        yield expr
    if isinstance(expr, tuple):
        for item in expr:
            yield from _nodes(item, kinds)
    elif hasattr(expr, "__dataclass_fields__") and not isinstance(expr, Const):
        for name in expr.__dataclass_fields__:
            yield from _nodes(getattr(expr, name), kinds)


def _specialize(node, context, length):
    if node is None or isinstance(node, (Const, Unknown, Var)):
        return node
    if isinstance(node, TokenChar):
        if not 0 <= node.index < length:
            raise LoweringError(f"token character outside the {length}-character token: {node!r}")
        return node
    if isinstance(node, Ref):
        if node.name == ENV:
            return node
        if node.attr is None and node.name in context:
            return Const(context[node.name])
        raise LoweringError(f"unresolved parameter {node!r}")
    if isinstance(node, Materialized):
        return _specialize(node.relation, context, length)
    if isinstance(node, Scan):
        return Scan(_specialize(node.table, context, length), tuple(_specialize(p, context, length) for p in node.pattern))
    if isinstance(node, Join):
        return Join(tuple(_specialize(m, context, length) for m in node.relations))
    if isinstance(node, Select):
        return Select(_specialize(node.relation, context, length), _specialize(node.predicate, context, length))
    if isinstance(node, NonEmpty):
        return NonEmpty(_specialize(node.items, context, length))
    return _fold(_map_children(node, lambda child: _specialize(child, context, length)))


def _fold(node):
    if isinstance(node, (And, Or)):
        unit, zero = (Const(True), Const(False)) if isinstance(node, And) else (Const(False), Const(True))
        items = []
        for c in node.conditions:
            if c == zero:  # decides the result; the operands before it still run first
                return type(node)(tuple(items) + (zero,)) if items else zero
            if c != unit:
                items.append(c)
        return items[0] if len(items) == 1 else type(node)(tuple(items)) if items else unit
    if isinstance(node, (HasKey, Lookup, Row)):
        return node
    children = []
    _map_children(node, lambda child: children.append(child) or child)
    if children and all(isinstance(c, Const) for c in children):
        try:
            return Const(eval_expr(node, None, {}, _no_symbol))
        except EvalError:
            return node  # raised again if evaluation reaches it
    return node


def _no_symbol(expr):
    raise EvalError(f"no value for {expr!r} here")


# Validation and caches


def _check(expr, caches):
    """Validates the Boolean part; registers a Cache for each relation with no dependencies."""
    if isinstance(expr, Const):
        return
    if isinstance(expr, (And, Or)):
        for c in expr.conditions:
            _check(c, caches)
    elif isinstance(expr, NonEmpty):
        _relation(expr.items, caches)
    else:
        if any(True for _ in _nodes(expr, _RELATIONS + (NonEmpty,))):
            raise LoweringError(f"a relation inside an atom is not supported: {expr!r}")
        if _symbols(expr, set()):
            raise LoweringError(f"a column outside any relation: {expr!r}")


def _relation(node, caches):
    """(columns bound by `node`, its external dependencies: the TokenChars it uses)."""
    if isinstance(node, Scan):
        if not (isinstance(node.table, Ref) and node.table.name == ENV):
            raise LoweringError(f"a Scan reads an Env table: {node!r}")
        for p in node.pattern:
            if not (p is None or isinstance(p, (Const, Unknown, Var))):
                raise LoweringError(f"a pattern item is a constant, a column, or None: {p!r}")
        columns, deps = {p for p in node.pattern if isinstance(p, (Unknown, Var))}, set()
    elif isinstance(node, Join):
        columns, deps = set(), set()
        for member in node.relations:
            c, d = _relation(member, caches)
            columns |= c
            deps |= d
    elif isinstance(node, Select):
        columns, deps = _relation(node.relation, caches)
        if any(True for _ in _nodes(node.predicate, _RELATIONS + (NonEmpty,))):
            raise LoweringError(f"a relation inside a predicate (correlated subquery) is not supported: {node.predicate!r}")
        loose = _symbols(node.predicate, set()) - columns
        if loose:
            raise LoweringError(f"the predicate uses columns its relation does not bind: {sorted(s.name for s in loose)}")
        deps = deps | set(_nodes(node.predicate, TokenChar))
    else:
        raise LoweringError(f"not a relation: {node!r}")
    if not deps:
        caches.setdefault(node, None)
    return columns, deps


def prepare(check, env, context, length, caches=None):
    if not (isinstance(length, int) and length >= 0):
        raise LoweringError(f"the token length is a non-negative integer: {length!r}")
    if not isinstance(env, Env):
        raise LoweringError(f"not an Env: {env!r}")
    check = _specialize(check, dict(context), length)
    found = {}
    _check(check, found)
    caches = {} if caches is None else caches
    prepared = Prepared(check, length, env, caches)
    for node in found:
        if node not in caches:
            caches[node] = Cache(_produce(node, prepared, None))
    return prepared


def fill(cache):
    """Produces every record of a cache now (precomputation). Errors propagate."""
    for _ in _cursor(cache):
        pass


# Evaluation


def accepts(prepared, token):
    if not (isinstance(token, str) and len(token) == prepared.length):
        raise EvalError(f"this check takes a {prepared.length}-character token: {token!r}")
    return _holds(prepared.check, prepared, token)


def _holds(expr, prepared, token):
    if isinstance(expr, And):
        return all(_holds(c, prepared, token) for c in expr.conditions)
    if isinstance(expr, Or):
        return any(_holds(c, prepared, token) for c in expr.conditions)
    if isinstance(expr, NonEmpty):
        for _ in _records(expr.items, prepared, token):
            return True  # the first record is enough; caches stay suspended
        return False
    return check_bool(_value(expr, {}, prepared.env, token), expr)


def _value(expr, record, env, token):
    def text_of(e):
        if isinstance(e, TokenChar):
            if token is None:
                raise EvalError(f"{e!r} in a cached relation")
            return token[e.index]
        return record[e]

    return eval_expr(expr, env, {}, text_of)


def _records(node, prepared, token):
    cache = prepared.caches.get(node)
    return _cursor(cache) if cache is not None else _produce(node, prepared, token)


def _cursor(cache):
    """An independent reader: replay the buffer, then advance the shared producer."""
    i = 0
    while True:
        if i < len(cache.buffer):
            if STATS is not None:
                STATS["cache_reads"] += 1
            yield cache.buffer[i]
            i += 1
        elif cache.exhausted:
            return
        else:
            _advance(cache)


def _advance(cache):
    if cache.error is not None:
        raise cache.error
    try:
        cache.buffer.append(next(cache.producer))
        if STATS is not None:
            STATS["cache_appends"] += 1
    except StopIteration:
        cache.exhausted = True
    except Exception as error:
        cache.error = error
        raise


def _produce(node, prepared, token):
    if isinstance(node, Scan):
        table = _value(node.table, {}, prepared.env, token)
        for key, value in table.items():
            if STATS is not None:
                STATS["scan_rows"] += 1
            record = _match(node.pattern, (key if isinstance(key, tuple) else (key,)) + (value,))
            if record is not None:
                if STATS is not None:
                    STATS["produced_token" if token is not None else "produced_cached"] += 1
                yield record
    elif isinstance(node, Select):
        for record in _records(node.relation, prepared, token):
            if STATS is not None:
                STATS["select_predicates"] += 1
            if check_bool(_value(node.predicate, record, prepared.env, token), node.predicate):
                if STATS is not None:
                    STATS["produced_token" if token is not None else "produced_cached"] += 1
                yield record
    else:
        for record in _join(node.relations, {}, prepared, token):
            if STATS is not None:
                STATS["produced_token" if token is not None else "produced_cached"] += 1
            yield record


def _match(pattern, items):
    if len(pattern) != len(items):
        raise EvalError(f"pattern {pattern!r} does not fit the row {items!r}")
    record = {}
    for p, item in zip(pattern, items):
        if isinstance(p, Const):
            if p.value != item:
                return None
        elif p is not None and record.setdefault(p, item) != item:
            return None
    return record


def _join(members, record, prepared, token):
    if not members:
        yield record
        return
    for other in _records(members[0], prepared, token):
        if STATS is not None:
            STATS["join_pairs"] += 1
        if all(record[c] == v for c, v in other.items() if c in record):
            yield from _join(members[1:], {**record, **other}, prepared, token)
