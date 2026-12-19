"""Precomputation of token-independent relational results for one mask.Continuation (one
residual-language query, Env snapshot and context).

    pre = precompute(query, env, context, caches, eager)
    pre.query            the query with precomputation boundaries, or None (none eligible)
    pre.uses_boundaries(check)    whether a token check built from pre.query may be used

1. Identification (relational.independent_relations), on the query before token_check: the
   maximal Join/Select subtrees with no token input. Doing it before token_check matters:
   token_check's pushdown moves token conjuncts into join members, which would make the
   whole join token-dependent.
2. Eligibility. Eager evaluation reads records that NonEmpty might never have reached, so a
   subtree is precomputed only when its evaluation cannot raise, as shown from the IR and
   this Env: every Scan reads an Env mapping whose rows all have the pattern's width, and
   every Select predicate inside is total (below). Any other subtree keeps the existing path
   (no boundary, lazy caches).
3. Boundary: each eligible subtree S becomes Materialized(S) (relational.with_boundaries);
   pushdown and prune leave it whole, so token_check puts token predicates above it.
4. Shared cache: prepare(NonEmpty(Materialized(S)), ..., caches) creates S's cache in the
   Continuation's shared cache dictionary, its producer suspended. The cache holds complete
   joined records (every column; no projection, no deduplication).
   eager: execute.fill exhausts the producer now.
   lazy: nothing is produced now; the checks that read the cache replay its buffered
   records, then resume the producer one record at a time (execute's cursors), each new
   record kept in the buffer.

A token check built from pre.query is used only if every predicate evaluated on the records
of a boundary (a Select whose relation contains one) is total too; otherwise the caller
builds that check from the original query and prepares it with fresh caches (the existing
path). When all these predicates are total, neither the original nor the bounded check can
raise in them, and both compute the same Boolean.

Total predicates. `strings` are the columns shown to hold only str values in the records a
predicate is evaluated on. For a Scan: a position binding the column holds a str in every row
of its table. A Select passes its input's facts through. For a Join's output: any member's
facts (a joined record's value equals every binding of its column); a Select inside one
member never uses another member's facts.
    B ::= Const(bool) | And(B, ...) | Or(B, ...) | Eq(V, V) | Match(valid regex, S) | StartsWith(S, S)
    S ::= Const(str) | context parameter holding a str | TokenChar | column in strings | Concat(S, ...)
    V ::= S | Const | context parameter | column
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass

from .execute import fill, prepare
from .ir import ENV, And, Concat, Const, Eq, Join, Match, Materialized, NonEmpty, Or, Ref, Scan, Select, StartsWith, TokenChar, Unknown, Var
from .relational import independent_relations, with_boundaries


@dataclass
class Precomputed:
    query: object  # the query with boundaries, or None
    proven: dict  # eligible subtree -> the columns shown to hold only strings in it
    report: tuple  # (independent subtree, None if precomputed else the reason it was not)
    context: dict

    def uses_boundaries(self, check):
        return all(_total(s.predicate, self._strings(s.relation), self.context)
                   for s in _nodes(check, Select) if any(True for _ in _nodes(s.relation, Materialized)))

    def _strings(self, relation):
        return set().union(*(self.proven[m.relation] for m in _nodes(relation, Materialized)))


def precompute(query, env, context, caches, eager=True):
    eligible, report = {}, []
    for subtree in independent_relations(query.relation):
        reason, strings = _eligibility(subtree, env, context)
        report.append((subtree, reason))
        if reason is None:
            eligible[subtree] = strings
    for subtree in eligible:
        prepared = prepare(NonEmpty(Materialized(subtree)), env, context, 0, caches)
        if eager:
            fill(caches[prepared.check.items])
    return Precomputed(with_boundaries(query, eligible) if eligible else None, eligible, tuple(report), context)


def _eligibility(relation, env, context):
    """(None, strings) if evaluating `relation` cannot raise, else (reason, None). `strings`:
    the columns shown to hold only strings in the records `relation` produces. A Select's
    predicate is checked with the facts of its own input only, never a sibling join member's
    (a Select evaluates its input's records before any join with them); a Join's facts are
    the union of its members' facts, taken after every member has been checked."""
    if isinstance(relation, Scan):
        return _scan_strings(relation, env)
    if isinstance(relation, Select):
        reason, strings = _eligibility(relation.relation, env, context)
        if reason is None and not _total(relation.predicate, strings, context):
            return f"a predicate is not known to be error-free: {relation.predicate!r}", None
        return reason, strings
    if isinstance(relation, Join):
        strings = set()
        for member in relation.relations:
            reason, facts = _eligibility(member, env, context)
            if reason is not None:
                return reason, None
            strings |= facts
        return None, frozenset(strings)
    return f"unsupported relation {type(relation).__name__}", None


def _scan_strings(scan, env):
    table = getattr(env, scan.table.attr, None) if isinstance(scan.table, Ref) and scan.table.name == ENV else None
    if not isinstance(table, Mapping):
        return f"{scan.table!r} is not an Env mapping", None
    columns = {i: p for i, p in enumerate(scan.pattern) if isinstance(p, (Unknown, Var))}
    not_str = set()
    for key, value in table.items():
        row = (key if isinstance(key, tuple) else (key,)) + (value,)
        if len(row) != len(scan.pattern):
            return f"a row of {scan.table.attr} has {len(row)} items, the pattern {len(scan.pattern)}: {row!r}", None
        not_str.update(i for i in columns if not isinstance(row[i], str))
    return None, frozenset(p for i, p in columns.items() if i not in not_str)


def _total(e, strings, context):
    if isinstance(e, Const):
        return isinstance(e.value, bool)
    if isinstance(e, Ref):
        return e.attr is None and isinstance(context.get(e.name), bool)
    if isinstance(e, (And, Or)):
        return all(_total(c, strings, context) for c in e.conditions)
    if isinstance(e, Eq):
        return _value(e.left, strings, context) and _value(e.right, strings, context)
    if isinstance(e, Match):
        return _regex(e.pattern) and _string(e.text, strings, context)
    if isinstance(e, StartsWith):
        return _string(e.text, strings, context) and _string(e.prefix, strings, context)
    return False


def _string(e, strings, context):
    if isinstance(e, Const):
        return isinstance(e.value, str)
    if isinstance(e, Ref):
        return e.attr is None and isinstance(context.get(e.name), str)
    if isinstance(e, Concat):
        return all(_string(p, strings, context) for p in e.parts)
    return isinstance(e, TokenChar) or e in strings


def _value(e, strings, context):
    if isinstance(e, Ref):
        return e.attr is None and e.name in context
    return isinstance(e, (Const, Unknown, Var)) or _string(e, strings, context)


def _regex(pattern):
    try:
        re.compile(pattern)
        return True
    except (re.error, TypeError):
        return False


def _nodes(r, kind):
    """The nodes of type `kind` in a Boolean check or relation (not inside expressions)."""
    if isinstance(r, kind):
        yield r
    if isinstance(r, (And, Or)):
        for c in r.conditions:
            yield from _nodes(c, kind)
    elif isinstance(r, NonEmpty):
        yield from _nodes(r.items, kind)
    elif isinstance(r, (Select, Materialized)):
        yield from _nodes(r.relation, kind)
    elif isinstance(r, Join):
        for m in r.relations:
            yield from _nodes(m, kind)
