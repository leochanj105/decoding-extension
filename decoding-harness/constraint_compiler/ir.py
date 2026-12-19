"""Source constraint IR: rule semantics built directly as data objects.

A rule's semantics is a completion program over its children, which the separate grammar
metadata (grammar.py) names by label. Every child exposes its matched text; v0 has no
semantic results. Every rule must be registered, either with a RuleSemantics or as
TEXT_ONLY (a leaf without children and without checks, such as identifier).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any as TypingAny, Union

TypeId = int  # deliberately not a name

ENV = "env"  # reserved name: Ref(ENV, table) reads a table of the Env
ENV_TABLES = ("types", "variables", "fields")
CHILD_ATTRS = ("text",)


class IRError(Exception):
    """The IR, the grammar metadata, or an occurrence given to them is malformed."""


@dataclass(frozen=True)
class Env:
    """Read-only environment. Each table is copied, then wrapped read-only, so neither the
    evaluator nor later changes to the caller's dictionaries can modify it."""

    types: Mapping[TypeId, str]
    variables: Mapping[str, TypeId]
    fields: Mapping[tuple[TypeId, str], TypeId]

    def __post_init__(self):
        for table in ENV_TABLES:
            object.__setattr__(self, table, MappingProxyType(dict(getattr(self, table))))


# Expressions


@dataclass(frozen=True)
class Const:
    value: TypingAny


@dataclass(frozen=True)
class Ref:
    """Ref("t"): a Let temporary. Ref("c", "text"): the matched text of child c.
    Ref(ENV, "variables"): an Env table. In a token check given to execute.prepare, Ref("p")
    is a context parameter that prepare replaces with its value."""

    name: str
    attr: Union[str, None] = None


@dataclass(frozen=True)
class Tuple:
    items: tuple


@dataclass(frozen=True)
class HasKey:
    table: TypingAny  # expression evaluating to a mapping
    key: TypingAny  # expression


@dataclass(frozen=True)
class Lookup:
    """table[key]. A missing key is an evaluation error, never a silent success."""

    table: TypingAny
    key: TypingAny


@dataclass(frozen=True)
class And:
    """True iff every condition is true; evaluated left to right, stopping at the first
    false one. Each evaluated condition must be a bool. And(()) is true."""

    conditions: tuple


@dataclass(frozen=True)
class Or:
    """True iff some condition is true; evaluated left to right, stopping at the first
    true one. Each evaluated condition must be a bool. Or(()) is false."""

    conditions: tuple


@dataclass(frozen=True)
class Eq:
    left: TypingAny
    right: TypingAny


# Summary-only expressions: produced by the summary compiler (summary.py), never written in
# rule semantics.


@dataclass(frozen=True)
class LeafText:
    """The matched text of a lexical leaf, at this child-label path relative to the summary's
    own rule, e.g. ("n",) or ("v", "n"). A summary's symbolic input: its value is supplied
    when the summary is evaluated."""

    path: tuple


@dataclass(frozen=True)
class Concat:
    """The concatenation of string parts, left to right: a summary's text expression."""

    parts: tuple


@dataclass(frozen=True)
class LetIn:
    """Evaluates value once, then body with name bound to it. The binding is visible only in
    body (lexical scope)."""

    name: str
    value: TypingAny
    body: TypingAny


# Prefix-only expressions: produced by prefixification (prefix.py), never written in rules.


@dataclass(frozen=True)
class Unknown:
    """A string not generated yet: the rest of the leaf being scanned (part "rest") or the
    whole text of a future leaf (part "whole")."""

    name: str  # "s1", "s2", ... in grammar order
    path: tuple  # the leaf it belongs to
    part: str


@dataclass(frozen=True)
class Match:
    """True iff the whole text matches the pattern (re.fullmatch), not merely a prefix."""

    pattern: str
    text: TypingAny


@dataclass(frozen=True)
class Any:
    """True iff some assignment of finite strings (possibly empty) to the `bound` Unknowns
    makes `condition` true. The bound Unknowns are local to this expression; the Env stays a
    free input. Produced by compile_reachability. It is not evaluated directly: simplify.py
    rewrites the supported shapes into the operators below."""

    bound: tuple  # Unknowns
    condition: TypingAny


# Token-only expressions: produced by next-token enumeration (next_token.py).


@dataclass(frozen=True)
class TokenChar:
    """The character at this index (0, 1, ...) of the next token. It stays free: no Any binds
    it, and its value is supplied when a token is checked."""

    index: int


# Completion-query nodes (compact.py).


@dataclass(frozen=True)
class Var:
    """A bound Env value (e.g. a type id), bound by Any like an Unknown."""

    name: str


@dataclass(frozen=True)
class Row:
    """True iff key is in table and table[key] == value."""

    table: TypingAny
    key: TypingAny
    value: TypingAny


@dataclass(frozen=True)
class Query:
    """The set of strings text[s] over the assignments s of `outputs` (Unknowns) for which
    `condition` holds; any other variable of `condition` is bound by an Any inside it."""

    outputs: tuple
    text: TypingAny
    condition: TypingAny


@dataclass(frozen=True)
class Residual:
    """{suffix | prefix ++ suffix belongs to query}."""

    query: TypingAny
    prefix: TypingAny


# Relational token queries (relational.py). A column is an Unknown (text) or a Var (an Env
# value).


@dataclass(frozen=True)
class Scan:
    """The rows of an Env table. `pattern` matches the key components, then the value: a
    column binds it, a Const requires it, None ignores it. A repeated column means equality."""

    table: TypingAny
    pattern: tuple


@dataclass(frozen=True)
class Join:
    """The natural join of the relations on their shared columns."""

    relations: tuple


@dataclass(frozen=True)
class Select:
    """The rows of `relation` for which the quantifier-free `predicate` holds."""

    relation: TypingAny
    predicate: TypingAny


@dataclass(frozen=True)
class Materialized:
    """A precomputation boundary (precompute.py) around a relation with no token inputs: the
    same rows as `relation`. Relational rewrites (select's pushdown, prune) treat it as one
    opaque relation and never split it; execute.prepare removes the marker, and the
    relation's complete rows are cached once and shared by the checks of a Continuation."""

    relation: TypingAny


@dataclass(frozen=True)
class ProjectText:
    """The set {text[row] | row in relation}; columns not in `text` are projected away."""

    relation: TypingAny
    text: TypingAny


@dataclass(frozen=True)
class After:
    """text[len(prefix):], used only where text starts with prefix."""

    text: TypingAny
    prefix: TypingAny


@dataclass(frozen=True)
class StartsWith:
    """True iff text begins with prefix."""

    text: TypingAny
    prefix: TypingAny


# Operators produced by rewriting Any (simplify.py). They work on finite collections of
# strings; the filters are lazy, so nothing is materialized.


@dataclass(frozen=True)
class Keys:
    """The keys of a table (an expression evaluating to a mapping)."""

    table: TypingAny


@dataclass(frozen=True)
class PrefixFilter:
    """The strings of `items` that start with `prefix`."""

    items: TypingAny
    prefix: str


@dataclass(frozen=True)
class MatchFilter:
    """The strings of `items` that fully match `pattern` (re.fullmatch)."""

    items: TypingAny
    pattern: str


@dataclass(frozen=True)
class NonEmpty:
    """True iff `items` has at least one element; it stops at the first."""

    items: TypingAny


# Statements


@dataclass(frozen=True)
class Let:
    """Binds a new temporary of this rule occurrence."""

    name: str
    expr: TypingAny


@dataclass(frozen=True)
class Require:
    """The condition must be a bool; False rejects this completion."""

    cond: TypingAny


# Rules


@dataclass(frozen=True)
class RuleSemantics:
    completion: tuple  # Let / Require, run in order after all children


@dataclass(frozen=True)
class TextOnly:
    """The semantics of a lexical leaf (Lexical in the grammar): no checks; a parent can read
    its matched text."""


TEXT_ONLY = TextOnly()


def _check_expr(expr, temporaries, labels, where):
    """temporaries: Let names bound so far; labels: the rule's child labels."""
    if isinstance(expr, Const):
        return
    if isinstance(expr, Ref):
        if expr.name == ENV:
            if expr.attr not in ENV_TABLES:
                raise IRError(f"{where}: env has no table {expr.attr!r}")
        elif expr.name in labels:
            if expr.attr not in CHILD_ATTRS:
                raise IRError(f"{where}: child {expr.name!r} exposes only text, got {expr.attr!r}")
        elif expr.name in temporaries:
            if expr.attr is not None:
                raise IRError(f"{where}: temporary {expr.name!r} has no attribute {expr.attr!r}")
        else:
            raise IRError(f"{where}: {expr.name!r} is not in scope")
        return
    if isinstance(expr, (LeafText, LetIn, Concat, Unknown, TokenChar, Match, Any, Var, Row, Query, Residual, Scan, Join, Select, ProjectText, After, StartsWith, Keys, PrefixFilter, MatchFilter, NonEmpty)):
        raise IRError(f"{where}: {type(expr).__name__} is produced by the compiler, not written in rules")
    if isinstance(expr, Tuple):
        parts = expr.items
    elif isinstance(expr, (HasKey, Lookup)):
        parts = (expr.table, expr.key)
    elif isinstance(expr, (And, Or)):
        parts = expr.conditions
    elif isinstance(expr, Eq):
        parts = (expr.left, expr.right)
    else:
        raise IRError(f"{where}: not an expression: {expr!r}")
    for part in parts:
        _check_expr(part, temporaries, labels, where)


def validate(grammar, semantics_by_rule):
    """Raises IRError unless the grammar metadata and the semantics fit together:
    - every rule is Lexical or a tuple of Child / Literal parts, and every child rule is in
      the grammar;
    - every grammar rule has registered semantics, and every registered rule is in the
      grammar; a rule is TEXT_ONLY exactly when it is Lexical;
    - within a rule, labels are distinct and not the reserved "env";
    - a completion uses only env, the rule's children (their text), and earlier Let
      temporaries, and binds each temporary name once (not a label or "env")."""
    from .grammar import Child, Literal, children, is_lexical  # grammar.py imports IRError

    for rule, entry in grammar.items():
        if is_lexical(grammar, rule):
            continue
        if not isinstance(entry, tuple) or not all(isinstance(p, (Child, Literal)) for p in entry):
            raise IRError(f"rule {rule!r}: not Lexical or a tuple of Child / Literal parts")
        for child in children(grammar, rule):
            if child.rule not in grammar:
                raise IRError(f"rule {rule!r}: child rule {child.rule!r} is not in the grammar")
    for rule in set(grammar) | set(semantics_by_rule):
        if rule not in grammar:
            raise IRError(f"semantics for {rule!r}, which is not in the grammar")
        if rule not in semantics_by_rule:
            raise IRError(f"rule {rule!r} has no registered semantics")

    for rule, semantics in semantics_by_rule.items():
        labels = [child.label for child in children(grammar, rule)]
        if ENV in labels or len(set(labels)) != len(labels):
            raise IRError(f"rule {rule!r}: a child label is repeated or reserved")
        if isinstance(semantics, TextOnly) != is_lexical(grammar, rule):
            raise IRError(f"rule {rule!r}: TEXT_ONLY semantics must go with exactly the Lexical rules")
        if isinstance(semantics, TextOnly):
            continue
        if not isinstance(semantics, RuleSemantics):
            raise IRError(f"rule {rule!r}: not RuleSemantics or TEXT_ONLY")

        temporaries = set()
        for i, statement in enumerate(semantics.completion):
            where = f"rule {rule!r}, statement {i}"
            if isinstance(statement, Let):
                _check_expr(statement.expr, temporaries, labels, where)
                if statement.name in temporaries or statement.name in labels or statement.name == ENV:
                    raise IRError(f"{where}: {statement.name!r} is already bound")
                temporaries.add(statement.name)
            elif isinstance(statement, Require):
                _check_expr(statement.cond, temporaries, labels, where)
            else:
                raise IRError(f"{where}: not a statement: {statement!r}")
