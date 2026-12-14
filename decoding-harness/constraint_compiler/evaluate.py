"""Reference evaluator: runs rule semantics on rule occurrences with supplied matched texts
(there is no parser here)."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from .ir import (
    ENV,
    And,
    Const,
    Eq,
    HasKey,
    IRError,
    Let,
    Lookup,
    Or,
    Ref,
    TextOnly,
    Tuple,
    validate,
)


class EvalError(Exception):
    """Evaluation went wrong (a missing key, a non-bool condition): not a rejection."""


@dataclass(frozen=True)
class Occurrence:
    rule: str
    text: str
    children: Mapping = field(default_factory=dict)  # label -> Occurrence


@dataclass(frozen=True)
class Accepted:
    pass


@dataclass(frozen=True)
class Rejected:
    path: tuple  # child labels from the root to the occurrence whose Require failed
    statement: int  # index of that Require in the occurrence's completion


class _Child:
    def __init__(self, text):
        self.text = text


def _bool(value, expr):
    if not isinstance(value, bool):
        raise EvalError(f"{expr!r}: a condition is not a bool: {value!r}")
    return value


def _eval(expr, env, temporaries, children):
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Ref):
        if expr.name == ENV:
            return getattr(env, expr.attr)
        if expr.attr is not None:
            return getattr(children[expr.name], expr.attr)
        return temporaries[expr.name]
    if isinstance(expr, Tuple):
        return tuple(_eval(item, env, temporaries, children) for item in expr.items)
    if isinstance(expr, (HasKey, Lookup)):
        table = _eval(expr.table, env, temporaries, children)
        key = _eval(expr.key, env, temporaries, children)
        if not isinstance(table, Mapping):
            raise EvalError(f"{expr!r}: the table is not a mapping")
        if isinstance(expr, HasKey):
            return key in table
        if key not in table:
            raise EvalError(f"{expr!r}: key {key!r} is missing")
        return table[key]
    if isinstance(expr, And):
        for condition in expr.conditions:  # left to right, stop at the first false
            if not _bool(_eval(condition, env, temporaries, children), expr):
                return False
        return True
    if isinstance(expr, Or):
        for condition in expr.conditions:  # left to right, stop at the first true
            if _bool(_eval(condition, env, temporaries, children), expr):
                return True
        return False
    if isinstance(expr, Eq):
        return _eval(expr.left, env, temporaries, children) == _eval(expr.right, env, temporaries, children)
    raise IRError(f"not an expression: {expr!r}")


def _evaluate(grammar, semantics_by_rule, env, occurrence, path):
    if occurrence.rule not in semantics_by_rule:
        raise IRError(f"rule {occurrence.rule!r} has no registered semantics")
    semantics = semantics_by_rule[occurrence.rule]
    expected = sorted((child.label, child.rule) for child in grammar[occurrence.rule])
    given = sorted((label, child.rule) for label, child in occurrence.children.items())
    if expected != given:
        raise IRError(f"{occurrence.rule!r} occurrence has children {given}, expected {expected}")
    if isinstance(semantics, TextOnly):
        return Accepted()

    children = {}
    for child in grammar[occurrence.rule]:  # each child's own checks, in grammar order
        child_occurrence = occurrence.children[child.label]
        outcome = _evaluate(grammar, semantics_by_rule, env, child_occurrence, path + (child.label,))
        if isinstance(outcome, Rejected):
            return outcome
        children[child.label] = _Child(child_occurrence.text)

    temporaries = {}  # this occurrence's own scope
    for i, statement in enumerate(semantics.completion):
        if isinstance(statement, Let):
            temporaries[statement.name] = _eval(statement.expr, env, temporaries, children)
        elif not _bool(_eval(statement.cond, env, temporaries, children), statement):  # Require
            return Rejected(path, i)
    return Accepted()


def evaluate(grammar, semantics_by_rule, env, occurrence):
    """Accepted() or Rejected(path, statement) for `occurrence`. Raises IRError for
    malformed grammar metadata, semantics or occurrences, and EvalError for evaluation
    errors. `env` is only read."""
    validate(grammar, semantics_by_rule)
    return _evaluate(grammar, semantics_by_rule, env, occurrence, ())
