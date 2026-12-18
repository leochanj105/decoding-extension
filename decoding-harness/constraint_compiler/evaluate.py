"""Reference evaluator: runs rule semantics on rule occurrences with supplied matched texts
(there is no parser here)."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from .grammar import children
from .ir import (
    ENV,
    After,
    And,
    Any,
    Concat,
    Const,
    Eq,
    HasKey,
    Keys,
    LeafText,
    IRError,
    Let,
    LetIn,
    Lookup,
    Match,
    MatchFilter,
    NonEmpty,
    Or,
    PrefixFilter,
    Ref,
    StartsWith,
    TextOnly,
    TokenChar,
    Tuple,
    Unknown,
    Var,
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


def check_bool(value, expr):
    if not isinstance(value, bool):
        raise EvalError(f"{expr!r}: a condition is not a bool: {value!r}")
    return value


def _prefix_filter(items, prefix, expr):
    for item in items:
        if not isinstance(item, str):
            raise EvalError(f"{expr!r}: an item is not a string: {item!r}")
        if item.startswith(prefix):
            yield item


def _match_filter(items, pattern, expr):
    for item in items:
        if not isinstance(item, str):
            raise EvalError(f"{expr!r}: an item is not a string: {item!r}")
        if re.fullmatch(pattern, item) is not None:
            yield item


def eval_expr(expr, env, scope, text_of):
    """Evaluates an expression. `scope` maps temporary names to values; `text_of` resolves a
    matched-text reference: Ref(child, "text") in rule semantics, LeafText(path) in summaries,
    Unknown in prefixified constraints; Unknown, Var (a column) and TokenChar in token-check
    plans. Shared by the reference and summary evaluators and plan.run."""
    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Ref):
        if expr.name == ENV:
            return getattr(env, expr.attr)
        if expr.attr is not None:
            return text_of(expr)
        return scope[expr.name]
    if isinstance(expr, (LeafText, Unknown, Var, TokenChar)):
        return text_of(expr)
    if isinstance(expr, Any):
        raise NotImplementedError("evaluating Any (an existential over strings) is not supported yet")
    if isinstance(expr, Keys):
        table = eval_expr(expr.table, env, scope, text_of)
        if not isinstance(table, Mapping):
            raise EvalError(f"{expr!r}: the table is not a mapping")
        return iter(table)
    if isinstance(expr, PrefixFilter):
        return _prefix_filter(eval_expr(expr.items, env, scope, text_of), expr.prefix, expr)
    if isinstance(expr, MatchFilter):
        return _match_filter(eval_expr(expr.items, env, scope, text_of), expr.pattern, expr)
    if isinstance(expr, NonEmpty):
        for _ in eval_expr(expr.items, env, scope, text_of):
            return True  # the first item is enough
        return False
    if isinstance(expr, Match):
        text = eval_expr(expr.text, env, scope, text_of)
        if not isinstance(text, str):
            raise EvalError(f"{expr!r}: the text is not a string: {text!r}")
        return re.fullmatch(expr.pattern, text) is not None
    if isinstance(expr, LetIn):
        value = eval_expr(expr.value, env, scope, text_of)
        return eval_expr(expr.body, env, {**scope, expr.name: value}, text_of)
    if isinstance(expr, Tuple):
        return tuple(eval_expr(item, env, scope, text_of) for item in expr.items)
    if isinstance(expr, Concat):
        pieces = []
        for part in expr.parts:  # left to right, stopping at the first non-string part
            piece = eval_expr(part, env, scope, text_of)
            if not isinstance(piece, str):
                raise EvalError(f"{expr!r}: a part is not a string: {piece!r}")
            pieces.append(piece)
        return "".join(pieces)
    if isinstance(expr, (HasKey, Lookup)):
        table = eval_expr(expr.table, env, scope, text_of)
        key = eval_expr(expr.key, env, scope, text_of)
        if not isinstance(table, Mapping):
            raise EvalError(f"{expr!r}: the table is not a mapping")
        if isinstance(expr, HasKey):
            return key in table
        if key not in table:
            raise EvalError(f"{expr!r}: key {key!r} is missing")
        return table[key]
    if isinstance(expr, And):
        for condition in expr.conditions:  # left to right, stop at the first false
            if not check_bool(eval_expr(condition, env, scope, text_of), expr):
                return False
        return True
    if isinstance(expr, Or):
        for condition in expr.conditions:  # left to right, stop at the first true
            if check_bool(eval_expr(condition, env, scope, text_of), expr):
                return True
        return False
    if isinstance(expr, Eq):
        return eval_expr(expr.left, env, scope, text_of) == eval_expr(expr.right, env, scope, text_of)
    if isinstance(expr, (After, StartsWith)):
        text = eval_expr(expr.text, env, scope, text_of)
        prefix = eval_expr(expr.prefix, env, scope, text_of)
        if not (isinstance(text, str) and isinstance(prefix, str)):
            raise EvalError(f"{expr!r}: not strings: {text!r}, {prefix!r}")
        if isinstance(expr, StartsWith):
            return text.startswith(prefix)
        if not text.startswith(prefix):
            raise EvalError(f"{expr!r}: {text!r} does not start with {prefix!r}")
        return text[len(prefix):]
    raise IRError(f"not an expression: {expr!r}")


def _evaluate(grammar, semantics_by_rule, env, occurrence, path):
    if occurrence.rule not in semantics_by_rule:
        raise IRError(f"rule {occurrence.rule!r} has no registered semantics")
    semantics = semantics_by_rule[occurrence.rule]
    expected = sorted((child.label, child.rule) for child in children(grammar, occurrence.rule))
    given = sorted((label, child.rule) for label, child in occurrence.children.items())
    if expected != given:
        raise IRError(f"{occurrence.rule!r} occurrence has children {given}, expected {expected}")
    if isinstance(semantics, TextOnly):
        return Accepted()

    for child in children(grammar, occurrence.rule):  # each child's own checks, in grammar order
        outcome = _evaluate(grammar, semantics_by_rule, env, occurrence.children[child.label], path + (child.label,))
        if isinstance(outcome, Rejected):
            return outcome

    def text_of(ref):  # Ref(child, "text")
        return occurrence.children[ref.name].text

    temporaries = {}  # this occurrence's own scope
    for i, statement in enumerate(semantics.completion):
        if isinstance(statement, Let):
            temporaries[statement.name] = eval_expr(statement.expr, env, temporaries, text_of)
        elif not check_bool(eval_expr(statement.cond, env, temporaries, text_of), statement):  # Require
            return Rejected(path, i)
    return Accepted()


def evaluate(grammar, semantics_by_rule, env, occurrence):
    """Accepted() or Rejected(path, statement) for `occurrence`. Raises IRError for
    malformed grammar metadata, semantics or occurrences, and EvalError for evaluation
    errors. `env` is only read."""
    validate(grammar, semantics_by_rule)
    return _evaluate(grammar, semantics_by_rule, env, occurrence, ())
