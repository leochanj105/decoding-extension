"""Prefixification: specialize a rule's compiled Summary to a parsing state paused inside one
lexical leaf, giving a constraint on the text still to be generated.

The state describes one syntactically valid parsing alternative of summary.rule (it is not
inferred from a raw prefix string): the leaves before the active one are complete, the active
one has `scanned` so far, and the rest are in the future. Each leaf's text is replaced by:
    a completed leaf   -> Const(its text)
    the active leaf    -> Concat(Const(scanned), s1), s1 its unknown rest (just s1 if scanned
                          is empty)
    a future leaf      -> s2, s3, ...: its unknown whole text
Unknowns are numbered in grammar order. The substitution is applied to the summary's
conjuncts node for node, so LetIn, short-circuiting and lookup errors are unchanged, and every
check is kept: a completed leaf's text is known, but its Env-dependent checks have not
necessarily succeeded. Nothing is evaluated here; Env remains a parameter of the result.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any as TypingAny

from .evaluate import check_bool, eval_expr
from .grammar import Literal, is_lexical, lexical_pattern, parts
from .ir import Const, IRError, LeafText, Match, Unknown
from .summary import _conjunction, _map, concat


@dataclass(frozen=True)
class PrefixState:
    completed: Mapping  # leaf path -> complete matched text (all leaves before the active one)
    active_leaf: tuple  # path of the lexical leaf being scanned
    scanned: str  # text scanned so far within it


@dataclass(frozen=True)
class SuffixConstraint:
    unknowns: tuple  # Unknown, in grammar order
    grammar_condition: TypingAny  # the active leaf's and each future leaf's text match their patterns
    semantic_condition: TypingAny  # the summary's condition with every leaf's text substituted
    suffix_text: TypingAny  # the text still to be generated, as a text expression


@dataclass(frozen=True)
class LeafItem:
    path: tuple
    pattern: str


@dataclass(frozen=True)
class LiteralItem:
    text: str


def leaf_sequence(grammar, rule, path=(), stack=()):
    """The lexical leaves and literals that `rule` matches, in grammar order. Recursive grammar
    metadata is rejected."""
    if rule in stack:
        raise IRError("recursive grammar metadata: " + " -> ".join(stack + (rule,)))
    if is_lexical(grammar, rule):
        return (LeafItem(path, lexical_pattern(grammar, rule)),)
    items = ()
    for part in parts(grammar, rule):
        if isinstance(part, Literal):
            items += (LiteralItem(part.text),)
        else:
            items += leaf_sequence(grammar, part.rule, path + (part.label,), stack + (rule,))
    return items


def _check_state(leaves, state):
    paths = [leaf.path for leaf in leaves]
    if state.active_leaf not in paths:
        raise IRError(f"active leaf {state.active_leaf} is not a lexical leaf of the rule")
    before = paths[: paths.index(state.active_leaf)]
    if set(state.completed) != set(before):
        raise IRError(f"completed leaves {sorted(state.completed)} must be exactly {before}")
    for leaf in leaves[: len(before)]:
        if re.fullmatch(leaf.pattern, state.completed[leaf.path]) is None:
            raise IRError(f"completed text {state.completed[leaf.path]!r} of {leaf.path} does not match {leaf.pattern!r}")


def prefixify(grammar, summary, state):
    """The SuffixConstraint of `summary` at `state`. Paths are relative to summary.rule.
    Precondition: state.scanned is a prefix of some text matching the active leaf's pattern
    (the caller's, later the parser's, responsibility; it is not checked here)."""
    items = leaf_sequence(grammar, summary.rule)
    leaves = [item for item in items if isinstance(item, LeafItem)]
    _check_state(leaves, state)
    k = [leaf.path for leaf in leaves].index(state.active_leaf)

    # One substitution for every leaf.
    substitution = {leaf.path: Const(state.completed[leaf.path]) for leaf in leaves[:k]}
    rest = Unknown("s1", state.active_leaf, "rest")
    unknowns = [rest]
    substitution[state.active_leaf] = concat((Const(state.scanned), rest)) if state.scanned else rest
    for i, leaf in enumerate(leaves[k + 1 :], start=2):
        substitution[leaf.path] = Unknown(f"s{i}", leaf.path, "whole")
        unknowns.append(substitution[leaf.path])

    def replace(node):
        if isinstance(node, LeafText):
            if node.path not in substitution:
                raise IRError(f"leaf text {node.path} is not a lexical leaf of {summary.rule!r}")
            return substitution[node.path]
        return node

    semantic = _conjunction(tuple(_map(conjunct, replace) for conjunct in summary.conjuncts))
    grammar_condition = _conjunction(tuple(Match(leaf.pattern, substitution[leaf.path]) for leaf in leaves[k:]))

    # The suffix: the active leaf's rest, then every later literal and future leaf.
    after = items[items.index(leaves[k]) + 1 :]
    suffix = concat((rest,) + tuple(Const(i.text) if isinstance(i, LiteralItem) else substitution[i.path] for i in after))
    return SuffixConstraint(tuple(unknowns), grammar_condition, semantic, suffix)


def evaluate_suffix(constraint, env, assignment):
    """(grammar_condition holds, semantic_condition holds) for an assignment of strings to the
    unknowns' names. Raises EvalError as the summary would (e.g. a missing key)."""

    def text_of(node):
        if not isinstance(node, Unknown):
            raise IRError(f"a suffix constraint reads only Unknowns, got {node!r}")
        return assignment[node.name]

    grammar_ok = check_bool(eval_expr(constraint.grammar_condition, env, {}, text_of), constraint.grammar_condition)
    semantic_ok = check_bool(eval_expr(constraint.semantic_condition, env, {}, text_of), constraint.semantic_condition)
    return grammar_ok, semantic_ok
