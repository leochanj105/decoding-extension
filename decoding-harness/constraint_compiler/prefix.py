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
from dataclasses import dataclass, field
from typing import Any as TypingAny

from .evaluate import check_bool, eval_expr
from .grammar import Literal, children, is_lexical, lexical_pattern, parts
from .ir import And, Any, Const, IRError, LeafText, Match, Unknown
from .summary import _conjunction, _map, concat


@dataclass(frozen=True)
class PrefixState:
    completed: Mapping  # leaf path -> complete matched text (all leaves before the active one)
    active_leaf: tuple  # path of the lexical leaf being scanned
    scanned: TypingAny  # text scanned so far within it
    # Texts are strings, or text expressions (Const, TokenChar, Concat) when symbolic.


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


def leaf_sequence(grammar, rule, path=(), stack=(), start=0, offset=0):
    """The lexical leaves and literals that `rule` matches, in grammar order. Recursive grammar
    metadata is rejected. `start` and `offset` (a parse position, as in next_token.Frame) give
    only what remains of the production: its parts from `start` on, the first `offset`
    characters of that part (a Literal) already scanned."""
    if rule in stack:
        raise IRError("recursive grammar metadata: " + " -> ".join(stack + (rule,)))
    if is_lexical(grammar, rule):
        return (LeafItem(path, lexical_pattern(grammar, rule)),)
    items = ()
    for i, part in enumerate(parts(grammar, rule)[start:]):
        if isinstance(part, Literal):
            items += (LiteralItem(part.text[offset if i == 0 else 0 :]),)
        else:
            items += leaf_sequence(grammar, part.rule, path + (part.label,), stack + (rule,))
    return items


def _text(text):
    """A text given as a string or as a text expression (e.g. TokenChars), as an expression."""
    return Const(text) if isinstance(text, str) else text


def _check_completed(leaves, completed):
    """`completed` must give exactly these leaves a text. A string text must fully match its
    pattern; a symbolic text is not matched here (its Match is a condition of whoever built it)."""
    if set(completed) != {leaf.path for leaf in leaves}:
        raise IRError(f"completed leaves {sorted(completed)} must be exactly {[leaf.path for leaf in leaves]}")
    for leaf in leaves:
        if isinstance(completed[leaf.path], str) and re.fullmatch(leaf.pattern, completed[leaf.path]) is None:
            raise IRError(f"completed text {completed[leaf.path]!r} of {leaf.path} does not match {leaf.pattern!r}")


def _check_state(leaves, state):
    paths = [leaf.path for leaf in leaves]
    if state.active_leaf not in paths:
        raise IRError(f"active leaf {state.active_leaf} is not a lexical leaf of the rule")
    _check_completed(leaves[: paths.index(state.active_leaf)], state.completed)


def _conditions(summary, inherited):
    """The rule's own conjuncts, then the inherited condition (a ChildRequirement for
    summary.rule, or None): the order in which they are checked."""
    if inherited is None:
        return summary.conjuncts
    if inherited.rule != summary.rule:
        raise IRError(f"inherited requirement is for rule {inherited.rule!r}, not {summary.rule!r}")
    return summary.conjuncts + (inherited.condition,)


@dataclass(frozen=True)
class ChildRequirement:
    """What a parent requires of the child it enters: a condition over the child's own
    lexical-leaf texts, as LeafTexts relative to `rule` (free), and the Env."""

    rule: str  # the child's rule
    condition: TypingAny
    # Bookkeeping for completion queries (compact.py), not compared: the Unknowns that
    # `condition`'s outer Any binds for the parent's leaves after the child.
    later: tuple = field(default=(), compare=False)


@dataclass(frozen=True)
class EntryState:
    """A parsing alternative positioned right before a labeled child."""

    completed: Mapping  # leaf path -> text, for every lexical leaf before the child
    child: tuple  # label path of the child, relative to the summary's rule, e.g. ("f1",)


def _unknown_names(expr, found):
    """Adds the names of all Unknowns in `expr` (bound or not) to `found`."""
    if isinstance(expr, Unknown):
        found.add(expr.name)
    elif isinstance(expr, tuple):
        for item in expr:
            _unknown_names(item, found)
    elif hasattr(expr, "__dataclass_fields__") and not isinstance(expr, Const):
        for name in expr.__dataclass_fields__:
            _unknown_names(getattr(expr, name), found)
    return found


def _fresh(base, taken):
    """`base`, or base#2, base#3, ... if taken; the chosen name is added to `taken`. New
    Unknowns get distinct names, so a new binder never captures an existing symbol."""
    name, k = base, 1
    while name in taken:
        k += 1
        name = f"{base}#{k}"
    taken.add(name)
    return name


def _substituter(substitution, rule):
    def replace(node):
        if isinstance(node, LeafText):
            if node.path not in substitution:
                raise IRError(f"leaf text {node.path} is not a lexical leaf of {rule!r}")
            return substitution[node.path]
        return node

    return replace


def prefixify(grammar, summary, state, inherited=None):
    """The SuffixConstraint of `summary` at `state`. Paths are relative to summary.rule.
    `inherited` (a ChildRequirement for summary.rule, or None) is what the parent requires; it
    is specialized with the same substitution and checked after the rule's own conjuncts.
    Precondition: state.scanned is a prefix of some text matching the active leaf's pattern
    (the caller's, later the parser's, responsibility; it is not checked here)."""
    conditions = _conditions(summary, inherited)
    items = leaf_sequence(grammar, summary.rule)
    leaves = [item for item in items if isinstance(item, LeafItem)]
    _check_state(leaves, state)
    k = [leaf.path for leaf in leaves].index(state.active_leaf)
    taken = _unknown_names(conditions, set())

    # One substitution for every leaf.
    substitution = {leaf.path: _text(state.completed[leaf.path]) for leaf in leaves[:k]}
    rest = Unknown(_fresh("s1", taken), state.active_leaf, "rest")
    unknowns = [rest]
    scanned = _text(state.scanned)
    substitution[state.active_leaf] = rest if scanned == Const("") else concat((scanned, rest))
    for i, leaf in enumerate(leaves[k + 1 :], start=2):
        substitution[leaf.path] = Unknown(_fresh(f"s{i}", taken), leaf.path, "whole")
        unknowns.append(substitution[leaf.path])

    replace = _substituter(substitution, summary.rule)
    semantic = _conjunction(tuple(_map(condition, replace) for condition in conditions))
    grammar_condition = _conjunction(tuple(Match(leaf.pattern, substitution[leaf.path]) for leaf in leaves[k:]))

    # The suffix: the active leaf's rest, then every later literal and future leaf.
    after = items[items.index(leaves[k]) + 1 :]
    suffix = concat((rest,) + tuple(Const(i.text) if isinstance(i, LiteralItem) else substitution[i.path] for i in after))
    return SuffixConstraint(tuple(unknowns), grammar_condition, semantic, suffix)


def requirement_for(grammar, summary, entry, inherited=None):
    """The ChildRequirement a parent (summary.rule) passes to the child it enters at `entry`.

    It is the parent's prefixification immediately before the child: the state paused at the
    child's first lexical leaf with nothing scanned. Of the unknowns prefixify introduces, the
    child's own become free LeafTexts relative to the child, and only those after the child are
    bound by Any. prefixify's grammar and semantic conditions (the parent's conjuncts, then its
    inherited requirement) are reused as they are, in that order. Nothing is evaluated."""
    labels = {child.label: child.rule for child in children(grammar, summary.rule)}
    if len(entry.child) != 1 or entry.child[0] not in labels:
        raise IRError(f"{entry.child} is not a child of {summary.rule!r}")
    child_leaves = [
        item.path
        for item in leaf_sequence(grammar, summary.rule)
        if isinstance(item, LeafItem) and item.path[: len(entry.child)] == entry.child
    ]
    if not child_leaves:
        raise IRError(f"child {entry.child} has no lexical leaf to enter at")
    before_child = PrefixState(completed=entry.completed, active_leaf=child_leaves[0], scanned="")
    suffix = prefixify(grammar, summary, before_child, inherited)

    child_text = {u: LeafText(u.path[len(entry.child) :]) for u in suffix.unknowns if u.path in child_leaves}
    later = tuple(u for u in suffix.unknowns if u not in child_text)

    def free_child_texts(node):
        return child_text.get(node, node) if isinstance(node, Unknown) else node

    specialized = _map(And((suffix.grammar_condition, suffix.semantic_condition)), free_child_texts)
    condition = Any(later, specialized) if later else specialized
    return ChildRequirement(labels[entry.child[0]], condition, later)


def complete_condition(grammar, summary, completed, inherited=None):
    """The condition for the current rule's completion: every lexical leaf of the rule gets its
    complete text (completed: leaf path -> text, paths relative to summary.rule) as a Const, in
    the rule's own conditions and then the inherited condition. No unknowns are introduced;
    Any bindings inside the inherited condition are kept."""
    conditions = _conditions(summary, inherited)
    leaves = [item for item in leaf_sequence(grammar, summary.rule) if isinstance(item, LeafItem)]
    _check_completed(leaves, completed)
    replace = _substituter({path: _text(text) for path, text in completed.items()}, summary.rule)
    return _conjunction(tuple(_map(condition, replace) for condition in conditions))


def can_enter(grammar, requirement):
    """Whether some completion of the child can satisfy `requirement`: its free LeafTexts,
    in the child's grammar order, bound by Any."""
    leaves = [item for item in leaf_sequence(grammar, requirement.rule) if isinstance(item, LeafItem)]
    taken = _unknown_names(requirement.condition, set())
    bound = {leaf.path: Unknown(_fresh("child:" + ".".join(leaf.path), taken), leaf.path, "whole") for leaf in leaves}
    condition = _map(requirement.condition, _substituter(bound, requirement.rule))
    return Any(tuple(bound.values()), condition)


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
