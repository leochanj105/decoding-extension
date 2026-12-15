"""Completion summaries: each rule's checks, and its children's, as one symbolic condition,
together with the rule's text as a symbolic expression.

A Summary has
- conjuncts: its condition is And(conjuncts), over the Env and LeafTexts;
- text: what the rule matches, as a text expression built from LeafTexts, string Consts and
  Concat (the grammar's Literal parts), with nested Concats flattened and a single part not
  wrapped.
A LeafText is the matched text of a lexical leaf, at a child-label path relative to the
summary's own rule; there is no LeafText for the whole text of a non-lexical rule.

A rule's summary is compiled once, cached, and reused wherever the rule occurs. A parent
binds a child's summary to that child by prefixing the child's label to every LeafText path,
the same way in the child's conjuncts and text. In the parent's own completion, each
Ref(child, "text") is replaced by that child's bound text expression.

A rule's own completion becomes conjuncts by folding its statements: Require(c) adds c, and
Let(t, e) nests the remaining statements in LetIn(t, e, ...). Every expression is evaluated
at the same point as in the program (including a Let whose value is unused), so order,
short-circuiting and lookup errors are unchanged. LetIn scopes are lexical, so temporaries
of different occurrences never interfere.
"""

from dataclasses import dataclass

from .evaluate import Accepted, check_bool, eval_expr
from .grammar import Child, Literal, is_lexical, parts
from .ir import (
    ENV,
    And,
    Any,
    Concat,
    Const,
    Eq,
    HasKey,
    LeafText,
    IRError,
    Let,
    LetIn,
    Lookup,
    Match,
    Or,
    Ref,
    Require,
    TokenChar,
    Tuple,
    Unknown,
    validate,
)


@dataclass(frozen=True)
class Summary:
    rule: str
    leaf_paths: tuple  # paths of the LeafTexts read by the conjuncts, then the text, first use first
    conjuncts: tuple  # the condition is And(conjuncts); () means True
    origins: tuple  # per conjunct: the child path it came from, () for the rule itself
    text: object  # the rule's text expression


@dataclass(frozen=True)
class SummaryRejected:
    conjunct: int  # index of the first false conjunct


def _map(expr, leaf):
    """Rebuilds `expr` node for node, replacing each leaf (Const, Ref, LeafText, Unknown, TokenChar) by
    leaf(expr)."""
    if isinstance(expr, (Const, Ref, LeafText, Unknown, TokenChar)):
        return leaf(expr)
    if isinstance(expr, Match):
        return Match(expr.pattern, _map(expr.text, leaf))
    if isinstance(expr, Tuple):
        return Tuple(tuple(_map(item, leaf) for item in expr.items))
    if isinstance(expr, Concat):
        return concat(tuple(_map(part, leaf) for part in expr.parts))
    if isinstance(expr, HasKey):
        return HasKey(_map(expr.table, leaf), _map(expr.key, leaf))
    if isinstance(expr, Lookup):
        return Lookup(_map(expr.table, leaf), _map(expr.key, leaf))
    if isinstance(expr, And):
        return And(tuple(_map(c, leaf) for c in expr.conditions))
    if isinstance(expr, Or):
        return Or(tuple(_map(c, leaf) for c in expr.conditions))
    if isinstance(expr, Eq):
        return Eq(_map(expr.left, leaf), _map(expr.right, leaf))
    if isinstance(expr, LetIn):
        return LetIn(expr.name, _map(expr.value, leaf), _map(expr.body, leaf))
    if isinstance(expr, Any):  # the bound Unknowns are declarations, kept as they are
        return Any(expr.bound, _map(expr.condition, leaf))
    raise IRError(f"not an expression: {expr!r}")


def concat(text_parts):
    """Concat of the parts, with nested Concats flattened; a single part is returned as is,
    and no parts give Const("")."""
    flat = []
    for part in text_parts:
        flat.extend(part.parts if isinstance(part, Concat) else (part,))
    if not flat:
        return Const("")
    return flat[0] if len(flat) == 1 else Concat(tuple(flat))


def _conjunction(conjuncts):
    """And of the conjuncts, without wrapping a single one; () is True."""
    if not conjuncts:
        return Const(True)
    return conjuncts[0] if len(conjuncts) == 1 else And(tuple(conjuncts))


def _split(expr):
    """The top-level conjuncts of expr (And is associative)."""
    return expr.conditions if isinstance(expr, And) else (expr,)


def own_conjuncts(completion, child_texts):
    """A rule's own completion program as conjuncts, folding its statements in order.
    Ref(label, "text") is replaced by child_texts[label], the child's bound text expression."""

    def substitute(leaf):
        if isinstance(leaf, Ref) and leaf.name != ENV and leaf.attr == "text":
            return child_texts[leaf.name]
        return leaf

    if not completion:
        return ()
    statement, rest = completion[0], completion[1:]
    if isinstance(statement, Require):
        return _split(_map(statement.cond, substitute)) + own_conjuncts(rest, child_texts)
    if isinstance(statement, Let):
        value = _map(statement.expr, substitute)
        return (LetIn(statement.name, value, _conjunction(own_conjuncts(rest, child_texts))),)
    raise IRError(f"not a statement: {statement!r}")


def _bind(expr, label):
    """A child summary's conjunct or text, bound to the child at `label`."""

    def prefix(leaf):
        return LeafText((label,) + leaf.path) if isinstance(leaf, LeafText) else leaf

    return _map(expr, prefix)


def _leaf_paths(expr, found):
    if isinstance(expr, LeafText):
        if expr.path not in found:
            found.append(expr.path)
    elif isinstance(expr, Tuple):
        for item in expr.items:
            _leaf_paths(item, found)
    elif isinstance(expr, Concat):
        for part in expr.parts:
            _leaf_paths(part, found)
    elif isinstance(expr, (HasKey, Lookup)):
        _leaf_paths(expr.table, found)
        _leaf_paths(expr.key, found)
    elif isinstance(expr, (And, Or)):
        for c in expr.conditions:
            _leaf_paths(c, found)
    elif isinstance(expr, Eq):
        _leaf_paths(expr.left, found)
        _leaf_paths(expr.right, found)
    elif isinstance(expr, LetIn):
        _leaf_paths(expr.value, found)
        _leaf_paths(expr.body, found)
    elif isinstance(expr, Match):
        _leaf_paths(expr.text, found)


class SummaryCompiler:
    """Compiles and caches one Summary per rule. Recursive grammar metadata is rejected."""

    def __init__(self, grammar, semantics_by_rule):
        validate(grammar, semantics_by_rule)
        self._grammar = grammar
        self._semantics = semantics_by_rule
        self._cache = {}
        self._in_progress = []  # rules being compiled, outermost first
        self.compile_count = {}  # rule -> number of compilations (1 when cached properly)

    def summary(self, rule):
        if rule in self._cache:
            return self._cache[rule]
        if rule not in self._grammar:
            raise IRError(f"rule {rule!r} is not in the grammar")
        if rule in self._in_progress:
            cycle = self._in_progress[self._in_progress.index(rule):] + [rule]
            raise IRError("recursive grammar metadata: " + " -> ".join(cycle))
        self._in_progress.append(rule)
        try:
            result = self._compile(rule)
        finally:
            self._in_progress.pop()
        self._cache[rule] = result
        self.compile_count[rule] = self.compile_count.get(rule, 0) + 1
        return result

    def _compile(self, rule):
        if is_lexical(self._grammar, rule):  # TEXT_ONLY: no checks; its text is its own LeafText
            return Summary(rule, ((),), (), (), LeafText(()))

        conjuncts, origins, text_parts, child_texts = [], [], [], {}
        for part in parts(self._grammar, rule):  # children first, in grammar order
            if isinstance(part, Literal):
                text_parts.append(Const(part.text))
                continue
            child_summary = self.summary(part.rule)
            for conjunct, origin in zip(child_summary.conjuncts, child_summary.origins):
                conjuncts.append(_bind(conjunct, part.label))
                origins.append((part.label,) + origin)
            child_texts[part.label] = _bind(child_summary.text, part.label)
            text_parts.append(child_texts[part.label])
        for conjunct in own_conjuncts(self._semantics[rule].completion, child_texts):  # then its own
            conjuncts.append(conjunct)
            origins.append(())

        text = concat(tuple(text_parts))
        found = []
        for expr in conjuncts + [text]:
            _leaf_paths(expr, found)
        return Summary(rule, tuple(found), tuple(conjuncts), tuple(origins), text)


def bind_texts(summary, occurrence):
    """The binding layer: each leaf path of `summary` -> the matched text of the occurrence
    reached by following that path's labels from `occurrence`.

    Precondition: `occurrence` is a valid occurrence of `summary.rule`, so its tree has the
    grammar's structure and every leaf path leads to a lexical leaf. That is the caller's
    responsibility (later, the parser's). This function checks only that each path exists
    and ends at an occurrence with no children; having no children alone does not establish
    that the occurrence is lexical."""
    texts = {}
    for path in summary.leaf_paths:
        node = occurrence
        for label in path:
            if label not in node.children:
                raise IRError(f"occurrence has no child {label!r} on path {path}")
            node = node.children[label]
        if node.children:
            raise IRError(f"leaf path {path} ends at an occurrence with children")
        texts[path] = node.text
    return texts


def evaluate_summary(summary, env, texts):
    """Accepted() or SummaryRejected(k), k the first false conjunct. Uses only the summary,
    the Env and the lexical-leaf texts: no grammar metadata or rule semantics."""

    def text_of(expr):
        if not isinstance(expr, LeafText):
            raise IRError(f"a summary may read texts only through LeafText, got {expr!r}")
        if expr.path not in texts:
            raise IRError(f"no text bound for leaf path {expr.path}")
        return texts[expr.path]

    for k, conjunct in enumerate(summary.conjuncts):
        if not check_bool(eval_expr(conjunct, env, {}, text_of), conjunct):
            return SummaryRejected(k)
    return Accepted()
