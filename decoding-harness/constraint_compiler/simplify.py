"""Rewrites of Any into operators that can be evaluated without enumerating strings.

The one rewrite so far (rewrite_any):

    Any((s,), And((Match(pattern, prefix + s), HasKey(table, prefix + s))))
    ->  NonEmpty(MatchFilter(PrefixFilter(Keys(table), prefix), pattern))

Some string s exists that makes prefix + s both a full match of the pattern and a key of
the table exactly when some key of the table starts with prefix and fully matches the
pattern. It applies only when
- s is the single bound Unknown, and the Match and HasKey texts are the same expression:
  s alone (prefix "") or Concat((Const(prefix), s)) with a string prefix;
- the pattern compiles as a regex;
- the table is an Env table whose schema has only string keys (STRING_KEY_TABLES).
It looks only at the IR, never at Env contents. Any other shape is returned unchanged, and
evaluating it still raises NotImplementedError.
"""

import dataclasses
import re

from .ir import ENV, And, Any, Concat, Const, HasKey, Keys, Match, MatchFilter, NonEmpty, PrefixFilter, Ref

# Env tables whose keys are always strings, by the Env schema: variables maps Name -> TypeId.
# (types has TypeId keys and fields has (TypeId, Name) keys.)
STRING_KEY_TABLES = ("variables",)


def _constant_prefix(text, unknown):
    """The prefix p if text is `unknown` (p = "") or Concat((Const(p), unknown)); else None."""
    if text == unknown:
        return ""
    if (
        isinstance(text, Concat)
        and len(text.parts) == 2
        and isinstance(text.parts[0], Const)
        and isinstance(text.parts[0].value, str)
        and text.parts[1] == unknown
    ):
        return text.parts[0].value
    return None


def rewrite_any(node):
    """The rewritten form of a supported Any; anything else is returned unchanged."""
    if not isinstance(node, Any) or len(node.bound) != 1:
        return node
    condition = node.condition
    if not isinstance(condition, And) or len(condition.conditions) != 2:
        return node
    match, has_key = condition.conditions
    if not isinstance(match, Match) or not isinstance(has_key, HasKey) or match.text != has_key.key:
        return node
    prefix = _constant_prefix(match.text, node.bound[0])
    if prefix is None:
        return node
    try:
        re.compile(match.pattern)
    except re.error:
        return node
    table = has_key.table
    if not (isinstance(table, Ref) and table.name == ENV and table.attr in STRING_KEY_TABLES):
        return node
    return NonEmpty(MatchFilter(PrefixFilter(Keys(table), prefix), match.pattern))


def _rebuild(node, f):
    """`node` with f applied to each child IR node (fields that are IR nodes or tuples of
    them), in field order; other fields (names, patterns, constants) are kept."""

    def child(value):
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return f(value)
        if isinstance(value, tuple):
            return tuple(child(v) for v in value)
        return value

    if isinstance(node, Const):  # a Const's value is data, not IR
        return node
    changes = {fld.name: child(getattr(node, fld.name)) for fld in dataclasses.fields(node)}
    return dataclasses.replace(node, **changes)


def simplify(expr):
    """Applies rewrite_any to every Any in `expr`, innermost first; nothing else changes."""
    expr = _rebuild(expr, simplify)
    return rewrite_any(expr) if isinstance(expr, Any) else expr
