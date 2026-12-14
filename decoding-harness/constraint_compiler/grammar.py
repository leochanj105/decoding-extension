"""Grammar metadata, kept separate from the constraint IR. Each rule maps either to
Lexical(pattern) (a lexical leaf: its whole text matches the pattern, and it has no
children) or to its production: a tuple of parts in order, each a labeled Child or a
Literal terminal. This is written by hand; there is no grammar parser.
"""

from dataclasses import dataclass

from .ir import IRError


@dataclass(frozen=True)
class Child:
    label: str  # distinct within its rule, so repeated child rules are told apart
    rule: str


@dataclass(frozen=True)
class Literal:
    text: str  # a terminal string in a production, e.g. "."


@dataclass(frozen=True)
class Lexical:
    """Marks a lexical leaf rule; its whole text must match `pattern` (a Python regex, matched
    with re.fullmatch)."""

    pattern: str


def _entry(grammar, rule):
    if rule not in grammar:
        raise IRError(f"rule {rule!r} is not in the grammar")
    return grammar[rule]


def is_lexical(grammar, rule):
    return isinstance(_entry(grammar, rule), Lexical)


def lexical_pattern(grammar, rule):
    entry = _entry(grammar, rule)
    if not isinstance(entry, Lexical):
        raise IRError(f"rule {rule!r} is not lexical")
    return entry.pattern


def parts(grammar, rule):
    """The production's parts in order; () for a lexical leaf."""
    entry = _entry(grammar, rule)
    return () if isinstance(entry, Lexical) else entry


def children(grammar, rule):
    """The production's Child parts, in order; () for a lexical leaf."""
    return tuple(part for part in parts(grammar, rule) if isinstance(part, Child))
