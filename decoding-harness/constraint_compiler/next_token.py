"""Symbolic next-token constraints: every way the next token's characters, TokenChar(0), ...,
TokenChar(length - 1), can be placed by the parser, each with the condition under which that
placement is valid, built from the existing condition builders. Nothing is evaluated; the Env
stays a free input, and the TokenChars stay free.

The parser state is a stack of frames, the root first. A parent frame stays at the child it
entered until that child completes. Every successor builds new frames; no state is changed.
Nonrecursive grammars only (leaf_sequence rejects recursion).
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any as TypingAny

from .grammar import Literal, is_lexical, lexical_pattern, parts
from .ir import And, Any, Const, Eq, Match, Or, TokenChar
from .prefix import EntryState, PrefixState, can_enter, complete_condition, prefixify, requirement_for
from .reachability import compile_reachability
from .summary import concat


@dataclass(frozen=True)
class Frame:
    rule: str
    label: str  # this frame's child label in its parent ("" for the root)
    inherited: TypingAny  # the ChildRequirement from the parent, or None for the root
    completed: Mapping  # leaf path (relative to rule) -> text, for every completed leaf
    position: int = 0  # the next part of the production (a non-lexical rule)
    offset: int = 0  # characters of the Literal at `position` already scanned
    scanned: TypingAny = Const("")  # a lexical rule: its text so far


@dataclass(frozen=True)
class ParseState:
    stack: tuple  # Frames, root first; the last one is active


@dataclass(frozen=True)
class Edge:
    kind: str  # "enter", "scan" or "complete"
    label: str  # enter/complete: the child's label; scan: the literal character, or "" in a leaf
    condition: TypingAny
    next_state: ParseState

    @property
    def consumed(self):
        return 1 if self.kind == "scan" else 0


@dataclass(frozen=True)
class Path:
    trace: tuple  # Edges, in order
    end_state: ParseState
    condition: TypingAny  # every edge's condition, then end_condition(end_state)


def _leaf_state(frame):
    return PrefixState(completed={}, active_leaf=(), scanned=frame.scanned)


def _entry(grammar, summaries, frame, child):
    """The requirement `frame` passes to `child`, entered at its current position."""
    entry = EntryState(frame.completed, (child.label,))
    return requirement_for(grammar, summaries.summary(frame.rule), entry, frame.inherited)


def successors(grammar, summaries, state, next_char):
    """The edges out of `state`; `next_char` (a TokenChar) is what a scan edge consumes."""
    *parents, frame = state.stack
    summary = summaries.summary(frame.rule)
    edges = []

    def complete(condition, texts):
        """Pop `frame`; its parent records `texts` under the child's label and moves on."""
        parent = parents[-1]
        recorded = {(frame.label,) + path: text for path, text in texts.items()}
        new_parent = replace(parent, completed={**parent.completed, **recorded}, position=parent.position + 1)
        edges.append(Edge("complete", frame.label, condition, ParseState((*parents[:-1], new_parent))))

    if is_lexical(grammar, frame.rule):
        candidate = replace(frame, scanned=concat((frame.scanned, next_char)) if frame.scanned != Const("") else next_char)
        suffix = prefixify(grammar, summary, _leaf_state(candidate), frame.inherited)
        lexical_prefix = Any(suffix.unknowns, suffix.grammar_condition)  # the leaf can still match
        edges.append(Edge("scan", "", And((lexical_prefix, compile_reachability(suffix))), ParseState((*parents, candidate))))
        if frame.scanned != Const("") and parents:
            texts = {(): frame.scanned}
            matched = Match(lexical_pattern(grammar, frame.rule), frame.scanned)
            complete(And((matched, complete_condition(grammar, summary, texts, frame.inherited))), texts)
        return tuple(edges)

    production = parts(grammar, frame.rule)
    if frame.position == len(production):
        if parents:  # a finished root has no outgoing edges
            complete(complete_condition(grammar, summary, frame.completed, frame.inherited), frame.completed)
        return tuple(edges)
    part = production[frame.position]
    if isinstance(part, Literal):
        advanced = frame.offset + 1
        moved = replace(frame, offset=advanced) if advanced < len(part.text) else replace(frame, position=frame.position + 1, offset=0)
        char = part.text[frame.offset]
        edges.append(Edge("scan", char, Eq(next_char, Const(char)), ParseState((*parents, moved))))
    else:
        requirement = _entry(grammar, summaries, frame, part)
        child = Frame(rule=part.rule, label=part.label, inherited=requirement, completed={})
        edges.append(Edge("enter", part.label, can_enter(grammar, requirement), ParseState((*parents, frame, child))))
    return tuple(edges)


def end_condition(grammar, summaries, state):
    """Whether the parse can continue from `state`, with the full parent context carried by the
    inherited requirements: inside a lexical leaf, its prefixification wrapped in Any; before a
    child, its entry condition; at a rule's end, its completion condition. The rest of a
    literal (and any literals after it) is fixed text: the condition is the one after them."""
    frame = state.stack[-1]
    summary = summaries.summary(frame.rule)
    if is_lexical(grammar, frame.rule):
        return compile_reachability(prefixify(grammar, summary, _leaf_state(frame), frame.inherited))
    production = parts(grammar, frame.rule)
    position = frame.position
    while position < len(production) and isinstance(production[position], Literal):
        position += 1
    if position == len(production):
        return complete_condition(grammar, summary, frame.completed, frame.inherited)
    return can_enter(grammar, _entry(grammar, summaries, frame, production[position]))


def enumerate_token(grammar, summaries, start_state, length=4):
    """(paths, combined condition) for the next `length` characters from `start_state`. A path
    stops right after its last scan; paths that cannot scan `length` characters (e.g. the root
    finishes) are dropped. `summaries` gives summary(rule), e.g. a SummaryCompiler."""
    paths = []

    def visit(state, used, conditions, trace):
        if used == length:
            paths.append(Path(trace, state, And((*conditions, end_condition(grammar, summaries, state)))))
            return
        for edge in successors(grammar, summaries, state, TokenChar(used)):
            visit(edge.next_state, used + edge.consumed, conditions + (edge.condition,), trace + (edge,))

    visit(start_state, 0, (), ())
    return tuple(paths), Or(tuple(path.condition for path in paths)) if paths else Const(False)


def describe(path):
    """A path's trace as text, e.g. "enter f1, enter n, scan c0, complete n, scan c1='.'"."""
    steps, used = [], 0
    for edge in path.trace:
        if edge.kind == "scan":
            steps.append(f"scan c{used}" + (f"={edge.label!r}" if edge.label else ""))
            used += 1
        else:
            steps.append(f"{edge.kind} {edge.label}")
    return ", ".join(steps)
