"""Child requirements and prefix queries on the relational source IR (source.py), built from
explicit rule parameters and completion summaries (equations.py). This is the new path; the
legacy leaf-flattening path (prefix.py, hooks.py) is unchanged.

Nothing here parses or advances a parser: the caller supplies cursors. The helpers enter_child,
after_lexical, after_literal and complete_child only build cursors and facts for a position the
caller has decided on.

Cursor (one production occurrence):
    production    the source Production (original variable names; every query renames each
                  scope apart, see "Scopes")
    position      a boundary before body item `position` (0 .. len(body); len(body) = the end)
    facts         MatchedPrefixFacts: atoms over the production's variables describing what
                  the items before `position` actually matched: Equal(capture, "text") for a
                  lexical item; for a completed child, the child's own facts and constraints
                  (complete_child), never its general completion summary
    requirement   ParentRequirement: a query (equations.Branch) whose head terms correspond to
                  this production's head positions, or None; normally child_requirement of the
                  continuation
    continuation  the parent occurrence, positioned at the RuleRef this occurrence expands, or
                  None at the root
    partial       text scanned inside body item `position`, or None (a boundary): inside a
                  whole-text (group 0) lexical capture, its text so far; inside literal text, a
                  proper prefix of that text

Templates (position_template, cached per grammar, production and position; reusable):
    constraints   the production's where constraints and domain guards
    rest          completion conditions of the items from a position to the end, in mode
                  COMPLETE (CanFinish_c, Lexeme; literal text succeeds) or STOP (CanFinishEmpty_c,
                  EmptyLexeme; literal text, or a lexical rule rejecting "", is impossible)

Child requirement (cursor positioned at a RuleRef c(args)):
    ChildRequirement = Project[args](ParentRequirement Join MatchedPrefixFacts
                                     Join ProductionConstraintsAndDomains
                                     Join CompletionConditionsForRemainingItems)
The current child's own completion is excluded; can_enter joins CanFinish_c(args) to the
requirement. The requirement is a projection for querying the child only: the parent keeps its
full state in the child's continuation, so when the child completes, complete_child joins the
child's actual facts into that parent (and only that parent), keeping every correlation.

Prefix query (prefix_query): whether a cursor, together with all its ancestors, has a valid
continuation. Every frame contributes its facts, constraints and the completion of its items
after the current one; each non-top frame's current RuleRef arguments are equated with the
next frame's head; the root contributes its requirement. The top frame contributes, at a
boundary, the completion of its items from `position`; inside a partial capture t of lexical
rule L, Lexeme[L](t) and StartsWith(t, partial) (COMPLETE) or t = partial (STOP), then the items
after it; inside literal text, the items after it (COMPLETE: the rest of the literal is fixed
text) or nothing (STOP: impossible, the literal is unfinished). Mode COMPLETE asks for some eventual completion; STOP asks whether the whole
continuation can end with no further input (empty-completion conditions throughout).
Alternative cursors are combined with OR (can_complete, can_stop).

Scopes: every query renames each variable scope apart with fresh names (_FreshNames). In a
prefix query every frame is renamed (tag "@k", k: its depth) and so is the root requirement
("@r"); in a child requirement the parent requirement is renamed ("@r") and the parent's own
variables stay; a completed child's facts are renamed (tag "^i", i: the parent's position) and
the parent's variables and facts stay. A variable x of a renamed scope becomes x + tag when that
name is free, otherwise x + tag + "#n" with the first free n >= 2; a name is free if it is
neither visible in the result unrenamed (the parent's production variables and facts) nor
already allocated. So equal names in different occurrences (e.g. the same recursive production
at two depths) never meet, whatever the source names are (source names such as "X^0" or "T@1"
are legal), and the only connections between scopes are the explicit equalities: a child
reference's arguments = the child's head, a requirement's head = the production's head.

Evaluation reuses the solved summaries (equation_solver.solve on the completion equations) and
the solver's branch planner. Nothing is registered as a new fixed-point system, and no string
is enumerated: a variable bound only by lexical or StartsWith filters raises Unsupported, as do
partial captures of a group other than 0.
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

from .equation_simplify import simplify_branch
from .equation_solver import _Context, evaluate_branch, plan_branch, solve
from .equations import (
    EMPTY, FINISH, Apply, Branch, InDomain, Lexeme, StartsWith, Summary, Unsupported, completion_equations,
    constraint_atoms, item_atoms, production_guards,
)
from .source import Cons, Constant, Equal, LexicalRule, LiteralText, RuleRef, SourceError, Variable

COMPLETE, STOP = FINISH, EMPTY


@dataclass(frozen=True)
class Cursor:
    production: Any
    position: int
    facts: tuple = ()
    requirement: Any = None
    continuation: Any = field(default=None, repr=False)
    partial: Any = None


@dataclass(frozen=True)
class PositionTemplate:
    production: Any
    position: int
    constraints: tuple  # where constraints and domain guards
    complete_rest: tuple  # COMPLETE conditions of the items from `position` on
    stop_rest: Any  # STOP conditions of the items from `position` on, or None (impossible)

    def rest(self, mode):
        return self.complete_rest if mode == COMPLETE else self.stop_rest


# Templates


@lru_cache(maxsize=None)
def position_template(grammar, production, position):
    constraints = tuple(constraint_atoms(production, grammar)) + tuple(production_guards(production, grammar))
    return PositionTemplate(production, position, constraints, _rest(grammar, production, position, COMPLETE),
                            _rest(grammar, production, position, STOP))


def templates(grammar):
    """{(rule, alternative index, position): PositionTemplate} for every production position."""
    return {(p.rule, i, k): position_template(grammar, p, k)
            for s in grammar.signatures for i, p in enumerate(grammar.alternatives(s.name))
            for k in range(len(p.body) + 1)}


def _rest(grammar, production, start, mode):
    atoms = []
    for item in production.body[start:]:
        translated = item_atoms(item, mode, grammar)
        if translated is None:
            return None
        atoms.extend(translated)
    return tuple(atoms)


# Cursor helpers (no parsing: the caller decides every step)


def _item(cursor):
    body = cursor.production.body
    if not 0 <= cursor.position < len(body):
        raise SourceError(f"position {cursor.position} of {cursor.production.rule!r} has no current item")
    return body[cursor.position]


def enter_child(grammar, cursor, alternative):
    """The cursor at the start of production `alternative` of the child at cursor's position,
    with the child requirement and `cursor` as its continuation."""
    item = _item(cursor)
    if not isinstance(item, RuleRef) or isinstance(grammar.signature(item.rule), LexicalRule):
        raise SourceError(f"item {cursor.position} of {cursor.production.rule!r} is not a child rule reference")
    alternatives = grammar.alternatives(item.rule)
    if not 0 <= alternative < len(alternatives):
        raise SourceError(f"{item.rule!r} has no alternative {alternative}")
    return Cursor(alternatives[alternative], 0, (), child_requirement(grammar, cursor), cursor)


def after_lexical(grammar, cursor, text):
    """`cursor` advanced past its current lexical item, which matched `text` completely."""
    item = _item(cursor)
    callee = grammar.signature(item.rule) if isinstance(item, RuleRef) else None
    if not isinstance(callee, LexicalRule):
        raise SourceError(f"item {cursor.position} of {cursor.production.rule!r} is not a lexical item")
    capture = callee.capture(text)
    if capture is None:
        raise SourceError(f"{text!r} is not a {callee.name} token")
    fact = Equal(item.args[0], Constant(capture, callee.kind))
    return replace(cursor, position=cursor.position + 1, facts=cursor.facts + (fact,), partial=None)


def after_literal(cursor):
    if not isinstance(_item(cursor), LiteralText):
        raise SourceError(f"item {cursor.position} of {cursor.production.rule!r} is not literal text")
    return replace(cursor, position=cursor.position + 1, partial=None)


def complete_child(grammar, child):
    """The continuation (parent) advanced past the child, with the child's actual matched facts
    and constraints, renamed apart, equated with the parent's arguments for it."""
    parent = child.continuation
    if child.position != len(child.production.body) or child.partial is not None:
        raise SourceError("the child is not at the end of its production")
    item = _item(parent)
    own = child.facts + position_template(grammar, child.production, child.position).constraints
    names = _FreshNames(_scope_names(grammar, parent)).scope((own, child.production.head), f"^{parent.position}")
    facts = rename(own, names)
    links = tuple(Equal(arg, rename(h, names)) for arg, h in zip(item.args, child.production.head, strict=True))
    return replace(parent, position=parent.position + 1, facts=parent.facts + facts + links, partial=None)


# Child requirements


def child_requirement(grammar, cursor):
    """The ChildRequirement for the RuleRef at cursor's position (head: its arguments)."""
    item = _item(cursor)
    if cursor.partial is not None or not isinstance(item, RuleRef) or isinstance(grammar.signature(item.rule), LexicalRule):
        raise SourceError(f"item {cursor.position} of {cursor.production.rule!r} is not a child rule reference")
    template = position_template(grammar, cursor.production, cursor.position + 1)
    fresh = _FreshNames(_scope_names(grammar, cursor))
    atoms = list(_requirement_atoms(cursor.requirement, cursor.production.head, fresh))
    atoms += list(cursor.facts) + list(template.constraints) + list(template.complete_rest)
    return _query(item.args, atoms)


def can_enter(grammar, cursor, env, relations):
    """Whether some completion of the child at cursor's position satisfies its requirement."""
    requirement = child_requirement(grammar, cursor)
    item = _item(cursor)
    check = _query(requirement.head, requirement.atoms + (Apply(Summary(FINISH, item.rule), item.args),))
    return bool(evaluate_query(check, grammar, env, relations))


def requirement_rows(grammar, cursor, env, relations):
    """The child argument tuples the requirement allows (without the child's own completion)."""
    return evaluate_query(child_requirement(grammar, cursor), grammar, env, relations)


# Prefix queries


def frames(cursor):
    """The cursors from the root to `cursor`."""
    out = []
    while cursor is not None:
        out.append(cursor)
        cursor = cursor.continuation
    return out[::-1]


def prefix_query(grammar, cursor, mode=COMPLETE):
    """The query (head ()) whose non-emptiness means that `cursor` with its ancestors has a
    valid continuation in `mode`; None if that is statically impossible."""
    stack = frames(cursor)
    owns = []  # per frame: (its atoms, its current reference's arguments or ())
    for depth, frame in enumerate(stack):
        if depth == len(stack) - 1:
            rest, args = _top_rest(grammar, frame, mode), ()
        else:
            item, child = _item(frame), stack[depth + 1]
            if not isinstance(item, RuleRef) or item.rule != child.production.rule:
                raise SourceError(f"frame {depth} ({frame.production.rule!r}) is not at a reference to "
                                  f"{child.production.rule!r}")
            rest, args = position_template(grammar, frame.production, frame.position + 1).rest(mode), item.args
        if rest is None:
            return None
        owns.append((frame.facts + position_template(grammar, frame.production, frame.position).constraints + rest, args))
    fresh = _FreshNames()
    names = [fresh.scope((own, args, frame.production.head), f"@{depth}")
             for depth, (frame, (own, args)) in enumerate(zip(stack, owns))]
    atoms = list(_requirement_atoms(stack[0].requirement, rename(stack[0].production.head, names[0]), fresh))
    for depth, (own, args) in enumerate(owns):
        if args:
            child_head = stack[depth + 1].production.head
            atoms += [Equal(rename(a, names[depth]), rename(h, names[depth + 1]))
                      for a, h in zip(args, child_head, strict=True)]
        atoms += rename(own, names[depth])
    return simplify_branch(Branch((), tuple(atoms), ()))


def _top_rest(grammar, cursor, mode):
    template = position_template(grammar, cursor.production, cursor.position)
    if cursor.partial is None:
        return template.rest(mode)
    item = _item(cursor)
    if isinstance(item, LiteralText):
        partial = cursor.partial
        if not (isinstance(partial, str) and 0 < len(partial) < len(item.text) and item.text.startswith(partial)):
            raise SourceError(f"partial {partial!r} is not a proper prefix of literal {item.text!r}")
        return None if mode == STOP else position_template(grammar, cursor.production, cursor.position + 1).rest(mode)
    callee = grammar.signature(item.rule) if isinstance(item, RuleRef) else None
    if not isinstance(callee, LexicalRule):
        raise Unsupported(f"a partial text is supported only inside a lexical item or literal text, not item "
                          f"{cursor.position} of {cursor.production.rule!r}")
    if callee.group != 0:
        raise Unsupported(f"partial capture in lexical rule {callee.name!r}: group {callee.group}; only "
                          "whole-text captures (group 0) are supported")
    after = position_template(grammar, cursor.production, cursor.position + 1).rest(mode)
    if after is None:
        return None
    capture = item.args[0]
    if mode == COMPLETE:
        here = (Apply(Lexeme(callee.name), (capture,)), StartsWith(capture, cursor.partial))
    else:
        here = (Apply(Lexeme(callee.name), (capture,)), Equal(capture, Constant(cursor.partial, callee.kind)))
    return here + after


def can_complete(grammar, cursors, env, relations):
    """Whether any of the alternative cursors has some valid complete continuation."""
    return any(evaluate_query(prefix_query(grammar, c, COMPLETE), grammar, env, relations) for c in cursors)


def can_stop(grammar, cursors, env, relations):
    """Whether any of the alternative cursors is complete with no further input."""
    return any(evaluate_query(prefix_query(grammar, c, STOP), grammar, env, relations) for c in cursors)


# Evaluation


def summaries(grammar, env):
    """The solved completion summaries (CanFinish_r, CanFinishEmpty_r) for `env`."""
    return solve(completion_equations(grammar), grammar, env)


def evaluate_query(query, grammar, env, relations):
    """The head tuples of `query` (a Branch) over the solved `relations`; None is empty."""
    if query is None:
        return set()
    return evaluate_branch(query, plan_branch(query, grammar, "query"), _Context(grammar, env, relations))


# Helpers


def requirement(head, *atoms):
    """A requirement query: `head` terms (one per parameter of the rule it constrains)."""
    return _query(tuple(head), atoms, simplify=False)


def _requirement_atoms(requirement, head, fresh):
    """`requirement`'s atoms in their own scope (fresh names, tag "@r"), its head equated with
    `head`."""
    if requirement is None:
        return ()
    names = fresh.scope((requirement.head, requirement.atoms), "@r")
    links = tuple(Equal(rename(r, names), h) for r, h in zip(requirement.head, head, strict=True))
    return rename(requirement.atoms, names) + links


class _FreshNames:
    """Allocates variable names for renaming scopes apart. `reserved`: names that stay visible
    unrenamed. scope(terms, tag) maps each variable name x in `terms` to x + tag if that name is
    neither reserved nor allocated before, otherwise to x + tag + "#n" with the first such n >= 2.
    Allocated names are distinct from the reserved names and from each other."""

    def __init__(self, reserved=()):
        self.used = set(reserved)

    def scope(self, terms, tag):
        names = {}
        for name in sorted(_names(terms)):
            fresh, n = name + tag, 1
            while fresh in self.used:
                n += 1
                fresh = f"{name}{tag}#{n}"
            self.used.add(fresh)
            names[name] = fresh
        return names


def _scope_names(grammar, cursor):
    """Every variable name of cursor's occurrence: its production's variables (the guards cover
    them all) and the names in its facts."""
    return _names((cursor.production.head, position_template(grammar, cursor.production, 0).constraints, cursor.facts))


def _query(head, atoms, simplify=True):
    used = set().union(*(_names(a) for a in atoms)) if atoms else set()
    branch = Branch(tuple(head), tuple(atoms), tuple(sorted(used - _names(tuple(head)))))
    return (simplify_branch(branch) or branch) if simplify else branch


def rename(x, names):
    """`x` (a term, atom or tuple) with every variable name in `names` ({old: new}) replaced;
    other names are unchanged."""
    if isinstance(x, Variable):
        return Variable(names.get(x.name, x.name))
    if isinstance(x, Cons):
        return Cons(rename(x.head, names), rename(x.tail, names))
    if isinstance(x, Apply):
        return Apply(x.relation, rename(x.args, names))
    if isinstance(x, Equal):
        return Equal(rename(x.left, names), rename(x.right, names))
    if isinstance(x, InDomain):
        return InDomain(x.kind, rename(x.term, names))
    if isinstance(x, StartsWith):
        return StartsWith(rename(x.term, names), x.prefix)
    if isinstance(x, tuple):
        return tuple(rename(t, names) for t in x)
    return x


def _names(x):
    if isinstance(x, Variable):
        return {x.name}
    if isinstance(x, Cons):
        return _names(x.head) | _names(x.tail)
    if isinstance(x, Apply):
        return _names(x.args)
    if isinstance(x, Equal):
        return _names(x.left) | _names(x.right)
    if isinstance(x, (InDomain, StartsWith)):
        return _names(x.term)
    if isinstance(x, tuple):
        return set().union(*(_names(t) for t in x)) if x else set()
    return set()
