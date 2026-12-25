"""Completion equations generated from a source grammar (source.py).

    system = completion_equations(grammar)
    print(format_equations(system))

For each grammar rule r (lexical rules excluded), two summary relations over r's parameter
kinds:
    CanFinish_r(args)        some complete derivation of r(args) exists
    CanFinishEmpty_r(args)   some derivation of r(args) consuming zero characters exists

Each relation is defined by one equation: the union of one branch per production of r.
A branch is a generalized projection of a join:
    Project[head terms](atom Join atom Join ...)
meaning { head(s) | s is an assignment of the production's variables satisfying every
atom }. The head terms are the production's head, unchanged: constants, repeated variables
and list patterns stay as written. Every other variable (locals, witnesses) is projected
away. Rule references stay references to summaries, including recursive ones; the grammar
is never inlined.

Atoms
    Apply(Summary(mode, c), args)       a child rule's summary in the same mode
    Apply(EnvRelation(name), args)      a source env relation (symbolic)
    Apply(PureRelation(name), args)     a source pure relation, kept symbolic: its ground
                                        check decides ground instances only, so generating
                                        an equation does not establish that it can be solved
    Apply(Lexeme(L), (x,))              some token w with re.fullmatch(L.pattern, w), w not
                                        in L.reserved, and L's capture group of w equal to x
                                        (the capture need not be the whole token)
    Apply(EmptyLexeme(L), (x,))         the same with w = ""
    Equal(left, right)                  source equality, as written
    InDomain(kind, t)                   the value of t is in the declared domain of kind

Translation of a production, per mode:
    rule reference          Apply(Summary(mode, rule), args)
    lexical reference       finish: Apply(Lexeme(L), (t,)); empty: Apply(EmptyLexeme(L), (t,))
                            if L accepts "" (the pattern matches "" and "" is not reserved),
                            otherwise the branch is impossible and is dropped
    literal text            finish: success (no atom); empty: the branch is dropped
                            (literal text is non-empty)
    where constraints       Apply(EnvRelation | PureRelation, args), or the Equal
    guards                  InDomain for every head argument (in parameter order, including
                            Constant, Nil and Cons heads: a constructed value is not
                            automatically in its domain), every non-variable lexical capture
                            term, and every variable (first-occurrence order). No guard is
                            omitted because a variable looks bound: a lexical capture must be
                            in its kind's declared domain (e.g. not a reserved word), not only
                            accepted by the regex. Eliminating guards needs a later, explicit
                            justification.
Atom order: body order, then constraints sorted by printed form, then guards.

Layout. Whitespace between tokens does not change whether a derivation exists, provided
the layout pattern accepts the empty string (so tokens may also be adjacent, and a
zero-character derivation has no layout). Generation requires re.fullmatch(layout, "") and
raises Unsupported otherwise.

Semantics. The system denotes its least fixed point: the smallest relations satisfying
every equation. Recursive equations therefore describe finite successful derivations; a
cycle without a productive base case (e.g. r ::= r) does not justify itself and yields the
empty relation. No solver is implemented here.
"""

import re
from dataclasses import dataclass
from typing import Any

from .source import (
    Atom, Cons, Constant, Equal, LexicalRule, ListOf, LiteralText, Nil, RelationRef, RuleRef, SourceError,
    ValueKind, Variable, validate_source, variable_kinds,
)

FINISH, EMPTY = "finish", "empty"


class Unsupported(SourceError):
    """The grammar uses a feature that completion-equation generation does not support."""


@dataclass(frozen=True)
class Summary:
    mode: str  # FINISH or EMPTY
    rule: str

    @property
    def name(self):
        return ("CanFinish_" if self.mode == FINISH else "CanFinishEmpty_") + self.rule


@dataclass(frozen=True)
class EnvRelation:
    name: str


@dataclass(frozen=True)
class PureRelation:
    name: str


@dataclass(frozen=True)
class Lexeme:
    rule: str


@dataclass(frozen=True)
class EmptyLexeme:
    rule: str


@dataclass(frozen=True)
class Apply:
    relation: Any
    args: tuple


@dataclass(frozen=True)
class InDomain:
    kind: Any
    term: Any


@dataclass(frozen=True)
class StartsWith:
    """The text value of `term` starts with the string `prefix` (a filter; used by prefix
    queries for a partially scanned lexical capture, not by completion equations)."""

    term: Any
    prefix: str


@dataclass(frozen=True)
class Branch:
    head: tuple  # the production's head terms
    atoms: tuple  # a conjunction
    projected: tuple  # sorted names of the variables not in the head


@dataclass(frozen=True)
class Equation:
    summary: Summary
    parameter_kinds: tuple
    branches: tuple  # a union; () is the empty relation


@dataclass(frozen=True)
class EquationSystem:
    equations: tuple  # every CanFinish equation in rule order, then every CanFinishEmpty one

    def equation(self, name):
        for e in self.equations:
            if e.summary.name == name:
                return e
        raise KeyError(name)


def completion_equations(grammar):
    validate_source(grammar)
    if re.fullmatch(grammar.layout, "") is None:
        raise Unsupported(f"layout {grammar.layout!r} does not accept the empty string")
    equations = []
    for mode in (FINISH, EMPTY):
        for signature in grammar.signatures:
            branches = (_branch(p, mode, grammar) for p in grammar.alternatives(signature.name))
            equations.append(Equation(Summary(mode, signature.name), signature.parameter_kinds,
                                      tuple(b for b in branches if b is not None)))
    return EquationSystem(tuple(equations))


def _accepts_empty(lexical):
    return re.fullmatch(lexical.pattern, "") is not None and "" not in lexical.reserved


def item_atoms(item, mode, grammar):
    """The atoms of one body item in `mode`, or None if the item makes the branch impossible
    (literal text or a lexical rule rejecting "" in EMPTY mode)."""
    if isinstance(item, LiteralText):
        return None if mode == EMPTY else ()
    callee = grammar.signature(item.rule)
    if isinstance(callee, LexicalRule):
        if mode == EMPTY and not _accepts_empty(callee):
            return None
        return (Apply((Lexeme if mode == FINISH else EmptyLexeme)(callee.name), item.args),)
    return (Apply(Summary(mode, item.rule), item.args),)


def constraint_atoms(p, grammar):
    """The production's where constraints as atoms, sorted by printed form."""
    constraints = [c if isinstance(c, Equal) else
                   Apply((PureRelation if grammar.relation(c.name).kind == "pure" else EnvRelation)(c.name), c.args)
                   for c in p.where]
    return sorted(constraints, key=format_atom)


def production_guards(p, grammar):
    """InDomain guards: every head argument (parameter order), every non-variable lexical
    capture term, then every variable in first-occurrence order (head, body references,
    sorted constraints); identical guards once."""
    kinds = variable_kinds(grammar, p)
    guards = [InDomain(kind, term) for term, kind in zip(p.head, grammar.signature(p.rule).parameter_kinds)]
    references = tuple(i for i in p.body if isinstance(i, RuleRef))
    for item in references:
        callee = grammar.signature(item.rule)
        if isinstance(callee, LexicalRule) and not isinstance(item.args[0], Variable):
            guards.append(InDomain(callee.kind, item.args[0]))
    order = _ordered_variables((p.head, references, tuple(constraint_atoms(p, grammar))))
    guards.extend(InDomain(kinds[name], Variable(name)) for name in order)
    return list(dict.fromkeys(guards))


def _branch(p, mode, grammar):
    """The production's branch in `mode`, or None if the branch is impossible."""
    atoms = []
    for item in p.body:
        translated = item_atoms(item, mode, grammar)
        if translated is None:
            return None
        atoms.extend(translated)
    atoms.extend(constraint_atoms(p, grammar))
    atoms.extend(g for g in production_guards(p, grammar) if g not in atoms)
    head_names = set(_ordered_variables(p.head))
    order = _ordered_variables((p.head, tuple(atoms)))
    return Branch(tuple(p.head), tuple(atoms), tuple(sorted(n for n in order if n not in head_names)))


def _ordered_variables(term, found=None):
    """Variable names in first-occurrence order."""
    found = {} if found is None else found
    if isinstance(term, Variable):
        found.setdefault(term.name, None)
    elif isinstance(term, Cons):
        _ordered_variables(term.head, found)
        _ordered_variables(term.tail, found)
    elif isinstance(term, (Apply, RelationRef, RuleRef)):
        _ordered_variables(term.args, found)
    elif isinstance(term, Equal):
        _ordered_variables(term.left, found)
        _ordered_variables(term.right, found)
    elif isinstance(term, (InDomain, StartsWith)):
        _ordered_variables(term.term, found)
    elif isinstance(term, tuple):
        for t in term:
            _ordered_variables(t, found)
    return list(found)


# Printer


def format_kind(kind):
    if isinstance(kind, ListOf):
        return f"List[{format_kind(kind.element)}]"
    if isinstance(kind, ValueKind):
        return kind.name
    return repr(kind)


def _format_value(value):
    if isinstance(value, Atom):
        return value.name
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, tuple):
        return "[" + ", ".join(_format_value(v) for v in value) + "]"
    return repr(value)


def format_term(term):
    if isinstance(term, Variable):
        return term.name
    if isinstance(term, Constant):
        return _format_value(term.value)
    if isinstance(term, (Nil, Cons)):
        items = []
        while isinstance(term, Cons):
            items.append(format_term(term.head))
            term = term.tail
        rest = "" if isinstance(term, Nil) else " | " + format_term(term)
        return "[" + ", ".join(items) + rest + "]"
    raise TypeError(f"not a term: {term!r}")


def _relation_name(r):
    if isinstance(r, Summary):
        return r.name
    if isinstance(r, Lexeme):
        return f"Lexeme[{r.rule}]"
    if isinstance(r, EmptyLexeme):
        return f"EmptyLexeme[{r.rule}]"
    return r.name


def format_atom(atom):
    if isinstance(atom, Apply):
        return f"{_relation_name(atom.relation)}({', '.join(format_term(t) for t in atom.args)})"
    if isinstance(atom, Equal):
        return f"{format_term(atom.left)} = {format_term(atom.right)}"
    if isinstance(atom, InDomain):
        return f"InDomain[{format_kind(atom.kind)}]({format_term(atom.term)})"
    if isinstance(atom, StartsWith):
        return f"StartsWith({format_term(atom.term)}, {_format_value(atom.prefix)})"
    raise TypeError(f"not an atom: {atom!r}")


def format_branch(branch, indent="    "):
    """Project[head](
           atom
           Join atom ...)   one atom per line; an empty join prints True."""
    atoms = [format_atom(a) for a in branch.atoms] or ["True"]
    inner = indent + "    "
    lines = [f"Project[{', '.join(format_term(t) for t in branch.head)}]("]
    lines.extend(inner + ("" if i == 0 else "Join ") + a for i, a in enumerate(atoms))
    return "\n".join(lines) + ")"


def format_equation(equation):
    name = equation.summary.name
    lines = [f"{name} : ({', '.join(format_kind(k) for k in equation.parameter_kinds)})"]
    if not equation.branches:
        return "\n".join(lines + [f"{name} = Empty"])
    lines.append(f"{name} =")
    lines.extend(("    " if i == 0 else "    Union ") + format_branch(b) for i, b in enumerate(equation.branches))
    return "\n".join(lines)


def format_equations(system):
    return "\n\n".join(format_equation(e) for e in system.equations) + "\n"
