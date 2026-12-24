"""Source interface: parameterized grammar productions with declarative relational constraints.

This is a separate path from the ordered completion programs (ir.RuleSemantics); nothing
here runs or compiles a grammar yet. It defines the representation, its validation, and
small helpers.

Example: declaring, defining, and referencing a rule
    RuleSignature("atom", (ENV_KIND, TYPE))           declares atom(E, T): its parameter kinds
    Production("atom", (E, T),                        defines one alternative of atom:
               (RuleRef("identifier", (x,)),),          atom(E,T) ::= identifier(x)
               frozenset({RelationRef("Var", (E, x, T))}))   where Var(E,x,T)
    RuleRef("atom", (E, U))                           references atom inside another production's
                                                      body, e.g. expr(E,T) ::= atom(E,U) tail(E,U,T)

Parameter kinds and types
    A ValueKind classifies the values a parameter can hold: TYPE, NAME, ENV_KIND, or a list
    kind such as ListOf(TYPE). It is not a type of the language being generated. The concrete
    types (bool, point, ...) are values of kind TYPE: Atom(TYPE, "bool"). So in atom(E, T), T
    has kind TYPE, and the value bound to T is one concrete type.

Kinds and domains
    ValueKind(name) and ListOf(element) say nothing about finiteness. Each kind used by a
    grammar has a domain spec in Grammar.domains:
        TheEnv()                  the Env kind: one value per run, the Env itself; no constants
        EnvAtoms()                finite: the Atom(kind, name) values listed in RelEnv.atoms
        Strings(pattern, reserved)    unbounded: str values fully matching pattern, not reserved
        Suffixes(columns)         finite, for a ListOf kind: the list values in the given
                                  (relation, position) columns of the Env, plus all their
                                  suffixes (including the empty list)
    An Atom carries its kind, so atoms of two kinds are never confused, and an atom is never
    confused with a string.

    Values are checked at two levels:
    - structural, without an Env (validate_source, for constants): an Atom of the kind; a str
      the Strings spec accepts; a tuple whose elements are structurally valid, recursively.
      The Env kind has no constant values.
    - membership, against one Env (check_env, for constants and relation rows): structurally
      valid, and in the kind's domain in that Env (an atom listed in RelEnv.atoms; a list in
      the Suffixes domain; for strings, membership is the structural check).

Terms (patterns; parameters have no input/output direction)
    Variable(name)            production-local (fresh for every occurrence: see fresh)
    Constant(value, kind)
    Nil(kind)                 the empty list of a ListOf kind
    Cons(head, tail)          [head | tail]

Grammar
    RuleSignature(name, parameter_kinds)
    LexicalRule(name, kind, pattern, group=0, reserved=())
        a token rule with one parameter, its capture: re.fullmatch(pattern, token).group(group),
        rejected if the token is in reserved
    Production(rule, head, body, where=frozenset(), locals=frozenset())
        head: one term per parameter (matched as patterns, e.g. Cons(T, Ts))
        body: LiteralText(text) and RuleRef(rule, args) items in order; () is epsilon
        where: a set of constraints (a conjunction; no order)
        locals: names of relation-local variables (occurring only in where)
    Several productions of a rule are alternatives (disjunction).
    Grammar(signatures, lexical, productions, relations, domains, layout=r"\\s*")
        layout: the whitespace allowed between tokens (literals and lexical captures), never
        inside one.

Constraints
    RelationRef(name, args)   an application of a declared relation: any arity, any number of
                              matching rows
    Equal(left, right)        term equality
    RelationSignature(name, parameter_kinds, kind, check=None)
        kind "env": the rows come from RelEnv.relations[name]. The first parameter kind must
        be ENV_KIND; that argument denotes the Env and is not stored in rows.
        kind "pure": `check(*values)` is a ground checker on fully bound values (Env arguments
        excluded). It decides a ground instance only; it is not a prefix or completion solver.
        Later compiler phases must provide a supported lowering for each use of a pure
        relation, or reject the use.

Env
    RelEnv(atoms, relations): immutable. atoms: the finite atom values; relations:
    name -> set of complete rows (one row is one full signature, so its columns stay
    correlated; several rows may share a key).

validate_source(grammar) raises SourceError unless the grammar is well formed (declared
names, arity, kinds inferred per production, structurally valid constants, captures, domain
specs, layout, variable binding). check_env(grammar, env) raises SourceError unless the Env's
rows and the grammar's constants are members of their domains in that Env.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .ir import IRError


class SourceError(IRError):
    """The source grammar or an Env given for it is malformed."""


# Value kinds, values and domains


@dataclass(frozen=True)
class ValueKind:
    name: str


ENV_KIND = ValueKind("Env")


@dataclass(frozen=True)
class ListOf:
    element: Any  # a value kind


@dataclass(frozen=True)
class Atom:
    kind: ValueKind
    name: str


@dataclass(frozen=True)
class TheEnv:
    pass


@dataclass(frozen=True)
class EnvAtoms:
    pass


@dataclass(frozen=True)
class Strings:
    pattern: str
    reserved: frozenset = frozenset()


@dataclass(frozen=True)
class Suffixes:
    columns: tuple  # (relation name, argument position counting the Env argument)


# Terms


@dataclass(frozen=True)
class Variable:
    name: str


@dataclass(frozen=True)
class Constant:
    value: Any
    kind: Any


@dataclass(frozen=True)
class Nil:
    kind: Any  # a ListOf kind


@dataclass(frozen=True)
class Cons:
    head: Any
    tail: Any


# Constraints


@dataclass(frozen=True)
class RelationRef:
    name: str
    args: tuple


@dataclass(frozen=True)
class Equal:
    left: Any
    right: Any


# Grammar


@dataclass(frozen=True)
class RuleSignature:
    name: str
    parameter_kinds: tuple


@dataclass(frozen=True)
class LexicalRule:
    name: str
    kind: Any
    pattern: str
    group: int = 0
    reserved: frozenset = frozenset()

    @property
    def parameter_kinds(self):
        return (self.kind,)

    def capture(self, token):
        """The captured value of `token`, or None if this rule does not accept it."""
        m = re.fullmatch(self.pattern, token)
        return None if m is None or token in self.reserved else m.group(self.group)


@dataclass(frozen=True)
class LiteralText:
    text: str


@dataclass(frozen=True)
class RuleRef:
    rule: str
    args: tuple


@dataclass(frozen=True)
class Production:
    rule: str
    head: tuple
    body: tuple
    where: frozenset = frozenset()
    locals: frozenset = frozenset()


@dataclass(frozen=True)
class RelationSignature:
    name: str
    parameter_kinds: tuple
    kind: str  # "env" or "pure"
    check: Callable = None


@dataclass(frozen=True, eq=False)
class Grammar:
    signatures: tuple
    lexical: tuple
    productions: tuple
    relations: tuple
    domains: dict = field(default_factory=dict)
    layout: str = r"\s*"

    def __post_init__(self):
        object.__setattr__(self, "domains", MappingProxyType(dict(self.domains)))

    def signature(self, name):
        """The RuleSignature or LexicalRule called `name`."""
        for s in self.signatures + self.lexical:
            if s.name == name:
                return s
        raise SourceError(f"no rule {name!r}")

    def relation(self, name):
        for r in self.relations:
            if r.name == name:
                return r
        raise SourceError(f"no relation {name!r}")

    def alternatives(self, rule):
        return tuple(p for p in self.productions if p.rule == rule)


@dataclass(frozen=True, eq=False)
class RelEnv:
    atoms: frozenset
    relations: dict

    def __post_init__(self):
        object.__setattr__(self, "atoms", frozenset(self.atoms))
        object.__setattr__(self, "relations", MappingProxyType(
            {name: frozenset(tuple(row) for row in rows) for name, rows in self.relations.items()}))

    def rows(self, name):
        return self.relations.get(name, frozenset())


# Term helpers


def variables(term):
    """The variable names in a term, constraint, or tuple/frozenset of them."""
    if isinstance(term, Variable):
        return {term.name}
    if isinstance(term, Cons):
        return variables(term.head) | variables(term.tail)
    if isinstance(term, (RelationRef, RuleRef)):
        return variables(term.args)
    if isinstance(term, Equal):
        return variables(term.left) | variables(term.right)
    if isinstance(term, (tuple, frozenset)):
        return set().union(*(variables(t) for t in term))
    return set()


def constants(term):
    """The Constant terms in a term, constraint, body item, or tuple/frozenset of them."""
    if isinstance(term, Constant):
        yield term
    elif isinstance(term, Cons):
        yield from constants(term.head)
        yield from constants(term.tail)
    elif isinstance(term, (RelationRef, RuleRef)):
        yield from constants(term.args)
    elif isinstance(term, Equal):
        yield from constants(term.left)
        yield from constants(term.right)
    elif isinstance(term, (tuple, frozenset)):
        for t in term:
            yield from constants(t)


def _rename(term, suffix):
    if isinstance(term, Variable):
        return Variable(term.name + suffix)
    if isinstance(term, Cons):
        return Cons(_rename(term.head, suffix), _rename(term.tail, suffix))
    if isinstance(term, RelationRef):
        return RelationRef(term.name, _rename(term.args, suffix))
    if isinstance(term, Equal):
        return Equal(_rename(term.left, suffix), _rename(term.right, suffix))
    if isinstance(term, RuleRef):
        return RuleRef(term.rule, _rename(term.args, suffix))
    if isinstance(term, tuple):
        return tuple(_rename(t, suffix) for t in term)
    return term


def fresh(production, occurrence):
    """A copy of `production` with every variable renamed apart for this occurrence."""
    suffix = f"#{occurrence}"
    return Production(production.rule, _rename(production.head, suffix), _rename(production.body, suffix),
                      frozenset(_rename(c, suffix) for c in production.where),
                      frozenset(n + suffix for n in production.locals))


# Values: structural validity (no Env) and domain membership (one Env)


def structurally_valid(value, kind, grammar):
    """Whether `value` has the shape of a `kind` value, checked without an Env."""
    spec = grammar.domains.get(kind)
    if isinstance(spec, EnvAtoms):
        return isinstance(value, Atom) and value.kind == kind
    if isinstance(spec, Strings):
        return isinstance(value, str) and re.fullmatch(spec.pattern, value) is not None and value not in spec.reserved
    if isinstance(spec, Suffixes):
        return isinstance(value, tuple) and all(structurally_valid(v, kind.element, grammar) for v in value)
    return False  # TheEnv (no stored or constant values) or no domain


def domain(grammar, env, kind):
    """The finite domain of `kind` in `env`; raises SourceError for an unbounded kind."""
    spec = grammar.domains.get(kind)
    if isinstance(spec, TheEnv):
        return frozenset({env})
    if isinstance(spec, EnvAtoms):
        return frozenset(a for a in env.atoms if a.kind == kind)
    if isinstance(spec, Suffixes):
        lists = {row[position - 1] for name, position in spec.columns for row in env.rows(name)}
        return frozenset(value[i:] for value in lists for i in range(len(value) + 1)) | {()}
    raise SourceError(f"kind {kind!r} has no finite domain (spec {spec!r})")


def is_member(value, kind, grammar, env):
    """Whether `value` belongs to the domain of `kind` in `env`."""
    spec = grammar.domains.get(kind)
    if isinstance(spec, TheEnv):
        return value is env
    if not structurally_valid(value, kind, grammar):
        return False
    if isinstance(spec, Strings):
        return True
    if isinstance(spec, Suffixes) and not all(is_member(v, kind.element, grammar, env) for v in value):
        return False
    return value in domain(grammar, env, kind)


# Validation (structural; no Env)


def validate_source(grammar):
    _distinct([s.name for s in grammar.signatures + grammar.lexical], "rule")
    _distinct([r.name for r in grammar.relations], "relation")
    try:
        re.compile(grammar.layout)
    except (re.error, TypeError) as error:
        raise SourceError(f"bad layout pattern {grammar.layout!r}: {error}") from None
    used = set()
    for s in grammar.signatures + grammar.lexical + grammar.relations:
        used.update(s.parameter_kinds)
    for kind in used:
        _check_domain(kind, grammar)
    for r in grammar.relations:
        _check_relation(r)
    for lex in grammar.lexical:
        _check_lexical(lex, grammar)
    for p in grammar.productions:
        _check_production(p, grammar)
    for s in grammar.signatures:
        if not grammar.alternatives(s.name):
            raise SourceError(f"rule {s.name!r} has no production")


def _distinct(names, what):
    seen = set()
    for n in names:
        if n in seen:
            raise SourceError(f"{what} {n!r} is declared twice")
        seen.add(n)


def _kinds_in(kind):
    yield kind
    if isinstance(kind, ListOf):
        yield from _kinds_in(kind.element)


def _check_relation(r):
    if r.kind == "env":
        if not r.parameter_kinds or r.parameter_kinds[0] != ENV_KIND:
            raise SourceError(f"env relation {r.name!r}: the first parameter kind must be ENV_KIND")
        if r.check is not None:
            raise SourceError(f"env relation {r.name!r} takes its rows from the Env, not a check")
    elif r.kind == "pure":
        if not callable(r.check):
            raise SourceError(f"pure relation {r.name!r} needs a ground check")
    else:
        raise SourceError(f"relation {r.name!r}: kind must be 'env' or 'pure', got {r.kind!r}")


def _check_lexical(lex, grammar):
    try:
        compiled = re.compile(lex.pattern)
    except re.error as error:
        raise SourceError(f"lexical rule {lex.name!r}: bad pattern: {error}") from None
    if not 0 <= lex.group <= compiled.groups:
        raise SourceError(f"lexical rule {lex.name!r}: pattern has no group {lex.group}")
    if not isinstance(grammar.domains.get(lex.kind), Strings):
        raise SourceError(f"lexical rule {lex.name!r}: its kind {lex.kind!r} needs a Strings domain")


def _check_domain(kind, grammar):
    for k in _kinds_in(kind):
        spec = grammar.domains.get(k)
        if spec is None:
            raise SourceError(f"kind {k!r} has no domain")
        if isinstance(k, ListOf):
            if not isinstance(spec, Suffixes):
                raise SourceError(f"list kind {k!r}: domain must be Suffixes, got {spec!r}")
            for name, position in spec.columns:
                r = grammar.relation(name)
                if r.kind != "env" or not 0 < position < len(r.parameter_kinds) or r.parameter_kinds[position] != k:
                    raise SourceError(f"list kind {k!r}: column {(name, position)!r} is not an env column of that kind")
        elif not isinstance(spec, (TheEnv, EnvAtoms, Strings)):
            raise SourceError(f"kind {k!r}: domain must be TheEnv, EnvAtoms or Strings, got {spec!r}")
        elif isinstance(spec, Strings):
            try:
                re.compile(spec.pattern)
            except re.error as error:
                raise SourceError(f"kind {k!r}: bad Strings pattern: {error}") from None


def _check_production(p, grammar):
    where = f"production of {p.rule!r}"
    signature = grammar.signature(p.rule)
    if isinstance(signature, LexicalRule):
        raise SourceError(f"{where}: {p.rule!r} is a lexical rule")
    if not isinstance(p.where, frozenset) or not isinstance(p.locals, frozenset):
        raise SourceError(f"{where}: where and locals must be frozensets")
    kinds = {}  # variable name -> value kind

    def expect(term, kind, at):
        if isinstance(term, Variable):
            if kinds.setdefault(term.name, kind) != kind:
                raise SourceError(f"{where}, {at}: variable {term.name} is used as {kinds[term.name]!r} and {kind!r}")
        elif isinstance(term, Constant):
            if term.kind != kind:
                raise SourceError(f"{where}, {at}: constant {term.value!r} has kind {term.kind!r}, expected {kind!r}")
            if not structurally_valid(term.value, kind, grammar):
                raise SourceError(f"{where}, {at}: {term.value!r} is not a valid {kind!r} value")
        elif isinstance(term, Nil):
            if term.kind != kind or not isinstance(kind, ListOf):
                raise SourceError(f"{where}, {at}: [] of {term.kind!r} where {kind!r} is expected")
        elif isinstance(term, Cons):
            if not isinstance(kind, ListOf):
                raise SourceError(f"{where}, {at}: a list where {kind!r} is expected")
            expect(term.head, kind.element, at)
            expect(term.tail, kind, at)
        else:
            raise SourceError(f"{where}, {at}: not a term: {term!r}")

    def arguments(args, parameter_kinds, at):
        if not isinstance(args, tuple) or len(args) != len(parameter_kinds):
            raise SourceError(f"{where}, {at}: {len(args)} arguments, expected {len(parameter_kinds)}")
        for i, (a, k) in enumerate(zip(args, parameter_kinds)):
            expect(a, k, f"{at} argument {i}")

    arguments(p.head, signature.parameter_kinds, "head")
    for i, item in enumerate(p.body):
        if isinstance(item, LiteralText):
            if not isinstance(item.text, str) or not item.text:
                raise SourceError(f"{where}: body item {i}: literal text must be non-empty")
        elif isinstance(item, RuleRef):
            arguments(item.args, grammar.signature(item.rule).parameter_kinds, f"reference to {item.rule}")
        else:
            raise SourceError(f"{where}: body item {i} is not LiteralText or RuleRef: {item!r}")
    equalities = []
    for c in p.where:
        if isinstance(c, RelationRef):
            arguments(c.args, grammar.relation(c.name).parameter_kinds, c.name)
        elif isinstance(c, Equal):
            equalities.append(c)
        else:
            raise SourceError(f"{where}: not a constraint: {c!r}")
    pending = equalities
    while pending:  # an Equal takes its kind from whichever side already has one
        left = []
        for e in pending:
            k = _kind_of(e.left, kinds) or _kind_of(e.right, kinds)
            if k is None:
                left.append(e)
            else:
                expect(e.left, k, "Equal")
                expect(e.right, k, "Equal")
        if len(left) == len(pending):
            raise SourceError(f"{where}: cannot infer the kind of {left[0]!r}")
        pending = left

    bound = variables(p.head) | variables(tuple(i for i in p.body if isinstance(i, RuleRef)))
    constrained = variables(p.where)
    if p.locals & bound:
        raise SourceError(f"{where}: locals {sorted(p.locals & bound)} also occur in the head or body")
    if p.locals - constrained:
        raise SourceError(f"{where}: locals {sorted(p.locals - constrained)} occur in no constraint")
    if constrained - bound - p.locals:
        raise SourceError(f"{where}: {sorted(constrained - bound - p.locals)} occur only in where and are not declared locals")
    return kinds


def variable_kinds(grammar, production):
    """The value kind of each variable of `production`, by name (validating the production)."""
    return _check_production(production, grammar)


def _kind_of(term, kinds):
    if isinstance(term, Variable):
        return kinds.get(term.name)
    if isinstance(term, (Constant, Nil)):
        return term.kind
    if isinstance(term, Cons):
        head = _kind_of(term.head, kinds)
        return _kind_of(term.tail, kinds) or (ListOf(head) if head is not None else None)
    return None


# Env checks (membership)


def check_env(grammar, env):
    """Raises SourceError unless every Env atom has an EnvAtoms kind, every row fits its env
    relation (arity; each value structurally valid, then a member of its column's domain),
    and every constant in the productions is a member of its domain in `env`. Every row of
    every table is checked structurally before any membership check, because a Suffixes
    domain reads the rows of other tables."""
    env_relations = {r.name: r for r in grammar.relations if r.kind == "env"}
    for atom in env.atoms:
        if not isinstance(atom, Atom) or not isinstance(grammar.domains.get(atom.kind), EnvAtoms):
            raise SourceError(f"Env atom {atom!r} is not of an EnvAtoms kind")
    for name, rows in env.relations.items():
        if name not in env_relations:
            raise SourceError(f"Env has rows for {name!r}, which is not a declared env relation")
        kinds = env_relations[name].parameter_kinds[1:]  # the Env column is not stored
        for row in rows:
            if len(row) != len(kinds):
                raise SourceError(f"{name} row {row!r}: {len(row)} values, expected {len(kinds)}")
            for value, kind in zip(row, kinds):
                if not structurally_valid(value, kind, grammar):
                    raise SourceError(f"{name} row {row!r}: {value!r} is not a valid {kind!r} value")
    for name, rows in env.relations.items():
        kinds = env_relations[name].parameter_kinds[1:]
        for row in rows:
            for value, kind in zip(row, kinds):
                if not is_member(value, kind, grammar, env):
                    raise SourceError(f"{name} row {row!r}: {value!r} is not in the domain of {kind!r}")
    for p in grammar.productions:
        for c in constants((p.head, p.body, p.where)):
            if not is_member(c.value, c.kind, grammar, env):
                raise SourceError(f"constant {c.value!r} in a production of {p.rule!r} is not in the domain of {c.kind!r}")
