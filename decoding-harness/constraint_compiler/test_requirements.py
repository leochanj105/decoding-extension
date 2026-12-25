"""Tests for child requirements and prefix queries on the relational source IR
(requirements.py), including comparisons with the legacy leaf-flattening path (prefix.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_requirements
"""

import itertools
import sys
import unittest
from dataclasses import replace
from unittest import mock

from . import field_chain
from .equations import Apply, Lexeme, StartsWith, Summary, Unsupported, format_branch
from .evaluate import Accepted
from .expr_fragment import (
    BOOL, GRAMMAR as FULL_GRAMMAR, NAME, RELATIONS, TYPE, UNIT, E, T, V, f, prod, rule_ref,
)
from .grammar import Child, Lexical, Literal
from .ir import ENV as LEGACY_ENV_NAME, TEXT_ONLY, HasKey, Ref, Require, RuleSemantics
from .requirements import (
    Cursor, _FreshNames, after_lexical, after_literal, can_complete, can_enter, can_stop, child_requirement,
    complete_child, enter_child, prefix_query, requirement, requirement_rows, summaries, templates,
)
from .source import (
    ENV_KIND, Atom, Cons, Constant, EnvAtoms, Equal, Grammar, LexicalRule, LiteralText, Production, RelationRef, RelEnv,
    RuleRef, RuleSignature, SourceError, Strings, TheEnv, Variable,
)
from .summary import SummaryCompiler, evaluate_summary
from .test_equation_solver import COLOR, EXPR, LINE, SHADE, ENV as PICK_ENV
from .test_equations import PLACE, routing_grammar
from .test_reference_evaluator import ENV_A, ENV_B

VAR, FIELD = RELATIONS[0], RELATIONS[1]
LOWER = Strings(r"[a-z]+")
n, t0, t1, t2, W = (Variable(v) for v in ("n", "T0", "T1", "T2", "W"))


def type_requirement(kind_value):
    """A root requirement on expr(E, T): T is the given type."""
    return requirement((E, T), Equal(T, Constant(kind_value, TYPE)))


def legacy_env(env):
    """A legacy ir.Env as a RelEnv: type ids become Type atoms named by the type's name."""
    atom = {tid: Atom(TYPE, name) for tid, name in env.types.items()}
    return RelEnv(set(atom.values()), {
        "Var": {(name, atom[tid]) for name, tid in env.variables.items()},
        "Field": {(atom[a], name, atom[b]) for (a, name), b in env.fields.items()},
    })


def _strings(text):
    return all(c.islower() for c in text)


# The legacy field chain in the new IR:
#   chain(E) ::= variable_use(E,T0) "." field_use(E,T0,T1) "." field_use(E,T1,T2)
#   variable_use(E,T) ::= identifier(n) where Var(E,n,T)
#   field_use(E,U,V) ::= identifier(n) where Field(E,U,n,V)
CHAIN = Grammar(
    signatures=(RuleSignature("chain", (ENV_KIND,)), RuleSignature("variable_use", (ENV_KIND, TYPE)),
                RuleSignature("field_use", (ENV_KIND, TYPE, TYPE))),
    lexical=(LexicalRule("identifier", NAME, r"[a-z]+"),),
    productions=(
        prod("chain", (E,), [rule_ref("variable_use", E, t0), LiteralText("."), rule_ref("field_use", E, t0, t1),
                             LiteralText("."), rule_ref("field_use", E, t1, t2)]),
        prod("variable_use", (E, T), [rule_ref("identifier", n)], [RelationRef("Var", (E, n, T))]),
        prod("field_use", (E, Variable("U"), V), [rule_ref("identifier", n)], [RelationRef("Field", (E, Variable("U"), n, V))]),
    ),
    relations=(VAR, FIELD),
    domains={ENV_KIND: TheEnv(), TYPE: EnvAtoms(), NAME: LOWER},
)

# The legacy nested grammar (test_enter.NEST_GRAMMAR) in the new IR:
#   outer(E) ::= mid(E) "." identifier(t) where Var(E,t,W)
#   mid(E) ::= identifier(h) "." identifier(t) where Var(E,t,W)
# mid's h is constrained only by its regex: the reference solver needs a finite source, so this
# exact grammar is Unsupported. The compared variant also requires h to be a variable, in both
# the new and the legacy grammar (VAR_HEAD below).
h, t, W2 = Variable("h"), Variable("t"), Variable("W2")


def nest_grammar(variable_head):
    mid_where = [RelationRef("Var", (E, t, W))] + ([RelationRef("Var", (E, h, W2))] if variable_head else [])
    return Grammar(
        signatures=(RuleSignature("outer", (ENV_KIND,)), RuleSignature("mid", (ENV_KIND,))),
        lexical=(LexicalRule("identifier", NAME, r"[a-z]+"),),
        productions=(
            prod("outer", (E,), [rule_ref("mid", E), LiteralText("."), rule_ref("identifier", t)],
                 [RelationRef("Var", (E, t, W))], locals=["W"]),
            prod("mid", (E,), [rule_ref("identifier", h), LiteralText("."), rule_ref("identifier", t)],
                 mid_where, locals=["W", "W2"] if variable_head else ["W"]),
        ),
        relations=(VAR, FIELD),
        domains={ENV_KIND: TheEnv(), TYPE: EnvAtoms(), NAME: LOWER},
    )


NEST = nest_grammar(variable_head=True)
LEGACY_NEST_GRAMMAR = {
    "outer": (Child("m", "mid"), Literal("."), Child("tail", "identifier")),
    "mid": (Child("h", "identifier"), Literal("."), Child("tail", "identifier")),
    "identifier": Lexical("[a-z]+"),
}
VARIABLES = Ref(LEGACY_ENV_NAME, "variables")
LEGACY_NEST_SEMANTICS = {
    "outer": RuleSemantics((Require(HasKey(VARIABLES, Ref("tail", "text"))),)),
    "mid": RuleSemantics((Require(HasKey(VARIABLES, Ref("tail", "text"))),
                          Require(HasKey(VARIABLES, Ref("h", "text"))))),  # VAR_HEAD
    "identifier": TEXT_ONLY,
}


def chain_cursor(prefix):
    """The cursor for a field-chain prefix (texts separated by "."), or None if the prefix is
    not syntactically valid. The last text is partial."""
    parts = prefix.split(".")
    if len(parts) > 3 or not all(_strings(p) for p in parts) or not all(parts[:-1]):
        return None
    root = Cursor(CHAIN.productions[0], 0)
    for text in parts[:-1]:
        root = after_literal(complete_child(CHAIN, after_lexical(CHAIN, enter_child(CHAIN, root, 0), text)))
    return replace(enter_child(CHAIN, root, 0), partial=parts[-1])


def nest_cursor(prefix):
    """The cursor for a prefix of outer ::= (h "." t) "." tail."""
    parts = prefix.split(".")
    if len(parts) > 3 or not all(_strings(p) for p in parts) or not all(parts[:-1]):
        return None
    root = Cursor(NEST.productions[0], 0)
    mid = enter_child(NEST, root, 0)
    if len(parts) == 1:
        return replace(mid, partial=parts[0])
    mid = after_literal(after_lexical(NEST, mid, parts[0]))
    if len(parts) == 2:
        return replace(mid, partial=parts[1])
    root = after_literal(complete_child(NEST, after_lexical(NEST, mid, parts[1])))
    return replace(root, partial=parts[2])


def prefixes(strings):
    return sorted({s[:k] for s in strings for k in range(len(s) + 1)})


class LegacyFieldChain(unittest.TestCase):
    """Where both paths support a case, compare accepted completions and prefixes. The legacy
    summary of chain includes its children's checks, so legacy acceptance of a full text is
    compared with STOP at the end, and legacy viability of a prefix (some accepted text extends
    it) with COMPLETE."""

    def check_env(self, legacy):
        env = legacy_env(legacy)
        relations = summaries(CHAIN, env)
        summary = SummaryCompiler(field_chain.GRAMMAR, field_chain.SEMANTICS).summary("chain")
        names = sorted(set(legacy.variables) | {name for _, name in legacy.fields} | {"q"})
        pool = [".".join(p) for p in itertools.product(names, repeat=3)]

        def legacy_accepts(text):
            v, a, b = text.split(".")
            return isinstance(evaluate_summary(summary, legacy, {("v", "n"): v, ("f1", "n"): a, ("f2", "n"): b}), Accepted)

        accepted = {s for s in pool if legacy_accepts(s)}
        self.assertTrue(accepted)
        for prefix in prefixes(pool) + ["z", "x.z", "x..", "x.a.b.c", "X"]:
            cursor = chain_cursor(prefix)
            expected = any(s.startswith(prefix) for s in accepted)
            with self.subTest(prefix=prefix):
                self.assertEqual(cursor is not None and can_complete(CHAIN, [cursor], env, relations), expected)
        for text in pool:
            v, a, b = text.split(".")
            end = complete_child(CHAIN, after_lexical(CHAIN, replace(chain_cursor(text), partial=None), b))
            with self.subTest(text=text):
                self.assertEqual(can_stop(CHAIN, [end], env, relations), text in accepted)
                self.assertEqual(can_stop(CHAIN, [chain_cursor(text)], env, relations), text in accepted)

    def test_env_a(self):
        self.check_env(ENV_A)

    def test_env_b(self):
        self.check_env(ENV_B)

    def test_entering_the_first_field(self):
        # After "x." in Env A (x: S, S.a: T, T.b: U). The new requirement on field_use(E,T0,T1)
        # excludes field_use's own completion: T0 is x's type; T1 is any type with some field
        # (the second field_use must complete). The legacy requirement already contains the
        # child's checks, so compare the accepted child texts: requirement and child together.
        env = legacy_env(ENV_A)
        relations = summaries(CHAIN, env)
        s_, t_, u_ = (Atom(TYPE, x) for x in "STU")
        root = after_literal(complete_child(CHAIN, after_lexical(CHAIN, enter_child(CHAIN, Cursor(CHAIN.productions[0], 0), 0), "x")))
        self.assertEqual(requirement_rows(CHAIN, root, env, relations), {(env, s_, s_), (env, s_, t_)})
        self.assertTrue(can_enter(CHAIN, root, env, relations))
        accepted = {text for text in ("a", "b", "q")
                    if can_complete(CHAIN, [after_lexical(CHAIN, enter_child(CHAIN, root, 0), text)], env, relations)}
        self.assertEqual(accepted, {"a"})  # legacy: x.a.b is the only accepted chain

    def test_readable_requirement(self):
        root = after_literal(complete_child(CHAIN, after_lexical(CHAIN, enter_child(CHAIN, Cursor(CHAIN.productions[0], 0), 0), "x")))
        self.assertEqual(format_branch(child_requirement(CHAIN, root)), """\
Project[E, T0, T1](
        Var(E, "x", T0)
        Join InDomain[Env](E)
        Join InDomain[Type](T0)
        Join InDomain[Name]("x")
        Join InDomain[Type](T1)
        Join InDomain[Type](T2)
        Join CanFinish_field_use(E, T1, T2))""")


class LegacyNested(unittest.TestCase):
    """Entering mid inside outer, then scanning inside mid with outer's requirement inherited
    (legacy test_enter.NestedEntry), compared by accepted prefixes."""

    def test_inherited_requirement(self):
        for legacy in (ENV_A, ENV_B):
            env = legacy_env(legacy)
            relations = summaries(NEST, env)
            summary = SummaryCompiler(LEGACY_NEST_GRAMMAR, LEGACY_NEST_SEMANTICS).summary("outer")
            names = sorted(set(legacy.variables) | {"a", "q"})
            pool = [".".join(p) for p in itertools.product(names, repeat=3)]
            accepted = {s for s in pool if isinstance(evaluate_summary(
                summary, legacy, dict(zip((("m", "h"), ("m", "tail"), ("tail",)), s.split(".")))), Accepted)}
            for prefix in prefixes(pool):
                with self.subTest(env=legacy.types, prefix=prefix):
                    cursor = nest_cursor(prefix)
                    self.assertEqual(can_complete(NEST, [cursor], env, relations),
                                     any(s.startswith(prefix) for s in accepted))

    def test_unconstrained_head_is_unsupported(self):
        with self.assertRaisesRegex(Unsupported, r"CanFinish_mid: no finite source binds \['h'\]"):
            summaries(nest_grammar(variable_head=False), legacy_env(ENV_A))


# Cursor construction for the expression fragment (EXPR: no usize). Alternatives:
# atom 0 identifier, 1 literal, 2 "(" expr ")", 3 call; tail 0 epsilon, 1 field, 2 method;
# args 0 [], 1 [T|Ts]; arg_tail 0 epsilon; literal 0 "true".

def variable_expr(cursor, name):
    """Inside `cursor` (at a reference to expr): expr with atom `name` complete, at its tail."""
    return complete_child(EXPR, after_lexical(EXPR, enter_child(EXPR, enter_child(EXPR, cursor, 0), 0), name))


def true_expr(cursor):
    literal = after_literal(enter_child(EXPR, enter_child(EXPR, enter_child(EXPR, cursor, 0), 1), 0))
    return complete_child(EXPR, complete_child(EXPR, literal))


def finish_expr(expr):
    """expr at its tail: the tail ends (epsilon), and the parent resumes."""
    return complete_child(EXPR, complete_child(EXPR, enter_child(EXPR, expr, 0)))


def pick_call(requirement_):
    """expr -> atom (call) with "pick(" scanned: the atom at its args."""
    root = Cursor(EXPR.alternatives("expr")[0], 0, (), requirement_)
    path = after_lexical(EXPR, enter_child(EXPR, enter_child(EXPR, root, 3), 0), "pick")
    path = complete_child(EXPR, enter_child(EXPR, path, 0))  # path_tail(E, [])
    return after_literal(complete_child(EXPR, path))


def field_env():
    a, b, c = (Atom(TYPE, x) for x in "abc")
    env = RelEnv({a, b, c, BOOL, UNIT}, {"Var": {("v", a)}, "Field": {(a, "f", b), (b, "g", c)}})
    return a, b, c, env


def tail_field(expr_at_tail, partial):
    return replace(after_literal(enter_child(EXPR, expr_at_tail, 1)), partial=partial)


class RecursiveChains(unittest.TestCase):
    def test_later_field_reaches_the_required_type(self):
        # v: a, a.f: b, b.g: c. In "v.f" the current type is b; it is acceptable for a required
        # c only because a later field (.g) reaches c.
        a, b, c, env = field_env()
        relations = summaries(EXPR, env)
        for want, complete, stop in ((c, True, False), (b, True, True), (a, False, False)):
            root = Cursor(EXPR.alternatives("expr")[0], 0, (), type_requirement(want))
            cursor = tail_field(variable_expr_root(root, "v"), "f")
            with self.subTest(required=want.name):
                self.assertEqual(can_complete(EXPR, [cursor], env, relations), complete)
                self.assertEqual(can_stop(EXPR, [cursor], env, relations), stop)

    def test_deeper_recursion_and_fresh_variables(self):
        # "v.f.g" with two tail frames of the same production: their variables stay apart.
        a, b, c, env = field_env()
        relations = summaries(EXPR, env)
        root = Cursor(EXPR.alternatives("expr")[0], 0, (), type_requirement(c))
        first = after_lexical(EXPR, tail_field(variable_expr_root(root, "v"), None), "f")
        second = tail_field(first, "g")
        query = prefix_query(EXPR, second)
        words = set(format_branch(query).replace("(", " ").replace(")", " ").replace(",", " ").split())
        # Frame 1's f is bound by its completed text (the constant "f"); frame 2 has its own f, V.
        self.assertLessEqual({"f@2", "V@2"}, words)
        self.assertNotIn("f@1", words)
        self.assertRegex(format_branch(query), r'Field\(E\S*, T\^0@0, "f", U@2\)')  # frame 1's field step
        self.assertIn(StartsWith(Variable("f@2"), "g"), query.atoms)
        self.assertRegex(format_branch(query), r"CanFinish_tail\(E\S*, V@2, c\)")  # the root requirement, two frames down
        self.assertTrue(can_stop(EXPR, [second], env, relations))
        self.assertFalse(can_complete(EXPR, [tail_field(first, "x")], env, relations))  # b has no field x...

    def test_completed_prefix_bindings_and_partial_text(self):
        a, b, c, env = field_env()
        root = Cursor(EXPR.alternatives("expr")[0], 0, (), type_requirement(c))
        query = prefix_query(EXPR, tail_field(variable_expr_root(root, "v"), "f"))
        printed = format_branch(query)
        self.assertIn('Var(E^0@0, "v", T^0@0)', printed)  # the completed atom's actual text
        self.assertIn("Join Lexeme[identifier](f@1)\n        Join StartsWith(f@1, \"f\")", printed)
        self.assertIn("CanFinish_tail(E^0@0, V@1, c)", printed)  # the root requirement reached the tail


def variable_expr_root(root, name):
    """The root expr with atom `name` complete, at its tail."""
    return complete_child(EXPR, after_lexical(EXPR, enter_child(EXPR, root, 0), name))


class NestedFrames(unittest.TestCase):
    def test_parenthesized_expression(self):
        # "(v.f" with expr required to have type c (or a).
        a, b, c, env = field_env()
        relations = summaries(EXPR, env)
        for want, expected in ((c, True), (a, False)):
            root = Cursor(EXPR.alternatives("expr")[0], 0, (), type_requirement(want))
            paren = after_literal(enter_child(EXPR, root, 2))  # atom ::= "(" expr ")"
            inner = variable_expr_root(enter_child(EXPR, paren, 0), "v")
            cursor = tail_field(inner, "f")
            with self.subTest(required=want.name):
                self.assertEqual(can_complete(EXPR, [cursor], env, relations), expected)
                self.assertFalse(can_stop(EXPR, [cursor], env, relations))  # ")" is still needed


class CallsAndCorrelations(unittest.TestCase):
    """PICK_ENV: p: point; pick(bool) -> line, pick(color) -> shade; point.dist(point) -> bool.
    No expression has type color."""

    relations = None

    @classmethod
    def setUpClass(cls):
        cls.relations = summaries(EXPR, PICK_ENV)

    def test_signature_correlation_in_the_argument_requirement(self):
        # The requirement on args(E, Ts) inside "pick(" keeps the Func row whole: with the call
        # required to be a line, only [bool]; without a requirement, both signatures' lists.
        # args' own completion is excluded ([color] is listed although no color exists).
        line = requirement_rows(EXPR, pick_call(type_requirement(LINE)), PICK_ENV, self.relations)
        self.assertEqual(line, {(PICK_ENV, (BOOL,))})
        free = requirement_rows(EXPR, pick_call(None), PICK_ENV, self.relations)
        self.assertEqual(free, {(PICK_ENV, (BOOL,)), (PICK_ENV, (COLOR,))})
        self.assertTrue(can_enter(EXPR, pick_call(type_requirement(LINE)), PICK_ENV, self.relations))
        self.assertFalse(can_enter(EXPR, pick_call(type_requirement(SHADE)), PICK_ENV, self.relations))

    def test_different_callers(self):
        # The same top frame (atom ::= identifier, "p" scanned) under two continuations, both
        # with a root requiring a line: at the root, p (a point) never becomes a line; as
        # pick's argument it must become a bool, which p.dist(p) gives.
        root = Cursor(EXPR.alternatives("expr")[0], 0, (), type_requirement(LINE))
        at_root = replace(enter_child(EXPR, root, 0), partial="p")
        args = enter_child(EXPR, pick_call(type_requirement(LINE)), 1)
        in_call = replace(enter_child(EXPR, enter_child(EXPR, args, 0), 0), partial="p")
        self.assertEqual((at_root.production, at_root.position, at_root.partial),
                         (in_call.production, in_call.position, in_call.partial))
        self.assertFalse(can_complete(EXPR, [at_root], PICK_ENV, self.relations))
        self.assertTrue(can_complete(EXPR, [in_call], PICK_ENV, self.relations))
        self.assertTrue(can_complete(EXPR, [at_root, in_call], PICK_ENV, self.relations))  # alternatives: OR

    def closing(self, requirement_, argument):
        """At ")" of pick(<argument>), the argument complete."""
        args = enter_child(EXPR, pick_call(requirement_), 1)
        expr = true_expr(args) if argument == "true" else variable_expr(args, argument)
        args = complete_child(EXPR, enter_child(EXPR, finish_expr(expr), 0))  # arg_tail ::= epsilon
        return complete_child(EXPR, args)

    def test_argument_closing(self):
        at_close = self.closing(type_requirement(LINE), "true")
        self.assertEqual(at_close.position, 3)  # function_path "(" args ")": at ")"
        self.assertTrue(can_complete(EXPR, [at_close], PICK_ENV, self.relations))
        self.assertFalse(can_complete(EXPR, [self.closing(type_requirement(SHADE), "true")], PICK_ENV, self.relations))
        # pick(p): no pick signature takes a point, so ")" cannot close it ...
        self.assertFalse(can_complete(EXPR, [self.closing(None, "p")], PICK_ENV, self.relations))
        # ... but before the argument ends, p.dist(p) can still make it a bool.
        args = enter_child(EXPR, pick_call(None), 1)
        self.assertTrue(can_complete(EXPR, [variable_expr(args, "p")], PICK_ENV, self.relations))
        # After ")", the whole expression can stop (tail: epsilon, type line).
        done = after_literal(at_close)
        expr = complete_child(EXPR, done)
        self.assertTrue(can_stop(EXPR, [expr], PICK_ENV, self.relations))


class Routing(unittest.TestCase):
    def setUp(self):
        self.places = a, b, c, d = tuple(Atom(PLACE, x) for x in "abcd")
        self.env = RelEnv({a, b, c, d}, {"Road": {(a, "north", b), (b, "east", c)},
                                         "Named": set(), "Tour": set()})
        self.grammar = routing_grammar()
        self.relations = summaries(self.grammar, self.env)

    def walk(self, start, end):
        A, B = Variable("A"), Variable("B")
        req = requirement((E, A, B), Equal(A, Constant(start, PLACE)), Equal(B, Constant(end, PLACE)))
        step = Cursor(self.grammar.alternatives("walk")[1], 0, (), req)  # "->" label(l) walk(E,C,B)
        return after_literal(step)

    def test_partial_label_with_required_endpoints(self):
        a, b, c, d = self.places
        g, env, rel = self.grammar, self.env, self.relations
        self.assertTrue(can_complete(g, [replace(self.walk(a, c), partial="no")], env, rel))  # north, then east
        self.assertFalse(can_complete(g, [replace(self.walk(a, a), partial="no")], env, rel))  # no way back
        self.assertFalse(can_complete(g, [replace(self.walk(a, c), partial="ea")], env, rel))  # east starts at b
        after_north = after_lexical(g, self.walk(a, b), "north")
        self.assertTrue(can_stop(g, [after_north], env, rel))  # the inner walk can be empty (b = b)
        self.assertFalse(can_stop(g, [after_lexical(g, self.walk(a, c), "north")], env, rel))
        self.assertTrue(can_complete(g, [after_lexical(g, self.walk(a, c), "north")], env, rel))


class TemplatesAndScope(unittest.TestCase):
    def test_templates_per_position(self):
        table = templates(EXPR)
        field_step = EXPR.alternatives("tail")[1]  # "." identifier(f) tail(E,V,T)
        self.assertEqual({k for (r, i, k) in table if (r, i) == ("tail", 1)}, {0, 1, 2, 3})
        at_name = table[("tail", 1, 1)]
        self.assertEqual(at_name.complete_rest, (Apply(Lexeme("identifier"), (f,)), Apply(Summary("finish", "tail"), (E, V, T))))
        self.assertIsNone(at_name.stop_rest)  # an identifier cannot be empty
        self.assertEqual(table[("tail", 1, 3)].complete_rest, ())
        self.assertIs(table[("tail", 1, 1)].production, field_step)

    def test_unsupported_partial_captures(self):
        usize = FULL_GRAMMAR.alternatives("literal")[3]  # USIZE(s): capture group 1
        with self.assertRaisesRegex(Unsupported, "only whole-text captures"):
            prefix_query(FULL_GRAMMAR, Cursor(usize, 0, partial="12"))

    def test_partial_literal_text(self):
        # literal(E, Bool) ::= "true" with "tr" scanned: the rest of the literal is fixed text.
        true = EXPR.alternatives("literal")[0]
        root = Cursor(EXPR.alternatives("expr")[0], 0, (), type_requirement(BOOL))
        literal = replace(enter_child(EXPR, enter_child(EXPR, root, 1), 0), partial="tr")
        self.assertIs(literal.production, true)
        relations = summaries(EXPR, PICK_ENV)
        self.assertTrue(can_complete(EXPR, [literal], PICK_ENV, relations))
        self.assertFalse(can_stop(EXPR, [literal], PICK_ENV, relations))  # "ue" is still needed
        root = replace(root, requirement=type_requirement(LINE))
        line = replace(enter_child(EXPR, enter_child(EXPR, root, 1), 0), partial="tr")
        self.assertFalse(can_complete(EXPR, [line], PICK_ENV, relations))  # true is not a line
        for bad in ("true", "x", ""):  # not a proper prefix
            with self.assertRaises(SourceError):
                prefix_query(EXPR, replace(literal, partial=bad))
        paren = Cursor(EXPR.alternatives("atom")[2], 0, partial="(")  # the literal "(" fully consumed
        with self.assertRaisesRegex(SourceError, "not a proper prefix"):
            prefix_query(EXPR, paren)

    def test_mismatched_continuation_is_rejected(self):
        root = Cursor(EXPR.alternatives("expr")[0], 1)  # at tail, not at atom
        wrong = Cursor(EXPR.alternatives("atom")[0], 0, continuation=root)
        with self.assertRaises(SourceError):
            prefix_query(EXPR, wrong)

    def test_non_token_rejected(self):
        with self.assertRaises(SourceError):
            after_lexical(CHAIN, enter_child(CHAIN, Cursor(CHAIN.productions[0], 0), 0), "X1")


# Variable hygiene. Source variable names are arbitrary strings, so they may look like the
# names generated when scopes are renamed apart ("X^0", "T@r", "X^1#2").
X, Y, C, D = (Variable(v) for v in ("X", "Y", "C", "D"))
X0, X1, X1_2, X00, T_R = (Variable(v) for v in ("X^0", "X^1", "X^1#2", "X^0^0", "T@r"))
UNIT_C, BOOL_C = Constant(UNIT, TYPE), Constant(BOOL, TYPE)
HYGIENE_ENV = RelEnv({BOOL, UNIT}, {})
HYGIENE = Grammar(
    signatures=tuple(RuleSignature(r, (ENV_KIND, TYPE)) for r in ("parent", "child", "siblings", "top", "mid", "outer")),
    lexical=(),
    productions=(
        # The reported case: completing child renames its X with tag ^0, which must not meet
        # parent's independent X^0.
        prod("parent", (E, X0), [rule_ref("child", E, C)], [Equal(X0, UNIT_C), Equal(C, BOOL_C)]),
        prod("child", (E, X), [LiteralText("true")], [Equal(X, BOOL_C)]),
        # Sibling completions (tags ^0, ^1); the second meets X^1 and the fallback X^1#2.
        prod("siblings", (E, X1), [rule_ref("child", E, C), rule_ref("child", E, D)],
             [Equal(X1, UNIT_C), Equal(X1_2, UNIT_C), Equal(C, BOOL_C), Equal(D, BOOL_C)], locals=["X^1#2"]),
        # Nested completions: mid's facts already hold child's renamed X (X^0); completing mid
        # renames them again (tag ^0), which must not meet top's X^0^0.
        prod("top", (E, X00), [rule_ref("mid", E, C)], [Equal(X00, UNIT_C), Equal(C, BOOL_C)]),
        prod("mid", (E, Y), [rule_ref("child", E, Y)]),
        # A requirement's scope (tag @r) must not meet outer's own T@r.
        prod("outer", (E, T), [rule_ref("child", E, T_R)], [Equal(T_R, BOOL_C)]),
    ),
    relations=(),
    domains={ENV_KIND: TheEnv(), TYPE: EnvAtoms()},
)


def hygiene_root(rule, requirement_=None):
    return Cursor(HYGIENE.alternatives(rule)[0], 0, (), requirement_)


def completed_child(cursor):
    """`cursor` (at a reference to child) advanced past a complete child ("true")."""
    return complete_child(HYGIENE, after_literal(enter_child(HYGIENE, cursor, 0)))


class VariableHygiene(unittest.TestCase):
    relations = None

    @classmethod
    def setUpClass(cls):
        cls.relations = summaries(HYGIENE, HYGIENE_ENV)

    def stops(self, cursor):
        return can_stop(HYGIENE, [cursor], HYGIENE_ENV, self.relations)

    def test_completed_child_does_not_meet_a_parent_variable(self):
        at_end = after_literal(enter_child(HYGIENE, hygiene_root("parent"), 0))
        self.assertTrue(self.stops(at_end))
        done = complete_child(HYGIENE, at_end)
        self.assertTrue(self.stops(done))  # was False: child's X became parent's X^0
        self.assertIn(Equal(X0, UNIT_C), position_constraints(done))  # parent's X^0 is untouched
        self.assertIn(Equal(Variable("X^0#2"), BOOL_C), done.facts)  # child's X, freshly named
        self.assertIn(Equal(C, Variable("X^0#2")), done.facts)  # the intended link stays

    def test_sibling_scopes(self):
        first = completed_child(hygiene_root("siblings"))
        self.assertIn(Equal(Variable("X^0"), BOOL_C), first.facts)  # no collision: readable name
        second = completed_child(first)
        self.assertIn(Equal(Variable("X^1#3"), BOOL_C), second.facts)  # X^1 and X^1#2 are taken
        self.assertIn(Equal(D, Variable("X^1#3")), second.facts)
        self.assertFalse(self.stops(first))  # the second child is still needed
        self.assertTrue(can_complete(HYGIENE, [first], HYGIENE_ENV, self.relations))
        self.assertTrue(self.stops(second))

    def test_nested_scopes(self):
        mid = enter_child(HYGIENE, hygiene_root("top"), 0)
        inner_end = after_literal(enter_child(HYGIENE, mid, 0))
        self.assertTrue(self.stops(inner_end))  # three frames in one prefix query
        mid_done = complete_child(HYGIENE, inner_end)
        self.assertTrue(self.stops(mid_done))
        top_done = complete_child(HYGIENE, mid_done)
        self.assertIn(Equal(Variable("X^0^0#2"), BOOL_C), top_done.facts)  # mid's X^0, renamed again
        self.assertTrue(self.stops(top_done))

    def test_requirement_scope_does_not_meet_a_production_variable(self):
        # outer(E, T) with T required to be unit; outer's own T@r is bool.
        root = hygiene_root("outer", requirement((E, T), Equal(T, UNIT_C)))
        self.assertEqual(requirement_rows(HYGIENE, root, HYGIENE_ENV, self.relations), {(HYGIENE_ENV, BOOL)})
        self.assertTrue(can_enter(HYGIENE, root, HYGIENE_ENV, self.relations))
        self.assertTrue(can_complete(HYGIENE, [root], HYGIENE_ENV, self.relations))
        self.assertTrue(self.stops(completed_child(root)))
        # A requirement written with generated-looking names, too.
        odd = hygiene_root("outer", requirement((Variable("E@r"), T_R), Equal(T_R, UNIT_C)))
        self.assertEqual(requirement_rows(HYGIENE, odd, HYGIENE_ENV, self.relations), {(HYGIENE_ENV, BOOL)})
        self.assertTrue(self.stops(completed_child(odd)))
        wrong = hygiene_root("outer", requirement((E, T), Equal(T, UNIT_C), Equal(T, BOOL_C)))
        self.assertFalse(can_complete(HYGIENE, [wrong], HYGIENE_ENV, self.relations))

    def test_acceptance_table(self):
        # The scenarios above without printed names (rerun under renaming in ConsistentRenaming).
        parent_end = after_literal(enter_child(HYGIENE, hygiene_root("parent"), 0))
        first = completed_child(hygiene_root("siblings"))
        inner_end = after_literal(enter_child(HYGIENE, enter_child(HYGIENE, hygiene_root("top"), 0), 0))
        mid_done = complete_child(HYGIENE, inner_end)
        outer = hygiene_root("outer", requirement((E, T), Equal(T, UNIT_C)))
        cursors = {"parent, child at its end": parent_end, "parent, child done": complete_child(HYGIENE, parent_end),
                   "siblings, first done": first, "siblings, both done": completed_child(first),
                   "top, child at its end": inner_end, "top, child done": mid_done,
                   "top, mid done": complete_child(HYGIENE, mid_done),
                   "outer, start": outer, "outer, child done": completed_child(outer)}
        table = {name: (can_complete(HYGIENE, [c], HYGIENE_ENV, self.relations), self.stops(c))
                 for name, c in cursors.items()}
        table["outer, child rows"] = requirement_rows(HYGIENE, outer, HYGIENE_ENV, self.relations)
        self.assertEqual(table, {
            "parent, child at its end": (True, True), "parent, child done": (True, True),
            "siblings, first done": (True, False), "siblings, both done": (True, True),
            "top, child at its end": (True, True), "top, child done": (True, True), "top, mid done": (True, True),
            "outer, start": (True, False), "outer, child done": (True, True),
            "outer, child rows": {(HYGIENE_ENV, BOOL)},
        })

    def test_fresh_names(self):
        fresh = _FreshNames({"X^0", "X^0#2"})
        self.assertEqual(fresh.scope((X, Y), "^0"), {"X": "X^0#3", "Y": "Y^0"})
        self.assertEqual(fresh.scope((X,), "^0"), {"X": "X^0#4"})  # earlier allocations are taken


def position_constraints(cursor):
    return templates(HYGIENE)[(cursor.production.rule, 0, cursor.position)].constraints


def renamed(grammar, new):
    """`grammar` with production k's variable x renamed to new(k, x) (consistent per production)."""
    def term(k, x):
        if isinstance(x, Variable):
            return Variable(new(k, x.name))
        if isinstance(x, Cons):
            return Cons(term(k, x.head), term(k, x.tail))
        return x

    def terms(k, xs):
        return tuple(term(k, x) for x in xs)

    def constraint(k, c):
        return Equal(term(k, c.left), term(k, c.right)) if isinstance(c, Equal) else RelationRef(c.name, terms(k, c.args))

    def item(k, i):
        return RuleRef(i.rule, terms(k, i.args)) if isinstance(i, RuleRef) else i

    return replace(grammar, productions=tuple(
        Production(p.rule, terms(k, p.head), tuple(item(k, i) for i in p.body),
                   frozenset(constraint(k, c) for c in p.where), frozenset(new(k, x) for x in p.locals))
        for k, p in enumerate(grammar.productions)))


# Per-production suffixes resembling generated names, so a parent may hold X^0 or T@r where its
# child or requirement holds X or T.
TAGS = ("", "^0", "@r", "^1", "@0", "^0#2", "@1")
RENAMINGS = {f"shift {shift}": (lambda shift: lambda k, x: x + TAGS[(k + shift) % len(TAGS)])(shift)
             for shift in range(3)}
RENAMINGS["swap E and T"] = lambda k, x: {"E": "T^0", "T": "E^0"}.get(x, x + "^0")
RENAMINGS["plain"] = lambda k, x: x.replace("^", "_hat").replace("@", "_at").replace("#", "_n")


class ConsistentRenaming(unittest.TestCase):
    """Renaming source variables consistently does not change acceptance: the acceptance tests
    above (expected booleans and rows, not printed names) are rerun with renamed grammars."""

    ACCEPTANCE = (
        "LegacyFieldChain.test_env_a", "LegacyFieldChain.test_env_b", "LegacyFieldChain.test_entering_the_first_field",
        "LegacyNested.test_inherited_requirement",
        "RecursiveChains.test_later_field_reaches_the_required_type",
        "NestedFrames.test_parenthesized_expression",
        "CallsAndCorrelations.test_signature_correlation_in_the_argument_requirement",
        "CallsAndCorrelations.test_different_callers", "CallsAndCorrelations.test_argument_closing",
        "Routing.test_partial_label_with_required_endpoints",
        "VariableHygiene.test_acceptance_table",
    )

    def test_acceptance_is_unchanged(self):
        routing = routing_grammar
        for label, new in RENAMINGS.items():
            grammars = {"CHAIN": renamed(CHAIN, new), "NEST": renamed(NEST, new), "EXPR": renamed(EXPR, new),
                        "HYGIENE": renamed(HYGIENE, new),
                        "routing_grammar": lambda new=new: renamed(routing(), new)}
            with self.subTest(renaming=label), mock.patch.dict(globals(), grammars):
                self.assertNotEqual(HYGIENE.productions, HYGIENE_ORIGINAL)
                result = unittest.TestResult()
                unittest.defaultTestLoader.loadTestsFromNames(self.ACCEPTANCE, sys.modules[__name__]).run(result)
                self.assertEqual(result.testsRun, len(self.ACCEPTANCE))
                self.assertTrue(result.wasSuccessful(), "\n".join(text for _, text in result.failures + result.errors))


HYGIENE_ORIGINAL = HYGIENE.productions


if __name__ == "__main__":
    unittest.main()
