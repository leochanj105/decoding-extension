"""Tests for completion-equation generation (equations.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_equations
"""

import unittest
from dataclasses import replace
from pathlib import Path

from .equations import (
    EMPTY, FINISH, Apply, EmptyLexeme, EnvRelation, InDomain, Lexeme, PureRelation, Summary, Unsupported,
    completion_equations, format_branch, format_equations,
)
from .expr_fragment import BOOL, DIGITS, GRAMMAR, NAME, TYPE, TYPES, USIZE, E, T, Ts, U, V, f, prod, rule_ref, s, x
from .source import (
    ENV_KIND, Atom, Cons, Constant, EnvAtoms, Equal, Grammar, LexicalRule, ListOf, LiteralText, Nil, RelationRef,
    RelationSignature, RuleSignature, Strings, Suffixes, TheEnv, ValueKind, Variable, is_member,
)
from .test_source import ENV, LINE, POINT

GOLDEN = Path(__file__).with_name("expr_fragment_equations.txt")
SYSTEM = completion_equations(GRAMMAR)


def equation(name, system=SYSTEM):
    return system.equation(name)


def summary(mode, rule, *args):
    return Apply(Summary(mode, rule), args)


class Fragment(unittest.TestCase):
    def test_golden_printout(self):
        self.assertEqual(format_equations(SYSTEM), GOLDEN.read_text())

    def test_deterministic(self):
        self.assertEqual(format_equations(completion_equations(GRAMMAR)), format_equations(SYSTEM))

    def test_two_summaries_per_rule(self):
        names = [e.summary.name for e in SYSTEM.equations]
        rules = [sig.name for sig in GRAMMAR.signatures]
        self.assertEqual(names, [f"CanFinish_{r}" for r in rules] + [f"CanFinishEmpty_{r}" for r in rules])
        self.assertEqual(equation("CanFinish_tail").parameter_kinds, (ENV_KIND, TYPE, TYPE))

    def test_expr_is_a_projected_join(self):
        (branch,) = equation("CanFinish_expr").branches
        self.assertEqual(branch.head, (E, T))
        self.assertEqual(branch.atoms[:2], (summary(FINISH, "atom", E, U), summary(FINISH, "tail", E, U, T)))
        self.assertEqual(branch.projected, ("U",))  # shared by both joined atoms, projected away


class Translation(unittest.TestCase):
    def test_epsilon(self):
        branch = equation("CanFinish_tail").branches[0]  # tail(E,U,T) ::= epsilon where U = T
        self.assertEqual(branch.atoms, (Equal(U, T), InDomain(ENV_KIND, E), InDomain(TYPE, U), InDomain(TYPE, T)))
        self.assertEqual(equation("CanFinishEmpty_tail").branches, (branch,))

    def test_alternatives_and_dropped_empty_branches(self):
        for sig in GRAMMAR.signatures:
            with self.subTest(sig.name):
                self.assertEqual(len(equation(f"CanFinish_{sig.name}").branches), len(GRAMMAR.alternatives(sig.name)))
        # Literal text, or a lexical rule that rejects "", makes an empty-mode branch impossible.
        self.assertEqual(equation("CanFinishEmpty_literal").branches, ())
        self.assertEqual(equation("CanFinishEmpty_function_path").branches, ())
        (atom,) = equation("CanFinishEmpty_atom").branches  # only atom ::= literal(E,T) remains
        self.assertEqual(atom.atoms[0], summary(EMPTY, "literal", E, T))

    def test_literal_text_contributes_success(self):
        true_branch = equation("CanFinish_literal").branches[0]  # literal(E,bool) ::= "true"
        self.assertEqual(true_branch.atoms, (InDomain(ENV_KIND, E), InDomain(TYPE, Constant(BOOL, TYPE))))

    def test_recursion_stays_a_reference(self):
        field_tail = equation("CanFinish_tail").branches[1]
        self.assertIn(summary(FINISH, "tail", E, V, T), field_tail.atoms)
        parenthesized = equation("CanFinish_atom").branches[2]  # atom -> expr -> atom: mutual recursion
        self.assertEqual(parenthesized.atoms[0], summary(FINISH, "expr", E, T))
        self.assertEqual(len(SYSTEM.equations), 2 * len(GRAMMAR.signatures))  # nothing inlined

    def test_shared_variables_in_a_field_step(self):
        branch = equation("CanFinish_tail").branches[1]
        self.assertEqual(branch.atoms[:3], (Apply(Lexeme("identifier"), (f,)), summary(FINISH, "tail", E, V, T),
                                            Apply(EnvRelation("Field"), (E, U, f, V))))
        self.assertEqual(branch.projected, ("V", "f"))

    def test_local_witness_is_projected(self):
        signature = RuleSignature("field_name", (ENV_KIND, TYPE))
        p = prod("field_name", (E, U), [rule_ref("identifier", f)], [RelationRef("Field", (E, U, f, V))], locals=["V"])
        system = completion_equations(replace(GRAMMAR, signatures=GRAMMAR.signatures + (signature,),
                                              productions=GRAMMAR.productions + (p,)))
        (branch,) = equation("CanFinish_field_name", system).branches
        self.assertEqual(branch.projected, ("V", "f"))
        self.assertIn(InDomain(TYPE, V), branch.atoms)  # the witness is guarded too

    def test_constant_heads(self):
        heads = [b.head for b in equation("CanFinish_literal").branches]
        self.assertEqual([h[1] for h in heads], [Constant(BOOL, TYPE), Constant(BOOL, TYPE),
                                                 Constant(Atom(TYPE, "unit"), TYPE), Constant(USIZE, TYPE)])

    def test_list_heads(self):
        empty, cons = equation("CanFinish_args").branches
        self.assertEqual(empty.head, (E, Nil(TYPES)))
        self.assertEqual(empty.atoms, (InDomain(ENV_KIND, E), InDomain(TYPES, Nil(TYPES))))
        self.assertEqual(cons.head, (E, Cons(T, Ts)))

    def test_pure_predicate_stays_symbolic(self):
        usize = equation("CanFinish_literal").branches[3]
        self.assertEqual(usize.atoms[:2], (Apply(Lexeme("USIZE"), (s,)), Apply(PureRelation("ValidUsize"), (E, s))))
        self.assertIn(InDomain(DIGITS, s), usize.atoms)


class Guards(unittest.TestCase):
    def test_every_variable_and_head_argument_is_guarded(self):
        for e in SYSTEM.equations:
            for b in e.branches:
                with self.subTest(e.summary.name, branch=format_branch(b)):
                    guarded = {a.term for a in b.atoms if isinstance(a, InDomain)}
                    self.assertLessEqual(set(b.head), guarded)
                    names = {t.name for a in b.atoms if isinstance(a, InDomain) for t in [a.term]
                             if isinstance(t, Variable)}
                    used = {v for a in b.atoms for v in _names(a)}
                    self.assertEqual(used, names)

    def test_constructed_list_head_needs_its_own_guard(self):
        # T and Ts are each in their domains, but [T | Ts] = (point, usize) is not a suffix of
        # any signature's parameter list: only the guard on the whole head excludes it.
        cons = equation("CanFinish_args").branches[1]
        self.assertIn(InDomain(TYPES, Cons(T, Ts)), cons.atoms)
        self.assertTrue(is_member(POINT, TYPE, GRAMMAR, ENV) and is_member((USIZE,), TYPES, GRAMMAR, ENV))
        self.assertFalse(is_member((POINT, USIZE), TYPES, GRAMMAR, ENV))

    def test_lexical_capture_outside_its_declared_domain(self):
        # word's regex accepts "true", but word captures a Name, whose domain reserves it.
        word = LexicalRule("word", NAME, r"[a-z]+")
        p = prod("atom", (E, T), [rule_ref("word", x)], [RelationRef("Var", (E, x, T))])
        system = completion_equations(replace(GRAMMAR, lexical=GRAMMAR.lexical + (word,),
                                              productions=GRAMMAR.productions + (p,)))
        branch = equation("CanFinish_atom", system).branches[-1]
        self.assertEqual(branch.atoms[0], Apply(Lexeme("word"), (x,)))
        self.assertIn(InDomain(NAME, x), branch.atoms)
        self.assertEqual(word.capture("true"), "true")
        self.assertFalse(is_member("true", NAME, GRAMMAR, ENV))

    def test_constant_capture_is_guarded(self):
        p = prod("atom", (E, T), [rule_ref("identifier", Constant("p", NAME))], [RelationRef("Var", (E, Constant("p", NAME), T))])
        system = completion_equations(replace(GRAMMAR, productions=GRAMMAR.productions + (p,)))
        self.assertIn(InDomain(NAME, Constant("p", NAME)), equation("CanFinish_atom", system).branches[-1].atoms)

    def test_repeated_head_variable(self):
        same = RuleSignature("same", (ENV_KIND, TYPE, TYPE))
        system = completion_equations(replace(GRAMMAR, signatures=GRAMMAR.signatures + (same,),
                                              productions=GRAMMAR.productions + (prod("same", (E, T, T), [LiteralText("=")]),)))
        (branch,) = equation("CanFinish_same", system).branches
        self.assertEqual(branch.head, (E, T, T))
        self.assertEqual(branch.atoms, (InDomain(ENV_KIND, E), InDomain(TYPE, T)))


def _names(atom):
    terms = atom.args if isinstance(atom, Apply) else (atom.left, atom.right) if isinstance(atom, Equal) else (atom.term,)
    out = set()
    stack = list(terms)
    while stack:
        t = stack.pop()
        if isinstance(t, Variable):
            out.add(t.name)
        elif isinstance(t, Cons):
            stack += [t.head, t.tail]
    return out


class LayoutAndCycles(unittest.TestCase):
    def test_layout_must_accept_the_empty_string(self):
        with self.assertRaisesRegex(Unsupported, "does not accept the empty string"):
            completion_equations(replace(GRAMMAR, layout=r"\s+"))
        completion_equations(replace(GRAMMAR, layout=r"[ \t]*"))

    def test_unproductive_cycle_is_generated_as_written(self):
        # loop(E) ::= loop(E): the least fixed point gives the empty relation; generation
        # only records the self-reference.
        loop = RuleSignature("loop", (ENV_KIND,))
        system = completion_equations(replace(GRAMMAR, signatures=GRAMMAR.signatures + (loop,),
                                              productions=GRAMMAR.productions + (prod("loop", (E,), [rule_ref("loop", E)]),)))
        (branch,) = equation("CanFinish_loop", system).branches
        self.assertEqual(branch.atoms, (summary(FINISH, "loop", E), InDomain(ENV_KIND, E)))


class NonTypeGrammar(unittest.TestCase):
    """Places, roads and labels: no Type, Var or Field; same translation."""

    PLACE, LABEL = ValueKind("Place"), ValueKind("Label")
    PLACES = ListOf(PLACE)
    A, B, C, P, Ps, l, n = (Variable(v) for v in ("A", "B", "C", "P", "Ps", "l", "n"))

    def grammar(self):
        A, B, C, P, Ps, l, n = self.A, self.B, self.C, self.P, self.Ps, self.l, self.n
        return Grammar(
            signatures=(RuleSignature("walk", (ENV_KIND, self.PLACE, self.PLACE)),
                        RuleSignature("stops", (ENV_KIND, self.PLACES))),
            lexical=(LexicalRule("label", self.LABEL, r"[a-z]*"),),  # the regex accepts "", the domain does not
            productions=(
                prod("walk", (E, A, B), [], [Equal(A, B)]),
                prod("walk", (E, A, B), [LiteralText("->"), rule_ref("label", l), rule_ref("walk", E, C, B)],
                     [RelationRef("Road", (E, A, l, C))]),
                prod("stops", (E, Nil(self.PLACES))),
                prod("stops", (E, Cons(P, Ps)), [rule_ref("label", n), rule_ref("stops", E, Ps)],
                     [RelationRef("Named", (E, n, P))]),
            ),
            relations=(RelationSignature("Road", (ENV_KIND, self.PLACE, self.LABEL, self.PLACE), "env"),
                       RelationSignature("Named", (ENV_KIND, self.LABEL, self.PLACE), "env"),
                       RelationSignature("Tour", (ENV_KIND, self.PLACES), "env")),
            domains={ENV_KIND: TheEnv(), self.PLACE: EnvAtoms(), self.LABEL: Strings(r"[a-z]+"),
                     self.PLACES: Suffixes((("Tour", 1),))},
        )

    def test_translation(self):
        system = completion_equations(self.grammar())
        self.assertEqual(format_equations(system), """\
CanFinish_walk : (Env, Place, Place)
CanFinish_walk =
    Project[E, A, B](
        A = B
        Join InDomain[Env](E)
        Join InDomain[Place](A)
        Join InDomain[Place](B))
    Union Project[E, A, B](
        Lexeme[label](l)
        Join CanFinish_walk(E, C, B)
        Join Road(E, A, l, C)
        Join InDomain[Env](E)
        Join InDomain[Place](A)
        Join InDomain[Place](B)
        Join InDomain[Label](l)
        Join InDomain[Place](C))

CanFinish_stops : (Env, List[Place])
CanFinish_stops =
    Project[E, []](
        InDomain[Env](E)
        Join InDomain[List[Place]]([]))
    Union Project[E, [P | Ps]](
        Lexeme[label](n)
        Join CanFinish_stops(E, Ps)
        Join Named(E, n, P)
        Join InDomain[Env](E)
        Join InDomain[List[Place]]([P | Ps])
        Join InDomain[Place](P)
        Join InDomain[List[Place]](Ps)
        Join InDomain[Label](n))

CanFinishEmpty_walk : (Env, Place, Place)
CanFinishEmpty_walk =
    Project[E, A, B](
        A = B
        Join InDomain[Env](E)
        Join InDomain[Place](A)
        Join InDomain[Place](B))

CanFinishEmpty_stops : (Env, List[Place])
CanFinishEmpty_stops =
    Project[E, []](
        InDomain[Env](E)
        Join InDomain[List[Place]]([]))
    Union Project[E, [P | Ps]](
        EmptyLexeme[label](n)
        Join CanFinishEmpty_stops(E, Ps)
        Join Named(E, n, P)
        Join InDomain[Env](E)
        Join InDomain[List[Place]]([P | Ps])
        Join InDomain[Place](P)
        Join InDomain[List[Place]](Ps)
        Join InDomain[Label](n))
""")

    def test_empty_lexeme_keeps_the_domain_guard(self):
        # label accepts "" by its regex, so the empty-mode branch exists; the Label domain
        # ([a-z]+) excludes "", which only the guard expresses.
        branch = completion_equations(self.grammar()).equation("CanFinishEmpty_stops").branches[1]
        self.assertEqual(branch.atoms[0], Apply(EmptyLexeme("label"), (self.n,)))
        self.assertIn(InDomain(self.LABEL, self.n), branch.atoms)


if __name__ == "__main__":
    unittest.main()
