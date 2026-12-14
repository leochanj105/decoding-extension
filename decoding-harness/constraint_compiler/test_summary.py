"""Tests for completion summaries: compiled per rule, cached, composed by binding child
summaries to their occurrences, with each rule's text composed from LeafTexts and literals, and evaluated
without the rule semantics. Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_summary
"""

import unittest

from .evaluate import Accepted, EvalError, Occurrence, evaluate, eval_expr
from .field_chain import GRAMMAR, SEMANTICS
from .grammar import Lexical, Child, Literal, is_lexical, children
from .ir import (
    ENV,
    TEXT_ONLY,
    And,
    Concat,
    Const,
    Env,
    Eq,
    HasKey,
    LeafText,
    IRError,
    Let,
    LetIn,
    Lookup,
    Or,
    Ref,
    Require,
    RuleSemantics,
    Tuple,
)
from .summary import SummaryCompiler, SummaryRejected, bind_texts, evaluate_summary
from .test_reference_evaluator import ENV_A, ENV_B, chain

VARIABLES = Ref(ENV, "variables")
FIELDS = Ref(ENV, "fields")
DOT = Const(".")


def leaf(rule, text):
    """An occurrence of a rule whose only child is the identifier n."""
    return Occurrence(rule, text, {"n": Occurrence("identifier", text)})


def reference_outcome(grammar, semantics, env, occurrence):
    outcome = evaluate(grammar, semantics, env, occurrence)
    return "accepted" if isinstance(outcome, Accepted) else outcome.path


def summary_outcome(compiler, rule, env, occurrence):
    summary = compiler.summary(rule)
    outcome = evaluate_summary(summary, env, bind_texts(summary, occurrence))
    return "accepted" if isinstance(outcome, Accepted) else summary.origins[outcome.conjunct]


def rule_at(grammar, rule, path):
    """The rule reached from `rule` by following child labels."""
    for label in path:
        rule = {child.label: child.rule for child in children(grammar, rule)}[label]
    return rule


def assert_leaf_paths_are_lexical(test, grammar, summary):
    for path in summary.leaf_paths:
        test.assertTrue(is_lexical(grammar, rule_at(grammar, summary.rule, path)), path)


# pair ::= a:variable_use "." b:variable_use, whose two variables must have equal types.
PAIR_GRAMMAR = dict(GRAMMAR, pair=(Child("a", "variable_use"), Literal("."), Child("b", "variable_use")))
PAIR_SEMANTICS = dict(
    SEMANTICS,
    pair=RuleSemantics((Require(Eq(Lookup(VARIABLES, Ref("a", "text")), Lookup(VARIABLES, Ref("b", "text")))),)),
)
ENV_C = Env(types={5: "S", 6: "T"}, variables={"p": 5, "q": 5, "r": 6}, fields={})


def pair(a, b):
    return Occurrence("pair", f"{a}.{b}", {"a": leaf("variable_use", a), "b": leaf("variable_use", b)})


# lookup_dotted ::= "(" d:dotted ")"; dotted ::= a:identifier "." b:identifier. dotted checks
# its first name; lookup_dotted looks up dotted's whole text, which is composite.
DOTTED_GRAMMAR = {
    "lookup_dotted": (Literal("("), Child("d", "dotted"), Literal(")")),
    "dotted": (Child("a", "identifier"), Literal("."), Child("b", "identifier")),
    "identifier": Lexical("[a-z]+"),
}
DOTTED_SEMANTICS = {
    "lookup_dotted": RuleSemantics((Require(HasKey(VARIABLES, Ref("d", "text"))),)),
    "dotted": RuleSemantics((Require(HasKey(VARIABLES, Ref("a", "text"))),)),
    "identifier": TEXT_ONLY,
}
ENV_E = Env(types={1: "S", 2: "T"}, variables={"x": 1, "x.y": 2}, fields={})


def lookup_dotted(a, b):
    dotted = Occurrence("dotted", f"{a}.{b}", {"a": Occurrence("identifier", a), "b": Occurrence("identifier", b)})
    return Occurrence("lookup_dotted", f"({a}.{b})", {"d": dotted})


class GeneratedSummaries(unittest.TestCase):
    def test_variable_use(self):
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("variable_use")
        self.assertEqual(summary.leaf_paths, (("n",),))
        self.assertEqual(summary.conjuncts, (HasKey(VARIABLES, LeafText(("n",))),))
        self.assertEqual(summary.text, LeafText(("n",)))  # a single part, not Concat((LeafText(n),))

    def test_chain(self):
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("chain")
        v, f1, f2 = LeafText(("v", "n")), LeafText(("f1", "n")), LeafText(("f2", "n"))
        key1 = Tuple((Ref("t0"), f1))
        self.assertEqual(summary.leaf_paths, (("v", "n"), ("f1", "n"), ("f2", "n")))
        self.assertEqual(
            summary.conjuncts,
            (
                HasKey(VARIABLES, v),
                LetIn("t0", Lookup(VARIABLES, v),
                      And((HasKey(FIELDS, key1),
                           LetIn("t1", Lookup(FIELDS, key1), HasKey(FIELDS, Tuple((Ref("t1"), f2))))))),
            ),
        )
        self.assertEqual(summary.origins, (("v",), ()))
        self.assertEqual(summary.text, Concat((v, DOT, f1, DOT, f2)))

    def test_composite_text(self):
        # dotted's own check, bound at d, and lookup_dotted's lookup of the substituted Concat.
        summary = SummaryCompiler(DOTTED_GRAMMAR, DOTTED_SEMANTICS).summary("lookup_dotted")
        a, b = LeafText(("d", "a")), LeafText(("d", "b"))
        self.assertEqual(summary.leaf_paths, (("d", "a"), ("d", "b")))
        self.assertEqual(summary.conjuncts, (HasKey(VARIABLES, a), HasKey(VARIABLES, Concat((a, DOT, b)))))
        self.assertEqual(summary.origins, (("d",), ()))
        self.assertEqual(summary.text, Concat((Const("("), a, DOT, b, Const(")"))))  # flattened


class TextComposition(unittest.TestCase):
    def test_singletons_literals_and_empty(self):
        grammar = {
            "kw": (Literal("let"),),
            "empty": (),
            "wrapped": (Child("k", "kw"),),
            "identifier": Lexical("[a-z]+"),
        }
        semantics = {"kw": RuleSemantics(()), "empty": RuleSemantics(()), "wrapped": RuleSemantics(()),
                     "identifier": TEXT_ONLY}
        compiler = SummaryCompiler(grammar, semantics)
        self.assertEqual(compiler.summary("kw").text, Const("let"))
        self.assertEqual(compiler.summary("empty").text, Const(""))
        self.assertEqual(compiler.summary("wrapped").text, Const("let"))
        self.assertEqual(compiler.summary("identifier").text, LeafText(()))
        self.assertEqual(SummaryCompiler(GRAMMAR, SEMANTICS).summary("field_use").text, LeafText(("n",)))

    def test_repeated_children(self):
        compiler = SummaryCompiler(PAIR_GRAMMAR, PAIR_SEMANTICS)
        summary = compiler.summary("pair")
        a, b = LeafText(("a", "n")), LeafText(("b", "n"))
        self.assertEqual(summary.text, Concat((a, DOT, b)))
        self.assertEqual(
            summary.conjuncts,
            (HasKey(VARIABLES, a), HasKey(VARIABLES, b), Eq(Lookup(VARIABLES, a), Lookup(VARIABLES, b))),
        )
        self.assertEqual(summary.origins, (("a",), ("b",), ()))
        self.assertEqual(compiler.compile_count["variable_use"], 1)
        self.assertEqual(compiler.summary("variable_use").conjuncts, (HasKey(VARIABLES, LeafText(("n",))),))

    def test_no_input_for_a_whole_text(self):
        for grammar, semantics, rule in (
            (GRAMMAR, SEMANTICS, "chain"),
            (PAIR_GRAMMAR, PAIR_SEMANTICS, "pair"),
            (DOTTED_GRAMMAR, DOTTED_SEMANTICS, "lookup_dotted"),
        ):
            with self.subTest(rule=rule):
                assert_leaf_paths_are_lexical(self, grammar, SummaryCompiler(grammar, semantics).summary(rule))


class LeafTextEvaluation(unittest.TestCase):
    """evaluate_summary given only lexical-leaf texts, written by hand (no occurrence)."""

    def test_chain(self):
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("chain")
        texts = {("v", "n"): "x", ("f1", "n"): "a", ("f2", "n"): "b"}
        self.assertEqual(evaluate_summary(summary, ENV_A, texts), Accepted())
        self.assertEqual(evaluate_summary(summary, ENV_A, {**texts, ("f1", "n"): "b"}), SummaryRejected(1))

    def test_composite_text_each_check(self):
        summary = SummaryCompiler(DOTTED_GRAMMAR, DOTTED_SEMANTICS).summary("lookup_dotted")
        self.assertEqual(evaluate_summary(summary, ENV_E, {("d", "a"): "x", ("d", "b"): "y"}), Accepted())
        # dotted's own check: z is not a variable.
        self.assertEqual(evaluate_summary(summary, ENV_E, {("d", "a"): "z", ("d", "b"): "y"}), SummaryRejected(0))
        # lookup_dotted's check: x is a variable, but x.q is not.
        self.assertEqual(evaluate_summary(summary, ENV_E, {("d", "a"): "x", ("d", "b"): "q"}), SummaryRejected(1))

    def test_concat_parts_must_be_strings(self):
        with self.assertRaises(EvalError):
            eval_expr(Concat((Const("a"), Const(1))), ENV_A, {}, lambda e: None)


class AgreesWithReference(unittest.TestCase):
    def test_chain_in_both_environments(self):
        compiler = SummaryCompiler(GRAMMAR, SEMANTICS)  # compiled once, run in both
        cases = {
            "A": (ENV_A, [("x", "a", "b"), ("z", "a", "b"), ("x", "b", "b"), ("x", "a", "a"), ("y", "c", "a")]),
            "B": (ENV_B, [("y", "c", "a"), ("x", "a", "b"), ("z", "c", "a"), ("y", "a", "a"), ("y", "c", "c")]),
        }
        for name, (env, texts) in cases.items():
            for case in texts:
                with self.subTest(env=name, text=".".join(case)):
                    occurrence = chain(*case)
                    self.assertEqual(
                        summary_outcome(compiler, "chain", env, occurrence),
                        reference_outcome(GRAMMAR, SEMANTICS, env, occurrence),
                    )

    def test_pair(self):
        compiler = SummaryCompiler(PAIR_GRAMMAR, PAIR_SEMANTICS)
        expected = {("z", "p"): ("a",), ("p", "z"): ("b",), ("p", "r"): (), ("p", "q"): "accepted"}
        for (a, b), outcome in expected.items():
            with self.subTest(text=f"{a}.{b}"):
                self.assertEqual(summary_outcome(compiler, "pair", ENV_C, pair(a, b)), outcome)
                self.assertEqual(reference_outcome(PAIR_GRAMMAR, PAIR_SEMANTICS, ENV_C, pair(a, b)), outcome)

    def test_composite_text(self):
        compiler = SummaryCompiler(DOTTED_GRAMMAR, DOTTED_SEMANTICS)
        expected = {("x", "y"): "accepted", ("z", "y"): ("d",), ("x", "q"): ()}
        for (a, b), outcome in expected.items():
            with self.subTest(text=f"({a}.{b})"):
                occurrence = lookup_dotted(a, b)
                self.assertEqual(summary_outcome(compiler, "lookup_dotted", ENV_E, occurrence), outcome)
                self.assertEqual(reference_outcome(DOTTED_GRAMMAR, DOTTED_SEMANTICS, ENV_E, occurrence), outcome)


# twin ::= l:typed "." r:typed: typed, and twin itself, each bind a temporary named t.
TWIN_GRAMMAR = {
    "twin": (Child("l", "typed"), Literal("."), Child("r", "typed")),
    "typed": (Child("n", "identifier"),),
    "identifier": Lexical("[a-z]+"),
}
TWIN_SEMANTICS = {
    "twin": RuleSemantics((
        Let("t", Lookup(VARIABLES, Ref("l", "text"))),
        Require(Eq(Ref("t"), Lookup(VARIABLES, Ref("r", "text")))),
    )),
    "typed": RuleSemantics((
        Require(HasKey(VARIABLES, Ref("n", "text"))),
        Let("t", Lookup(VARIABLES, Ref("n", "text"))),
        Require(HasKey(Ref(ENV, "types"), Ref("t"))),
    )),
    "identifier": TEXT_ONLY,
}
# p, q: type 1; w: type 3; u: type 2, which is not a declared type.
ENV_D = Env(types={1: "S", 3: "V"}, variables={"p": 1, "q": 1, "u": 2, "w": 3}, fields={})


class SameTemporaryNames(unittest.TestCase):
    def test_outcomes_agree_with_reference(self):
        compiler = SummaryCompiler(TWIN_GRAMMAR, TWIN_SEMANTICS)
        expected = {("p", "q"): "accepted", ("z", "p"): ("l",), ("u", "p"): ("l",), ("p", "u"): ("r",), ("p", "w"): ()}
        for (left, right), outcome in expected.items():
            with self.subTest(text=f"{left}.{right}"):
                occurrence = Occurrence("twin", f"{left}.{right}", {"l": leaf("typed", left), "r": leaf("typed", right)})
                self.assertEqual(summary_outcome(compiler, "twin", ENV_D, occurrence), outcome)
                self.assertEqual(reference_outcome(TWIN_GRAMMAR, TWIN_SEMANTICS, ENV_D, occurrence), outcome)


GUARD_GRAMMAR = {"guard": (Child("a", "identifier"),), "identifier": Lexical("[a-z]+")}


def guard_outcome(completion, text, env=ENV_A):
    semantics = {"guard": RuleSemantics(completion), "identifier": TEXT_ONLY}
    occurrence = Occurrence("guard", text, {"a": Occurrence("identifier", text)})
    summary = SummaryCompiler(GUARD_GRAMMAR, semantics).summary("guard")
    return evaluate_summary(summary, env, bind_texts(summary, occurrence))


class GuardedLookups(unittest.TestCase):
    def test_and_guard(self):
        cond = And((HasKey(VARIABLES, Ref("a", "text")), Eq(Lookup(VARIABLES, Ref("a", "text")), Const(1))))
        self.assertEqual(guard_outcome((Require(cond),), "z"), SummaryRejected(0))  # not an error
        self.assertEqual(guard_outcome((Require(cond),), "x"), Accepted())

    def test_or_stops_early(self):
        cond = Or((Eq(Ref("a", "text"), Const("z")), Eq(Lookup(VARIABLES, Ref("a", "text")), Const(1))))
        self.assertEqual(guard_outcome((Require(cond),), "z"), Accepted())

    def test_unguarded_lookup_raises_in_both_evaluators(self):
        # An unused Let still evaluates its Lookup, before a later Require can reject.
        completion = (Let("t", Lookup(VARIABLES, Ref("a", "text"))), Require(Const(False)))
        with self.assertRaises(EvalError):
            guard_outcome(completion, "z")
        semantics = {"guard": RuleSemantics(completion), "identifier": TEXT_ONLY}
        with self.assertRaises(EvalError):
            evaluate(GUARD_GRAMMAR, semantics, ENV_A, Occurrence("guard", "z", {"a": Occurrence("identifier", "z")}))


class Binding(unittest.TestCase):
    def test_path_must_end_without_children(self):
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("variable_use")
        malformed = Occurrence("variable_use", "x", {"n": Occurrence("identifier", "x", {"m": Occurrence("identifier", "x")})})
        with self.assertRaises(IRError):
            bind_texts(summary, malformed)


class Recursion(unittest.TestCase):
    def test_direct(self):
        with self.assertRaises(IRError):
            SummaryCompiler({"e": (Child("x", "e"),)}, {"e": RuleSemantics(())}).summary("e")

    def test_indirect(self):
        grammar = {"a": (Child("b", "b"),), "b": (Child("a", "a"),)}
        with self.assertRaises(IRError):
            SummaryCompiler(grammar, {"a": RuleSemantics(()), "b": RuleSemantics(())}).summary("a")


class Validation(unittest.TestCase):
    def test_summary_only_nodes_not_allowed_in_rule_semantics(self):
        for node in (LeafText(("n",)), LetIn("t", Const(1), Const(True)), Concat((Const("a"),))):
            semantics = dict(SEMANTICS, variable_use=RuleSemantics((Require(node),)))
            with self.assertRaises(IRError):
                SummaryCompiler(GRAMMAR, semantics)

    def test_text_only_exactly_for_lexical_rules(self):
        with self.assertRaises(IRError):  # a lexical rule with checks
            SummaryCompiler(GRAMMAR, dict(SEMANTICS, identifier=RuleSemantics(())))
        with self.assertRaises(IRError):  # a non-lexical rule registered as TEXT_ONLY
            SummaryCompiler(GRAMMAR, dict(SEMANTICS, field_use=TEXT_ONLY))


if __name__ == "__main__":
    unittest.main()
