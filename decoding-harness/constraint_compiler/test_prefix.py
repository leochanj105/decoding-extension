"""Tests for prefixification: a rule's Summary specialized to a state paused inside a lexical
leaf. Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_prefix
"""

import itertools
import unittest

from .evaluate import Accepted, EvalError
from .field_chain import GRAMMAR, SEMANTICS
from .grammar import Child, Lexical, Literal
from .ir import ENV, TEXT_ONLY, And, Concat, Const, HasKey, IRError, LetIn, Lookup, Match, Ref, Require, RuleSemantics, Tuple, Unknown
from .prefix import PrefixState, evaluate_suffix, prefixify
from .summary import SummaryCompiler, evaluate_summary
from .test_reference_evaluator import ENV_A, ENV_B
from .test_summary import DOTTED_GRAMMAR, DOTTED_SEMANTICS

VARIABLES = Ref(ENV, "variables")
FIELDS = Ref(ENV, "fields")
IDENT = "[a-z]+"
DOT = Const(".")

# The prefix "x.a", still scanning f1.
CHAIN_STATE = PrefixState(completed={("v", "n"): "x"}, active_leaf=("f1", "n"), scanned="a")


def chain_constraint(state=CHAIN_STATE):
    return prefixify(GRAMMAR, SummaryCompiler(GRAMMAR, SEMANTICS).summary("chain"), state)


class GeneratedForms(unittest.TestCase):
    def test_chain(self):
        c = chain_constraint()
        s1, s2 = Unknown("s1", ("f1", "n"), "rest"), Unknown("s2", ("f2", "n"), "whole")
        f1 = Concat((Const("a"), s1))
        key1 = Tuple((Ref("t0"), f1))
        self.assertEqual(c.unknowns, (s1, s2))
        self.assertEqual(c.grammar_condition, And((Match(IDENT, f1), Match(IDENT, s2))))
        self.assertEqual(
            c.semantic_condition,
            And((
                HasKey(VARIABLES, Const("x")),
                LetIn("t0", Lookup(VARIABLES, Const("x")),
                      And((HasKey(FIELDS, key1),
                           LetIn("t1", Lookup(FIELDS, key1), HasKey(FIELDS, Tuple((Ref("t1"), s2))))))),
            )),
        )
        self.assertEqual(c.suffix_text, Concat((s1, DOT, s2)))

    def test_variable_use(self):
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("variable_use")
        c = prefixify(GRAMMAR, summary, PrefixState(completed={}, active_leaf=("n",), scanned="o"))
        s1 = Unknown("s1", ("n",), "rest")
        self.assertEqual(c.unknowns, (s1,))
        self.assertEqual(c.grammar_condition, Match(IDENT, Concat((Const("o"), s1))))
        self.assertEqual(c.semantic_condition, HasKey(VARIABLES, Concat((Const("o"), s1))))
        self.assertEqual(c.suffix_text, s1)


class ResidualAgreesWithSummary(unittest.TestCase):
    """For every grammar-valid assignment, the residual semantic condition decides as the
    original summary does on the reconstructed complete leaf texts."""

    def test_chain_in_both_environments(self):
        constraint = chain_constraint()
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("chain")
        checked = 0
        for env in (ENV_A, ENV_B):
            for s1, s2 in itertools.product(("", "b", "q"), ("a", "b", "q")):
                assignment = {"s1": s1, "s2": s2}
                texts = {("v", "n"): "x", ("f1", "n"): "a" + s1, ("f2", "n"): s2}
                grammar_ok, _ = evaluate_suffix(constraint, env, assignment)
                if not grammar_ok:
                    continue
                with self.subTest(env=env.types, s1=s1, s2=s2):
                    try:
                        expected = isinstance(evaluate_summary(summary, env, texts), Accepted)
                    except EvalError:
                        with self.assertRaises(EvalError):
                            evaluate_suffix(constraint, env, assignment)
                        continue
                    self.assertEqual(evaluate_suffix(constraint, env, assignment)[1], expected)
                    checked += 1
        self.assertGreater(checked, 0)


class EdgeCases(unittest.TestCase):
    def test_empty_active_suffix(self):
        c = chain_constraint(PrefixState(completed={("v", "n"): "x"}, active_leaf=("f1", "n"), scanned=""))
        s1 = Unknown("s1", ("f1", "n"), "rest")
        self.assertEqual(c.grammar_condition.conditions[0], Match(IDENT, s1))  # no Concat("", s1)
        self.assertFalse(evaluate_suffix(c, ENV_A, {"s1": "", "s2": "b"})[0])  # f1 would be empty
        self.assertTrue(evaluate_suffix(c, ENV_A, {"s1": "a", "s2": "b"})[0])

    def test_invalid_future_identifier(self):
        c = chain_constraint()
        self.assertFalse(evaluate_suffix(c, ENV_A, {"s1": "", "s2": ""})[0])
        self.assertFalse(evaluate_suffix(c, ENV_A, {"s1": "", "s2": "B1"})[0])
        self.assertFalse(evaluate_suffix(c, ENV_A, {"s1": "", "s2": "b1"})[0])  # a full match, not a prefix
        self.assertTrue(evaluate_suffix(c, ENV_A, {"s1": "", "s2": "b"})[0])

    def test_remaining_literals_are_kept(self):
        # lookup_dotted ::= "(" d:dotted ")", dotted ::= a "." b, with the "(" and "x" of
        # d.a scanned: the suffix keeps "." and ")".
        summary = SummaryCompiler(DOTTED_GRAMMAR, DOTTED_SEMANTICS).summary("lookup_dotted")
        c = prefixify(DOTTED_GRAMMAR, summary, PrefixState(completed={}, active_leaf=("d", "a"), scanned="x"))
        s1, s2 = Unknown("s1", ("d", "a"), "rest"), Unknown("s2", ("d", "b"), "whole")
        self.assertEqual(c.suffix_text, Concat((s1, DOT, s2, Const(")"))))
        a = Concat((Const("x"), s1))
        self.assertEqual(c.semantic_condition, And((HasKey(VARIABLES, a), HasKey(VARIABLES, Concat((Const("x"), s1, DOT, s2))))))


# rev ::= a "." b "." c, whose completion reads c, then a, then b: Summary.leaf_paths order
# (c, a, b) differs from grammar order (a, b, c).
REV_GRAMMAR = {
    "rev": (Child("a", "identifier"), Literal("."), Child("b", "identifier"), Literal("."), Child("c", "identifier")),
    "identifier": Lexical(IDENT),
}
REV_SEMANTICS = {
    "rev": RuleSemantics((Require(HasKey(FIELDS, Tuple((Ref("c", "text"), Ref("a", "text"), Ref("b", "text"))))),)),
    "identifier": TEXT_ONLY,
}


class GrammarOrder(unittest.TestCase):
    def test_not_leaf_paths_order(self):
        summary = SummaryCompiler(REV_GRAMMAR, REV_SEMANTICS).summary("rev")
        self.assertEqual(summary.leaf_paths, (("c",), ("a",), ("b",)))  # the order differs
        c = prefixify(REV_GRAMMAR, summary, PrefixState(completed={("a",): "p"}, active_leaf=("b",), scanned="q"))
        s1, s2 = Unknown("s1", ("b",), "rest"), Unknown("s2", ("c",), "whole")
        self.assertEqual(c.unknowns, (s1, s2))
        self.assertEqual(c.suffix_text, Concat((s1, DOT, s2)))
        self.assertEqual(c.semantic_condition, HasKey(FIELDS, Tuple((s2, Const("p"), Concat((Const("q"), s1))))))


class InvalidStates(unittest.TestCase):
    def test_rejected(self):
        bad = (
            PrefixState(completed={("v", "n"): "x"}, active_leaf=("f1",), scanned="a"),  # not a leaf
            PrefixState(completed={}, active_leaf=("f1", "n"), scanned="a"),  # v.n missing
            PrefixState(completed={("v", "n"): "x", ("f2", "n"): "b"}, active_leaf=("f1", "n"), scanned="a"),  # extra
            PrefixState(completed={("v", "n"): "X1"}, active_leaf=("f1", "n"), scanned="a"),  # not [a-z]+
        )
        for state in bad:
            with self.subTest(state=state), self.assertRaises(IRError):
                chain_constraint(state)


if __name__ == "__main__":
    unittest.main()
