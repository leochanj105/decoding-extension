"""Tests for compile_reachability: a SuffixConstraint wrapped in Any. Run from
decoding-harness/:
    python3 -m unittest constraint_compiler.test_reachability
"""

import unittest

from .evaluate import eval_expr
from .field_chain import GRAMMAR, SEMANTICS
from .ir import ENV, And, Any, Concat, Const, HasKey, IRError, Match, Ref, Require, RuleSemantics, Unknown
from .prefix import PrefixState, prefixify
from .reachability import compile_reachability
from .summary import SummaryCompiler
from .test_prefix import CHAIN_STATE, chain_constraint
from .test_reference_evaluator import ENV_A


class GeneratedForms(unittest.TestCase):
    def test_variable_use(self):
        summary = SummaryCompiler(GRAMMAR, SEMANTICS).summary("variable_use")
        suffix = prefixify(GRAMMAR, summary, PrefixState(completed={}, active_leaf=("n",), scanned="o"))
        s1 = Unknown("s1", ("n",), "rest")
        text = Concat((Const("o"), s1))
        self.assertEqual(
            compile_reachability(suffix),
            Any(bound=(s1,), condition=And((Match("[a-z]+", text), HasKey(Ref(ENV, "variables"), text)))),
        )

    def test_chain(self):
        chain_suffix = chain_constraint(CHAIN_STATE)
        s1 = Unknown("s1", ("f1", "n"), "rest")
        s2 = Unknown("s2", ("f2", "n"), "whole")
        reachable = compile_reachability(chain_suffix)
        self.assertEqual(
            reachable,
            Any(bound=(s1, s2), condition=And((chain_suffix.grammar_condition, chain_suffix.semantic_condition))),
        )
        # The suffix's expressions are reused as they are, the grammar condition first.
        self.assertIs(reachable.bound, chain_suffix.unknowns)
        self.assertIs(reachable.condition.conditions[0], chain_suffix.grammar_condition)
        self.assertIs(reachable.condition.conditions[1], chain_suffix.semantic_condition)


class NotEvaluatedYet(unittest.TestCase):
    def test_evaluating_any_is_unsupported(self):
        reachable = compile_reachability(chain_constraint(CHAIN_STATE))
        with self.assertRaises(NotImplementedError):
            eval_expr(reachable, ENV_A, {}, lambda node: "")

    def test_any_not_allowed_in_rule_semantics(self):
        semantics = dict(SEMANTICS, variable_use=RuleSemantics((Require(Any(bound=(), condition=Const(True))),)))
        with self.assertRaises(IRError):
            SummaryCompiler(GRAMMAR, semantics)


if __name__ == "__main__":
    unittest.main()
