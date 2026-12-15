"""Tests for the first Any rewrite and its evaluation. Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_simplify
"""

import unittest
from collections.abc import Mapping

from .evaluate import eval_expr
from .field_chain import GRAMMAR, SEMANTICS
from .hooks import onscan
from .ir import ENV, And, Any, Concat, Const, Env, HasKey, Keys, Match, MatchFilter, NonEmpty, PrefixFilter, Ref, Unknown
from .prefix import PrefixState, prefixify
from .reachability import compile_reachability, eval_reachability
from .simplify import simplify
from .summary import SummaryCompiler

COMPILER = SummaryCompiler(GRAMMAR, SEMANTICS)
VARIABLES = Ref(ENV, "variables")
S1 = Unknown("s1", ("n",), "rest")


def scanned(text):
    return PrefixState(completed={}, active_leaf=("n",), scanned=text)


def env_with(*names):
    return Env(types={1: "S"}, variables={name: 1 for name in names}, fields={})


class Rewrite(unittest.TestCase):
    def test_variable_use(self):
        condition = compile_reachability(prefixify(GRAMMAR, COMPILER.summary("variable_use"), scanned("ou")))
        self.assertEqual(simplify(condition), NonEmpty(MatchFilter(PrefixFilter(Keys(VARIABLES), "ou"), "[a-z]+")))

    def test_nothing_scanned(self):
        # Match and HasKey on s1 alone: the prefix is "".
        condition = Any((S1,), And((Match("[a-z]+", S1), HasKey(VARIABLES, S1))))
        self.assertEqual(simplify(condition), NonEmpty(MatchFilter(PrefixFilter(Keys(VARIABLES), ""), "[a-z]+")))


class ThroughOnScan(unittest.TestCase):
    """onscan with the real evaluator, scanning "u" after "o" in variable_use."""

    def check(self, env):
        return onscan(GRAMMAR, COMPILER.summary("variable_use"), scanned("o"), env, "u")

    def test_reachable(self):
        self.assertIs(self.check(env_with("output", "len")), True)

    def test_unreachable(self):
        self.assertIs(self.check(env_with("len", "oz")), False)  # no variable starts with "ou"

    def test_empty_table(self):
        self.assertIs(self.check(env_with()), False)

    def test_exact_name(self):
        self.assertIs(self.check(env_with("ou")), True)  # s1 = "" completes it

    def test_prefix_key_violating_the_pattern(self):
        self.assertIs(self.check(env_with("ou1", "ouT")), False)  # start with "ou", not [a-z]+


class FirstKeyOnly(Mapping):
    """A table whose key iteration fails after the first key."""

    def __iter__(self):
        yield "out"
        raise AssertionError("NonEmpty read past the first matching key")

    def __len__(self):
        return 2

    def __getitem__(self, key):
        raise KeyError(key)


class Laziness(unittest.TestCase):
    def test_non_empty_stops_at_the_first_item(self):
        expr = NonEmpty(MatchFilter(PrefixFilter(Keys(Ref("t")), "ou"), "[a-z]+"))
        self.assertIs(eval_expr(expr, env_with(), {"t": FirstKeyOnly()}, None), True)


class UnsupportedShapes(unittest.TestCase):
    """Shapes outside the rewrite stay Any, and evaluating them raises."""

    def assert_unsupported(self, condition):
        self.assertEqual(simplify(condition), condition)
        with self.assertRaises(NotImplementedError):
            eval_reachability(condition, env_with("ou"))

    def test_two_unknowns(self):
        chain = COMPILER.summary("chain")
        state = PrefixState(completed={("v", "n"): "x"}, active_leaf=("f1", "n"), scanned="a")
        self.assert_unsupported(compile_reachability(prefixify(GRAMMAR, chain, state)))

    def test_different_texts(self):
        text = Concat((Const("o"), S1))
        self.assert_unsupported(Any((S1,), And((Match("[a-z]+", text), HasKey(VARIABLES, Concat((Const("u"), S1)))))))

    def test_non_string_key_table(self):
        text = Concat((Const("o"), S1))
        self.assert_unsupported(Any((S1,), And((Match("[a-z]+", text), HasKey(Ref(ENV, "types"), text)))))

    def test_invalid_pattern(self):
        text = Concat((Const("o"), S1))
        self.assert_unsupported(Any((S1,), And((Match("[a-z", text), HasKey(VARIABLES, text)))))

    def test_conditions_in_another_order(self):
        text = Concat((Const("o"), S1))
        self.assert_unsupported(Any((S1,), And((HasKey(VARIABLES, text), Match("[a-z]+", text)))))


if __name__ == "__main__":
    unittest.main()
