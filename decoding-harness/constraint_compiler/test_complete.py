"""Tests for the oncomplete hook: a complete match of the current rule, checked against its own
conditions and then the inherited requirement. Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_complete
"""

import copy
import unittest

from .field_chain import GRAMMAR, SEMANTICS
from .hooks import oncomplete
from .ir import ENV as ENV_NAME, Const, Env, Eq, IRError, LeafText, Lookup, Ref
from .prefix import ChildRequirement, EntryState, requirement_for
from .summary import SummaryCompiler
from .test_enter import MockEvaluator, chain_after_x

CHAIN = SummaryCompiler(GRAMMAR, SEMANTICS)
ENV = Env(types={1: "S", 2: "T"}, variables={"x": 1, "len": 2}, fields={(1, "a"): 2})


class OwnConditions(unittest.TestCase):
    """variable_use ::= n:identifier, whose own condition is: n is a variable."""

    def test_declared_variable(self):
        # Input: variable_use matched "x"; x is a variable.
        self.assertIs(oncomplete(GRAMMAR, CHAIN.summary("variable_use"), {("n",): "x"}, ENV), True)

    def test_undeclared_variable(self):
        # Input: variable_use matched "z"; z is not a variable.
        self.assertIs(oncomplete(GRAMMAR, CHAIN.summary("variable_use"), {("n",): "z"}, ENV), False)


class InheritedCondition(unittest.TestCase):
    def test_inherited_rejects_a_valid_completion(self):
        # Input: variable_use matched "x" (a variable), inheriting "the name must be len".
        must_be_len = ChildRequirement("variable_use", Eq(LeafText(("n",)), Const("len")))
        summary = CHAIN.summary("variable_use")
        # Expected: own condition true, inherited false -> rejected; "len" passes both.
        self.assertIs(oncomplete(GRAMMAR, summary, {("n",): "x"}, ENV, inherited=must_be_len), False)
        self.assertIs(oncomplete(GRAMMAR, summary, {("n",): "len"}, ENV, inherited=must_be_len), True)

    def test_own_conditions_are_checked_first(self):
        # Input: variable_use matched "z" (not a variable), inheriting "the type of the name is
        # 1", which looks the name up without a guard. Expected: the own condition rejects
        # first, so the unguarded Lookup of z is never reached (False, not an error).
        type_is_1 = ChildRequirement("variable_use", Eq(Lookup(Ref(ENV_NAME, "variables"), LeafText(("n",))), Const(1)))
        self.assertIs(oncomplete(GRAMMAR, CHAIN.summary("variable_use"), {("n",): "z"}, ENV, inherited=type_is_1), False)

    def test_completing_first_field_keeps_the_later_any(self):
        # Input: inside chain after "x.", f1 (field_use) matched "a", inheriting chain's
        # requirement on f1; a mock evaluator answering True (wiring only, not acceptance).
        inherited = requirement_for(GRAMMAR, CHAIN.summary("chain"), EntryState({("v", "n"): "x"}, ("f1",)))
        completed = {("n",): "a"}
        mock = MockEvaluator(True)
        # Operation.
        answer = oncomplete(GRAMMAR, CHAIN.summary("field_use"), completed, ENV, inherited=inherited, evaluate=mock)
        # Expected: field_use has no own conditions, so the condition is the inherited one with
        # f1's name = "a", still quantifying f2's name:
        #   exists second_field_name: [a-z]+ matches "a" and second_field_name and x is a
        #   variable and (type of x, "a") is a field and (its type, second_field_name) is a field
        ((condition, env),) = mock.calls
        self.assertEqual(condition, chain_after_x(Const("a")))
        self.assertIs(env, ENV)
        self.assertIs(answer, True)  # the mock's answer: wiring, not acceptance

    def test_real_evaluator_unsupported_for_the_later_any(self):
        inherited = requirement_for(GRAMMAR, CHAIN.summary("chain"), EntryState({("v", "n"): "x"}, ("f1",)))
        with self.assertRaises(NotImplementedError):
            oncomplete(GRAMMAR, CHAIN.summary("field_use"), {("n",): "a"}, ENV, inherited=inherited)


class Inputs(unittest.TestCase):
    def test_texts_and_env_unchanged(self):
        completed = {("n",): "x"}
        before = (copy.deepcopy(completed), dict(ENV.types), dict(ENV.variables), dict(ENV.fields))
        oncomplete(GRAMMAR, CHAIN.summary("variable_use"), completed, ENV)
        self.assertEqual((completed, dict(ENV.types), dict(ENV.variables), dict(ENV.fields)), before)

    def test_completed_must_cover_every_leaf_with_a_matching_text(self):
        summary = CHAIN.summary("variable_use")
        for completed in ({}, {("n",): "x", ("m",): "y"}, {("n",): "X1"}):
            with self.subTest(completed=completed), self.assertRaises(IRError):
                oncomplete(GRAMMAR, summary, completed, ENV)


if __name__ == "__main__":
    unittest.main()
