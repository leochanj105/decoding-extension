"""Tests for the onscan wrapper. Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_hooks
"""

import unittest

from .field_chain import GRAMMAR, SEMANTICS
from .hooks import onscan
from .ir import ENV, And, Any, Concat, Const, HasKey, Match, Ref, Unknown
from .prefix import PrefixState
from .summary import SummaryCompiler
from .test_reference_evaluator import ENV_A

VARIABLE_USE = SummaryCompiler(GRAMMAR, SEMANTICS).summary("variable_use")


def scanned_o():
    return PrefixState(completed={}, active_leaf=("n",), scanned="o")


class Recorder:
    """A mock evaluator: records what it receives and returns a fixed answer."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, condition, env):
        self.calls.append((condition, env))
        return self.answer


class OnScan(unittest.TestCase):
    def test_evaluator_receives_the_candidate_condition_and_env(self):
        recorder = Recorder(True)
        onscan(GRAMMAR, VARIABLE_USE, scanned_o(), ENV_A, "u", evaluate=recorder)
        s1 = Unknown("s1", ("n",), "rest")
        text = Concat((Const("ou"), s1))
        ((condition, env),) = recorder.calls
        self.assertEqual(condition, Any((s1,), And((Match("[a-z]+", text), HasKey(Ref(ENV, "variables"), text)))))
        self.assertIs(env, ENV_A)

    def test_returns_the_evaluators_answer(self):
        self.assertIs(onscan(GRAMMAR, VARIABLE_USE, scanned_o(), ENV_A, "u", evaluate=Recorder(True)), True)
        self.assertIs(onscan(GRAMMAR, VARIABLE_USE, scanned_o(), ENV_A, "u", evaluate=Recorder(False)), False)

    def test_original_state_unchanged(self):
        state = scanned_o()
        onscan(GRAMMAR, VARIABLE_USE, state, ENV_A, "u", evaluate=Recorder(True))
        self.assertEqual(state, scanned_o())
        self.assertEqual(state.scanned, "o")

    def test_one_concrete_character(self):
        for c in ("", "uv", None):
            with self.subTest(c=c), self.assertRaises(ValueError):
                onscan(GRAMMAR, VARIABLE_USE, scanned_o(), ENV_A, c, evaluate=Recorder(True))

    def test_real_evaluator_raises_for_unsupported_any(self):
        # chain's Any has two unknowns, a shape the evaluator does not support yet.
        chain = SummaryCompiler(GRAMMAR, SEMANTICS).summary("chain")
        state = PrefixState(completed={("v", "n"): "x"}, active_leaf=("f1", "n"), scanned="")
        with self.assertRaises(NotImplementedError):
            onscan(GRAMMAR, chain, state, ENV_A, "a")


if __name__ == "__main__":
    unittest.main()
