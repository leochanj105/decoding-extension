"""Tests for the reference evaluator on the field-chain fragment. The matched texts are
supplied directly (no parser). Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_reference_evaluator
"""

import dataclasses
import unittest

from .evaluate import Accepted, EvalError, Occurrence, Rejected, evaluate
from .field_chain import CHAIN, GRAMMAR, SEMANTICS
from .grammar import Lexical, Child
from .ir import (
    ENV,
    TEXT_ONLY,
    And,
    Const,
    Env,
    Eq,
    HasKey,
    IRError,
    Let,
    Lookup,
    Or,
    Ref,
    Require,
    RuleSemantics,
    validate,
)


def chain(v, f1, f2):
    """The chain occurrence for the text v.f1.f2."""

    def use(rule, name):
        return Occurrence(rule, name, {"n": Occurrence("identifier", name)})

    return Occurrence(
        "chain",
        f"{v}.{f1}.{f2}",
        {"v": use("variable_use", v), "f1": use("field_use", f1), "f2": use("field_use", f2)},
    )


# Two environments with different ids and names, to catch hardcoded values.
ENV_A = Env(
    types={1: "S", 2: "T", 3: "U"},
    variables={"x": 1},
    fields={(1, "a"): 2, (2, "b"): 3},
)
ENV_B = Env(
    types={10: "P", 20: "Q", 30: "R"},
    variables={"y": 10, "x": 20},
    fields={(10, "c"): 20, (20, "a"): 30, (30, "b"): 10},
)


def run(env, occurrence, semantics=SEMANTICS, grammar=GRAMMAR):
    return evaluate(grammar, semantics, env, occurrence)


class Acceptance(unittest.TestCase):
    def test_env_a(self):
        # x: S, S.a: T, T.b: U
        self.assertEqual(run(ENV_A, chain("x", "a", "b")), Accepted())

    def test_env_b(self):
        # y: P, P.c: Q, Q.a: R; and x: Q, Q.a: R, R.b: P.
        self.assertEqual(run(ENV_B, chain("y", "c", "a")), Accepted())
        self.assertEqual(run(ENV_B, chain("x", "a", "b")), Accepted())

    def test_same_text_differs_by_environment(self):
        # y.c.a: accepted in Env B; in Env A there is no variable y.
        self.assertEqual(run(ENV_B, chain("y", "c", "a")), Accepted())
        self.assertEqual(run(ENV_A, chain("y", "c", "a")), Rejected(("v",), 0))


class Rejections(unittest.TestCase):
    def test_unknown_variable(self):
        # variable_use's own Require (statement 0) fails, at child v.
        self.assertEqual(run(ENV_A, chain("z", "a", "b")), Rejected(("v",), 0))
        self.assertEqual(run(ENV_B, chain("z", "c", "a")), Rejected(("v",), 0))

    def test_field_absent_from_receiver_type(self):
        # chain's completion: statement 1 checks f1 on the variable's type, statement 3
        # checks f2 on f1's type. In Env A, b is a field of T but not of S, and a of S but
        # not of T: whether a name is accepted depends on its receiver.
        self.assertEqual(run(ENV_A, chain("x", "b", "b")), Rejected((), 1))  # S has no b
        self.assertEqual(run(ENV_A, chain("x", "a", "a")), Rejected((), 3))  # T has no a
        self.assertEqual(run(ENV_B, chain("y", "a", "a")), Rejected((), 1))  # P has no a
        self.assertEqual(run(ENV_B, chain("y", "c", "c")), Rejected((), 3))  # Q has no c


class EnvIsReadOnly(unittest.TestCase):
    def test_unchanged_by_evaluation(self):
        before = {t: dict(getattr(ENV_A, t)) for t in ("types", "variables", "fields")}
        run(ENV_A, chain("x", "a", "b"))
        run(ENV_A, chain("x", "b", "b"))
        after = {t: dict(getattr(ENV_A, t)) for t in ("types", "variables", "fields")}
        self.assertEqual(before, after)

    def test_tables_cannot_be_assigned(self):
        with self.assertRaises(TypeError):
            ENV_A.variables["w"] = 1
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ENV_A.variables = {}

    def test_later_changes_to_callers_dicts_do_not_reach_env(self):
        variables = {"x": 1}
        fields = {(1, "a"): 2, (2, "b"): 3}
        env = Env(types={1: "S", 2: "T", 3: "U"}, variables=variables, fields=fields)
        variables["z"] = 1
        fields[(1, "b")] = 2
        self.assertEqual(dict(env.variables), {"x": 1})
        self.assertEqual(run(env, chain("z", "a", "b")), Rejected(("v",), 0))
        self.assertEqual(run(env, chain("x", "b", "b")), Rejected((), 1))


class NoSilentSuccess(unittest.TestCase):
    def test_lookup_of_missing_key_is_an_error(self):
        # chain without its Require for f1 (statement 1): looking up (S, b) must fail loudly.
        unchecked = dataclasses.replace(CHAIN, completion=CHAIN.completion[:1] + CHAIN.completion[2:])
        with self.assertRaises(EvalError):
            run(ENV_A, chain("x", "b", "b"), semantics=dict(SEMANTICS, chain=unchecked))

    def test_unregistered_rule(self):
        # identifier omitted: the semantics are rejected, not run without the leaf.
        semantics = {k: v for k, v in SEMANTICS.items() if k != "identifier"}
        with self.assertRaises(IRError):
            run(ENV_A, chain("x", "a", "b"), semantics=semantics)

    def test_occurrence_of_unknown_rule(self):
        with self.assertRaises(IRError):
            run(ENV_A, Occurrence("expression", "x"))

    def test_occurrence_with_wrong_children(self):
        occurrence = chain("x", "a", "b")
        missing_f2 = Occurrence("chain", "x.a", {k: v for k, v in occurrence.children.items() if k != "f2"})
        with self.assertRaises(IRError):
            run(ENV_A, missing_f2)


# A tiny rule for checks of their own: pair ::= a:identifier b:identifier.
PAIR_GRAMMAR = {"pair": (Child("a", "identifier"), Child("b", "identifier")), "identifier": Lexical("[a-z]+")}


def pair_semantics(completion=()):
    return {"pair": RuleSemantics(completion), "identifier": TEXT_ONLY}


def pair(a, b):
    return Occurrence("pair", a + b, {"a": Occurrence("identifier", a), "b": Occurrence("identifier", b)})


class ReferenceScope(unittest.TestCase):
    def assert_invalid(self, completion):
        with self.assertRaises(IRError):
            validate(PAIR_GRAMMAR, pair_semantics(completion))

    def test_valid_definition(self):
        # The base the other checks change in one place each.
        validate(PAIR_GRAMMAR, pair_semantics((Let("t", Ref("a", "text")), Require(Eq(Ref("t"), Ref("b", "text"))))))

    def test_temporary_used_before_its_let(self):
        self.assert_invalid((Require(Eq(Ref("t"), Ref("b", "text"))), Let("t", Ref("a", "text"))))

    def test_unknown_label(self):
        self.assert_invalid((Require(Eq(Ref("c", "text"), Ref("b", "text"))),))

    def test_child_result_is_not_available(self):
        self.assert_invalid((Let("t", Ref("a", "result")),))
        self.assert_invalid((Require(Eq(Ref("a", "result"), Ref("b", "text"))),))

    def test_child_attribute_must_be_text(self):
        self.assert_invalid((Let("t", Ref("a", "value")),))

    def test_temporary_has_no_attribute(self):
        self.assert_invalid((Let("t", Ref("a", "text")), Require(Eq(Ref("t", "text"), Ref("b", "text")))))

    def test_let_cannot_rebind(self):
        self.assert_invalid((Let("a", Const(1)),))
        self.assert_invalid((Let("t", Const(1)), Let("t", Const(2))))

    def test_unknown_env_table(self):
        self.assert_invalid((Require(HasKey(Ref(ENV, "globals"), Ref("a", "text"))),))

    def test_duplicate_labels(self):
        # Otherwise valid: the same definition with distinct labels validates.
        completion = (Require(Eq(Ref("a", "text"), Const("x"))),)
        duplicate = {"pair": (Child("a", "identifier"), Child("a", "identifier")), "identifier": Lexical("[a-z]+")}
        with self.assertRaises(IRError):
            validate(duplicate, pair_semantics(completion))
        validate(PAIR_GRAMMAR, pair_semantics(completion))


class BooleanExpressions(unittest.TestCase):
    """Conditions are checked through Require in the pair rule, in Env A (variables {x: 1})."""

    def check(self, cond, a, b):
        outcome = run(ENV_A, pair(a, b), semantics=pair_semantics((Require(cond),)), grammar=PAIR_GRAMMAR)
        return isinstance(outcome, Accepted)

    def test_eq(self):
        self.assertTrue(self.check(Eq(Ref("a", "text"), Ref("b", "text")), "x", "x"))
        self.assertFalse(self.check(Eq(Ref("a", "text"), Ref("b", "text")), "x", "y"))

    def test_and(self):
        both = And((Eq(Ref("a", "text"), Const("x")), Eq(Ref("b", "text"), Const("y"))))
        self.assertTrue(self.check(both, "x", "y"))
        self.assertFalse(self.check(both, "x", "x"))
        self.assertTrue(self.check(And(()), "x", "y"))

    def test_or(self):
        either = Or((Eq(Ref("a", "text"), Const("x")), Eq(Ref("b", "text"), Const("x"))))
        self.assertTrue(self.check(either, "q", "x"))
        self.assertFalse(self.check(either, "q", "q"))
        self.assertFalse(self.check(Or(()), "x", "y"))

    def test_nesting(self):
        cond = And((Or((Eq(Ref("a", "text"), Const("p")), Eq(Ref("a", "text"), Const("x")))),
                    Eq(Ref("b", "text"), Const("y"))))
        self.assertTrue(self.check(cond, "x", "y"))
        self.assertFalse(self.check(cond, "q", "y"))

    def test_and_short_circuits_before_an_invalid_lookup(self):
        # For a = "z", the HasKey is false, so the Lookup of the missing z is never evaluated.
        guarded = And((HasKey(Ref(ENV, "variables"), Ref("a", "text")),
                       Eq(Lookup(Ref(ENV, "variables"), Ref("a", "text")), Const(1))))
        self.assertFalse(self.check(guarded, "z", "y"))
        self.assertTrue(self.check(guarded, "x", "y"))

    def test_or_short_circuits_before_an_invalid_lookup(self):
        # For a = "z", the first condition is true, so the Lookup of z is never evaluated.
        guarded = Or((Eq(Ref("a", "text"), Const("z")),
                      Eq(Lookup(Ref(ENV, "variables"), Ref("a", "text")), Const(1))))
        self.assertTrue(self.check(guarded, "z", "y"))
        with self.assertRaises(EvalError):  # without the shortcut the Lookup is reached
            self.check(Or((Eq(Ref("a", "text"), Const("q")),) + guarded.conditions[1:]), "z", "y")

    def test_operands_must_be_bools(self):
        with self.assertRaises(EvalError):
            self.check(And((Const(1),)), "x", "y")
        with self.assertRaises(EvalError):
            self.check(Or((Const("yes"),)), "x", "y")


if __name__ == "__main__":
    unittest.main()
