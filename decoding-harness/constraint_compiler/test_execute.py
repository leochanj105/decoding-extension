"""Tests for direct relational evaluation with lazy reuse (execute.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_execute

Joined-table fixture (FIXTURE_ENV, type ids are strings):
    variables x -> A;  fields A.ab -> B, A.ac -> C, B.xy -> D, C.yz -> D
    context receiver = x, target = D
    R = Join(Scan(variables, (receiver, t0)), Scan(fields, (t0, name1, t1)),
             Scan(fields, (t1, name2, target)))
      = {(ab, xy), (ac, yz)} as (name1, name2)
    check = c2 == "." AND NonEmpty(Select(R, name1 == c0 ++ c1 AND StartsWith(name2, c3)))
References: test_relational.evaluate (the relational reference evaluator) on the same check
with the parameters written as constants, and R enumerated directly from the Env.
Compiler-generated checks (x., x.a, wrapped) are compared with test_relational.evaluate.
"""

import itertools
import unittest

from .compact import LoweringError, completion_query, optimize
from .evaluate import EvalError
from .execute import _cursor, accepts, prepare
from .ir import After, And, Concat, Const, Env, Eq, Join, NonEmpty, Ref, Scan, Select, StartsWith, TokenChar, Unknown, Var
from .relational import lower_relational, token_check
from .test_compact import AFTER_OPEN, AFTER_X_DOT, AFTER_X_DOT_A, BEFORE_WRAPPED, CHAIN, ENV, GRAMMAR, WRAPPED, WRAPPED_GRAMMAR
from .test_enter import FIELDS, VARIABLES
from .test_relational import evaluate

c0, c1, c2, c3 = (TokenChar(i) for i in range(4))
t0, t1 = Var("t0"), Var("t1")
name1, name2 = Unknown("name1", (), "whole"), Unknown("name2", (), "whole")
CONTEXT = {"receiver": "x", "target": "D"}
FIXTURE_FIELDS = {("A", "ab"): "B", ("A", "ac"): "C", ("B", "xy"): "D", ("C", "yz"): "D"}
FIXTURE_ENV = Env(types={}, variables={"x": "A"}, fields=FIXTURE_FIELDS)
EXPECTED = {"ab.x": True, "ab.y": False, "ac.y": True, "ab!x": False}


def relation(receiver, target):
    return Join((Scan(VARIABLES, (receiver, t0)), Scan(FIELDS, (t0, name1, t1)), Scan(FIELDS, (t1, name2, target))))


def check(receiver, target):
    selected = Select(relation(receiver, target), And((Eq(name1, Concat((c0, c1))), StartsWith(name2, c3))))
    return And((Eq(c2, Const(".")), NonEmpty(selected)))


PARAMETERIZED = check(Ref("receiver"), Ref("target"))
R = relation(Const("x"), Const("D"))  # the specialized R


def pairs(env, receiver, target):
    """R enumerated directly: (name1, name2) along receiver -> f1 -> f2 ending at target."""
    t = env.variables[receiver]
    return [(f1, f2) for (o1, f1), u in env.fields.items() if o1 == t for (o2, f2), v in env.fields.items() if o2 == u and v == target]


def direct(env, token):
    return token[2] == "." and any(f1 == token[:2] and f2.startswith(token[3]) for f1, f2 in pairs(env, "x", "D"))


def state(prepared):
    return {node: (len(c.buffer), c.exhausted) for node, c in prepared.caches.items()}


class Fixture(unittest.TestCase):
    def test_relevant_pairs(self):
        self.assertEqual(pairs(FIXTURE_ENV, "x", "D"), [("ab", "xy"), ("ac", "yz")])

    def test_expected_tokens(self):
        prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        for token, expected in EXPECTED.items():
            with self.subTest(token):
                self.assertEqual(accepts(prepared, token), expected)

    def test_matches_references(self):
        prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        reference = check(Const("x"), Const("D"))
        for token in map("".join, itertools.product("abcxyz.!", repeat=4)):
            with self.subTest(token):
                expected = evaluate(reference, token, FIXTURE_ENV)
                self.assertEqual(expected, direct(FIXTURE_ENV, token))
                self.assertEqual(accepts(prepared, token), expected)

    def test_specialization_keeps_structure(self):
        # Parameters become constants; the token characters, columns and the Join remain.
        self.assertEqual(prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4).check, check(Const("x"), Const("D")))

    def test_caches_are_exactly_the_token_independent_relations(self):
        prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        self.assertEqual(set(prepared.caches), {R} | set(R.relations))  # the Select uses c0, c1, c3


class Reuse(unittest.TestCase):
    def test_independent_cursors(self):
        prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        cache = prepared.caches[R]
        first, second = _cursor(cache), _cursor(cache)
        a1 = next(first)
        b1 = next(second)  # replayed, not produced again
        self.assertIs(a1, b1)
        self.assertEqual(len(cache.buffer), 1)
        a2 = next(first)  # advances the shared producer
        self.assertEqual(len(cache.buffer), 2)
        b2 = next(second)
        self.assertIs(a2, b2)
        self.assertEqual([(r[name1], r[name2]) for r in (a1, a2)], [("ab", "xy"), ("ac", "yz")])
        for cursor in (first, second):
            self.assertEqual(list(cursor), [])
        self.assertTrue(cache.exhausted)

    def test_continuation_after_early_success(self):
        prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        cache = prepared.caches[R]
        self.assertTrue(accepts(prepared, "ab.x"))
        self.assertEqual(len(cache.buffer), 1)  # stopped at the first record
        self.assertFalse(cache.exhausted)  # the producer is suspended, not closed
        first = cache.buffer[0]
        self.assertTrue(accepts(prepared, "ac.y"))  # needs the second record: the producer resumes
        self.assertEqual(len(cache.buffer), 2)
        self.assertIs(cache.buffer[0], first)

    def test_reuses_produced_records(self):
        prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        for token in EXPECTED:
            accepts(prepared, token)
        before = state(prepared)
        records = {node: list(c.buffer) for node, c in prepared.caches.items()}
        for token, expected in EXPECTED.items():
            self.assertEqual(accepts(prepared, token), expected)
        self.assertEqual(state(prepared), before)  # nothing produced again
        for node, c in prepared.caches.items():
            self.assertTrue(all(a is b for a, b in zip(c.buffer, records[node], strict=True)))

    def test_records_do_not_depend_on_tokens(self):
        # Two preparations driven by different tokens buffer the same records in the same order
        # (each sequence ends with zz.z, which passes c2 == "." and matches nothing, so every
        # cache is exhausted).
        buffers = []
        for tokens in (("ab.x", "ab!x", "zz.z"), ("ac.y", "ab.y", "zz.z")):
            prepared = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
            for token in tokens:
                accepts(prepared, token)
            buffers.append({node: c.buffer for node, c in prepared.caches.items()})
        self.assertEqual(buffers[0], buffers[1])


class EnvIsolation(unittest.TestCase):
    def test_preparations_are_independent(self):
        other_env = Env(types={}, variables={"x": "A"}, fields={("A", "ab"): "B", ("B", "xq"): "D"})
        first = prepare(PARAMETERIZED, FIXTURE_ENV, CONTEXT, 4)
        second = prepare(PARAMETERIZED, other_env, CONTEXT, 4)
        self.assertTrue(all(first.caches[n] is not second.caches[n] for n in first.caches))
        for token in ("ab.x", "ac.y", "ab.y", "ab.x", "ac.y"):  # interleaved
            with self.subTest(token):
                self.assertEqual(accepts(first, token), direct(FIXTURE_ENV, token))
                self.assertEqual(accepts(second, token), direct(other_env, token))
        self.assertEqual((accepts(first, "ac.y"), accepts(second, "ac.y")), (True, False))

    def test_env_is_a_snapshot(self):
        fields = dict(FIXTURE_FIELDS)
        prepared = prepare(PARAMETERIZED, Env(types={}, variables={"x": "A"}, fields=fields), CONTEXT, 4)
        fields[("B", "xz")] = "D"  # a later change to the caller's dictionary
        fields.pop(("A", "ab"))
        self.assertTrue(accepts(prepared, "ab.x"))
        self.assertTrue(accepts(prepared, "ac.y"))


def compiled(grammar, summaries, state):
    query = lower_relational(optimize(completion_query(grammar, summaries, state)))
    return token_check(query, (c0, c1, c2, c3))


class CompilerOutput(unittest.TestCase):
    """Checks generated by the compiler (no parameters), against the reference evaluator."""

    EXAMPLE = Env(types={}, variables={"x": 1}, fields={(1, "ab"): 2, (1, "ax"): 3, (2, "cat"): 4})
    WRAPPED_ENV = Env(types={}, variables={"ab": 1, "abc": 2, "x": 3}, fields={})
    CASES = [
        ("x. example", (GRAMMAR, CHAIN, AFTER_X_DOT), EXAMPLE, "abctxz."),
        ("x. ENV", (GRAMMAR, CHAIN, AFTER_X_DOT), ENV, "abcdeQ."),
        ("x.a ENV", (GRAMMAR, CHAIN, AFTER_X_DOT_A), ENV, "abcde."),
        ("wrapped start", (WRAPPED_GRAMMAR, WRAPPED, BEFORE_WRAPPED), WRAPPED_ENV, "abcx()"),
        ("wrapped after (", (WRAPPED_GRAMMAR, WRAPPED, AFTER_OPEN), WRAPPED_ENV, "abcx()"),
    ]

    def test_agrees_with_reference(self):
        for name, args, env, alphabet in self.CASES:
            generated = compiled(*args)
            prepared = prepare(generated, env, {}, 4)
            with self.subTest(name):
                accepted = 0
                for token in map("".join, itertools.product(alphabet, repeat=4)):
                    expected = evaluate(generated, token, env)
                    accepted += expected
                    self.assertEqual(accepts(prepared, token), expected, token)
                self.assertGreater(accepted, 0)

    def test_example_tokens(self):
        prepared = prepare(compiled(GRAMMAR, CHAIN, AFTER_X_DOT), self.EXAMPLE, {}, 4)
        self.assertEqual([accepts(prepared, t) for t in ("ab.c", "ax.c", "ab.z")], [True, False, False])

    def test_token_inside_first_field_name(self):
        prepared = prepare(compiled(GRAMMAR, CHAIN, AFTER_X_DOT), ENV, {}, 4)
        self.assertTrue(accepts(prepared, "abcd"))  # x.abcd: only abcde continues it

    def test_wrapped_variable_ab(self):
        prepared = prepare(compiled(WRAPPED_GRAMMAR, WRAPPED, BEFORE_WRAPPED), Env(types={}, variables={"ab": 1}, fields={}), {}, 4)
        self.assertTrue(accepts(prepared, "(ab)"))


class Specialization(unittest.TestCase):
    def test_folds_parameters_and_constants(self):
        rel = NonEmpty(Scan(VARIABLES, (Ref("receiver"), None)))
        prepared = prepare(And((Eq(Ref("receiver"), Const("x")), Eq(c0, Concat((Const("a"), Const("b")))), rel)), FIXTURE_ENV, CONTEXT, 4)
        self.assertEqual(prepared.check, And((Eq(c0, Const("ab")), NonEmpty(Scan(VARIABLES, (Const("x"), None))))))

    def test_operands_before_a_deciding_constant_are_kept(self):
        rel = NonEmpty(Scan(VARIABLES, (Const("x"), None)))
        prepared = prepare(And((rel, Eq(Ref("receiver"), Const("y")), rel)), FIXTURE_ENV, CONTEXT, 4)
        self.assertEqual(prepared.check, And((rel, Const(False))))

    def test_failing_constant_operation_left_to_run_time(self):
        guarded = And((Eq(c0, Const("z")), Eq(After(Const("ab"), Const("x")), Const(""))))
        prepared = prepare(guarded, FIXTURE_ENV, {}, 4)
        self.assertEqual(prepared.check, guarded)
        self.assertFalse(accepts(prepared, "ab.x"))  # short-circuits before the After
        with self.assertRaises(EvalError):
            accepts(prepared, "zb.x")


class Unsupported(unittest.TestCase):
    def assertRejected(self, check, context=CONTEXT):
        with self.assertRaises(LoweringError):
            prepare(check, FIXTURE_ENV, context, 4)

    def test_unresolved_parameter(self):
        self.assertRejected(PARAMETERIZED, {"receiver": "x"})

    def test_token_character_outside_the_token(self):
        self.assertRejected(Eq(TokenChar(4), Const(".")))

    def test_column_outside_any_relation(self):
        self.assertRejected(Eq(name1, c0))

    def test_correlated_predicate(self):
        # name2 is bound by neither the Select's relation nor anything it can see.
        self.assertRejected(NonEmpty(Join((Scan(FIELDS, (t0, name2, None)), Select(Scan(FIELDS, (t0, name1, None)), Eq(name1, name2))))))

    def test_relation_inside_a_predicate(self):
        inner = NonEmpty(Scan(FIELDS, (t0, name2, None)))
        self.assertRejected(NonEmpty(Select(Scan(FIELDS, (t0, name1, None)), And((inner, Eq(name1, c0))))))

    def test_producer_error_is_not_end_of_stream(self):
        prepared = prepare(NonEmpty(Scan(VARIABLES, (t0,))), FIXTURE_ENV, {}, 4)  # pattern too short
        for _ in range(2):
            with self.assertRaises(EvalError):
                accepts(prepared, "ab.x")


if __name__ == "__main__":
    unittest.main()
