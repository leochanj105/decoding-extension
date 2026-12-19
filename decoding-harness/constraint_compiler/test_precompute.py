"""Tests for precomputation (precompute.py; mask.Continuation with precompute on): automatic
identification of token-independent subtrees, reuse across token lengths, lazy shared
results that stop early and resume, and the fallback to the existing path when eager
evaluation is not shown to be safe.
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_precompute
"""

import unittest
from collections import Counter

from . import execute
from .compact import completion_query, optimize
from .evaluate import EvalError
from .execute import _specialize
from .ir import Const, Env, Eq, Join, Match, Materialized, ProjectText, Ref, Scan, Select, StartsWith, TokenChar, Unknown, Var
from .mask import Continuation, token_mask
from .relational import independent_relations, lower_relational, token_check
from .test_compact import AFTER_X_DOT, CHAIN, ENV, GRAMMAR
from .test_execute import CONTEXT, FIXTURE_ENV, name1, name2
from .test_mask import EXAMPLE, JOINED, SYNTHETIC, chains, expected_mask

VARIABLES, FIELDS, TYPES = Ref("env", "variables"), Ref("env", "fields"), Ref("env", "types")
a, b, t, u = Unknown("a", (), "whole"), Unknown("b", (), "whole"), Var("t"), Var("u")
X_DOT = lower_relational(optimize(completion_query(GRAMMAR, CHAIN, AFTER_X_DOT)))
W2 = (TokenChar(0), TokenChar(1))


class Identification(unittest.TestCase):
    def test_x_dot_query_whole_join_is_one_boundary(self):
        s = Continuation(X_DOT, ENV)
        self.assertEqual(s.precomputed.report, ((X_DOT.relation, None),))
        self.assertEqual(s.precomputed.query, ProjectText(Materialized(X_DOT.relation), X_DOT.text))

    def test_token_dependent_member_is_left_out(self):
        independent = Select(Scan(TYPES, (t, a)), Match("[a-z]+", a))
        dependent = Select(Scan(VARIABLES, (b, t)), StartsWith(b, TokenChar(0)))
        self.assertEqual(independent_relations(Join((independent, dependent))), [independent])
        self.assertEqual(independent_relations(Join((Scan(TYPES, (t, a)), dependent))), [])  # bare Scans only

    def test_select_using_a_column_bound_outside_it_is_not_independent(self):
        outer = Select(Scan(VARIABLES, (b, t)), Eq(b, a))  # a is bound by the other member
        self.assertEqual(independent_relations(Join((Scan(TYPES, (u, a)), outer))), [])

    def test_boundary_survives_token_pushdown(self):
        bounded = Continuation(X_DOT, ENV).precomputed.query
        self.assertEqual(token_check(bounded, W2).items.relation, Materialized(X_DOT.relation))
        self.assertIsInstance(token_check(X_DOT, W2).items, Join)  # without it, pushdown splits R


class Reuse(unittest.TestCase):
    def test_precomputed_rows_shared_across_lengths(self):
        execute.STATS = Counter()
        try:
            s = Continuation(X_DOT, ENV, precompute="eager")
            after_precompute = dict(execute.STATS)
            for n in range(8):
                s.can_continue(b"abcde.bc"[:n])
            s.can_stop()
            self.assertEqual((execute.STATS["scan_rows"], execute.STATS["produced_cached"]),
                             (after_precompute["scan_rows"], after_precompute["produced_cached"]))
        finally:
            execute.STATS = None
        self.assertTrue(all(p.caches is s.shared for p in list(s._prepared.values()) + [s._stop]))
        self.assertEqual(s.materialized_rows(), 4)

    def test_complete_rows_keep_column_correlation(self):
        s = Continuation(JOINED, FIXTURE_ENV, CONTEXT, precompute="eager")
        (subtree,) = s.precomputed.proven
        rows = s.shared[_specialize(subtree, s.context, 0)].buffer
        self.assertEqual({(r[name1], r[name2]) for r in rows}, {("ab", "xy"), ("ac", "yz")})
        self.assertEqual({len(r) for r in rows}, {4})  # t0, name1, t1, name2: not projected
        self.assertEqual([s.can_continue(w) for w in (b"ab.x", b"ab.y", b"ac.y")], [True, False, True])

    def test_nothing_shared_across_envs(self):
        one, two = Continuation(X_DOT, ENV), Continuation(X_DOT, EXAMPLE)
        self.assertIsNot(one.shared, two.shared)
        for s, env in ((one, ENV), (two, EXAMPLE)):
            self.assertEqual(token_mask(s, SYNTHETIC), expected_mask(SYNTHETIC, chains(env), b"x."))


class Lazy(unittest.TestCase):
    def test_stops_early_and_resumes(self):
        # JOINED's boundary produces ab.xy, then ac.yz.
        s = Continuation(JOINED, FIXTURE_ENV, CONTEXT, precompute="lazy")
        others = [Continuation(JOINED, FIXTURE_ENV, CONTEXT, precompute=m) for m in ("off", "eager")]
        self.assertEqual(s.materialized(), [(0, False)])  # nothing produced at construction
        steps = [(b"ab", True, (1, False)), (b"ac", True, (2, False)), (b"zz", False, (2, True))]
        for token, answer, state in steps:
            with self.subTest(token):
                self.assertEqual(s.can_continue(token), answer)
                self.assertEqual([o.can_continue(token) for o in others], [answer, answer])
                self.assertEqual(s.materialized(), [state])
                if token == b"ab":
                    (subtree,) = s.precomputed.proven
                    buffer = s.shared[_specialize(subtree, s.context, 0)].buffer
                    first = buffer[0]
        self.assertIs(buffer[0], first)  # replayed, not produced again
        self.assertEqual({(r[name1], r[name2]) for r in buffer}, {("ab", "xy"), ("ac", "yz")})


class Fallback(unittest.TestCase):
    # Field name 7 is not a string: Match on it raises. Lazy evaluation of "x.a" stops at the
    # first chain and never reaches it; eager evaluation of the join would.
    BAD = Env(types={}, variables={"x": 1}, fields={(1, "ab"): 2, (2, "cd"): 3, (1, 7): 2})

    def test_unsafe_subtree_keeps_the_lazy_path_and_its_errors(self):
        s = Continuation(X_DOT, self.BAD)
        ((subtree, reason),) = s.precomputed.report
        self.assertIn("not known to be error-free", reason)
        self.assertIsNone(s.precomputed.query)
        self.assertEqual(s.shared, {})  # nothing evaluated eagerly
        off = Continuation(X_DOT, self.BAD, precompute=False)
        self.assertEqual((s.can_continue(b"a"), off.can_continue(b"a")), (True, True))
        for source in (s, off):
            with self.assertRaises(EvalError):
                source.can_continue(b"z")  # reaches the bad row: raised, not suppressed

    def test_sibling_branch_facts_do_not_justify_a_predicate(self):
        # k is a str in every variables row but 7 in one fields row; Match(k) inside the
        # fields branch is evaluated on that row before any join with variables.
        k = Unknown("k", (), "whole")
        unsafe = Select(Scan(FIELDS, (u, k, None)), Match("[a-z]+", k))
        query = ProjectText(Join((Scan(VARIABLES, (k, t)), unsafe)), k)
        env = Env(types={}, variables={"ab": 1}, fields={(1, "ab"): 2, (1, 7): 2})
        for mode in ("lazy", "eager"):
            with self.subTest(mode):
                s = Continuation(query, env, precompute=mode)  # eager evaluation would raise here
                ((_, reason),) = s.precomputed.report
                self.assertIn("Match", reason)
                self.assertIsNone(s.precomputed.query)
                self.assertEqual(s.shared, {})
                off = Continuation(query, env, precompute="off")
                # "z": the original path rejects every variables row, so the join never reaches
                # Match on 7; the fallback must also answer False without raising.
                for token, answer in ((b"a", True), (b"z", False)):
                    self.assertEqual((s.can_continue(token), off.can_continue(token)), (answer, answer))

    def test_check_not_shown_error_free_uses_the_original_query(self):
        # No Select inside: eager evaluation is safe. But a is not shown to hold only
        # strings, so the token predicate StartsWith(a, ...) above the boundary is not total.
        query = ProjectText(Join((Scan(VARIABLES, (Const("x"), t)), Scan(FIELDS, (t, a, None)))), a)
        env = Env(types={}, variables={"x": 1}, fields={(1, "ab"): 2, (1, 7): 2})
        s = Continuation(query, env)
        self.assertIsNotNone(s.precomputed.query)
        self.assertIsNot(s.prepared(1).caches, s.shared)
        off = Continuation(query, env, precompute=False)
        self.assertEqual((s.can_continue(b"a"), off.can_continue(b"a")), (True, True))


if __name__ == "__main__":
    unittest.main()
