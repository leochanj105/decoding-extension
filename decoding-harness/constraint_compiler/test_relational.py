"""Tests for relational token queries (relational.py): generated IR, equivalence with the
completion query, shared dependencies, substitution, folding, the two corrections (pushdown
keeps the remaining predicates; pruning keeps repeated columns), unsupported shapes.
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_relational

Shared fixtures from test_compact (reused, not redefined here):
    ENV: variables x -> 1; fields (1, a) (1, ab) (1, abc) (1, abcde) (1, Q) -> 2,
         (1, d) -> 4, (2, bcde) -> 3; type 4 has no fields.
    After "x." the legal completion suffixes are
        a.bcde, ab.bcde, abc.bcde, abcde.bcde
    ("Q" fails the identifier regex; "d" has type 4, which has no fields).
    AFTER_X_DOT_A is "x.a" (inside the first field's name); BEFORE_WRAPPED is the start of
    root ::= w:wrapped, wrapped ::= "(" n:identifier ")" with n a variable (only "x").
"""

import re
import unittest

from .compact import LoweringError, completion_query, optimize
from .ir import After, And, Any, Concat, Const, Eq, HasKey, IRError, Join, Match, NonEmpty, Or, ProjectText, Query, Scan, Select, StartsWith, TokenChar, Unknown, Var
from .relational import _predicate, _symbols, _text, lower_relational, prune, residual, select, substitute, token_check
from .test_compact import AFTER_X_DOT, AFTER_X_DOT_A, BEFORE_WRAPPED, CHAIN, ENV, GRAMMAR, WRAPPED, WRAPPED_GRAMMAR, allowed, strings
from .test_enter import FIELDS, IDENTIFIER, VARIABLES

c0, c1, c2, c3 = (TokenChar(i) for i in range(4))
s1 = Unknown("s1", ("f1", "n"), "rest")
s2 = Unknown("s2", ("f2", "n"), "whole")
t0, t1 = Var("t0"), Var("t1")


def M(text):
    return Match(IDENTIFIER, text)


def symbolic(n):
    return tuple(TokenChar(i) for i in range(n))


def relational(grammar, summaries, state):
    return lower_relational(optimize(completion_query(grammar, summaries, state)))


# Test-only evaluation of the relational form by iterating the Env tables (no string domains).


def _rows(relation, env, token):
    if isinstance(relation, Scan):
        for key, value in getattr(env, relation.table.attr).items():
            row, ok = {}, True
            for pattern, item in zip(relation.pattern, (key if isinstance(key, tuple) else (key,)) + (value,)):
                if isinstance(pattern, Const):
                    ok = ok and pattern.value == item
                elif pattern is not None:
                    ok = ok and row.setdefault(pattern, item) == item
            if ok:
                yield row
    elif isinstance(relation, Join):
        rows = [{}]
        for member in relation.relations:
            rows = [{**a, **b} for a in rows for b in _rows(member, env, token) if all(a[k] == b[k] for k in a.keys() & b.keys())]
        yield from rows
    else:  # Select
        yield from (row for row in _rows(relation.relation, env, token) if _value(relation.predicate, row, env, token))


def _value(expr, row, env, token):
    def v(e):
        return _value(e, row, env, token)

    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, (Unknown, Var)):
        return row[expr]
    if isinstance(expr, TokenChar):
        return token[expr.index]
    if isinstance(expr, Concat):
        return "".join(v(p) for p in expr.parts)
    if isinstance(expr, After):
        text, prefix = v(expr.text), v(expr.prefix)
        assert text.startswith(prefix), (text, prefix)
        return text[len(prefix):]
    if isinstance(expr, StartsWith):
        return v(expr.text).startswith(v(expr.prefix))
    if isinstance(expr, Eq):
        return v(expr.left) == v(expr.right)
    if isinstance(expr, Match):
        return re.fullmatch(expr.pattern, v(expr.text)) is not None
    if isinstance(expr, And):
        return all(v(c) for c in expr.conditions)
    if isinstance(expr, Or):
        return any(v(c) for c in expr.conditions)
    if isinstance(expr, NonEmpty):
        return any(True for _ in _rows(expr.items, env, token))
    if isinstance(expr, ProjectText):
        return {_value(expr.text, r, env, token) for r in _rows(expr.relation, env, token)}
    raise AssertionError(f"not evaluated by the test helper: {expr!r}")


def evaluate(expr, token="", env=ENV):
    return _value(expr, {}, env, token)


def _has_any(expr):
    if isinstance(expr, Any):
        return True
    if isinstance(expr, tuple):
        return any(_has_any(i) for i in expr)
    if hasattr(expr, "__dataclass_fields__") and not isinstance(expr, Const):
        return any(_has_any(getattr(expr, f)) for f in expr.__dataclass_fields__)
    return False


X_DOT_R = Join((
    Scan(VARIABLES, (Const("x"), t0)),
    Select(Scan(FIELDS, (t0, s1, t1)), M(s1)),
    Select(Scan(FIELDS, (t1, s2, None)), M(s2)),
))


class GeneratedIR(unittest.TestCase):
    def test_x_dot(self):
        query = relational(GRAMMAR, CHAIN, AFTER_X_DOT)
        self.assertEqual(query, ProjectText(X_DOT_R, Concat((s1, Const("."), s2))))
        # k = 0 (s1 = "") is refuted: the fact [a-z]+ on s1 rejects "".
        expected = NonEmpty(Select(X_DOT_R, Or((
            And((Eq(s1, c0), Eq(c1, Const(".")), StartsWith(s2, Concat((c2, c3))))),
            And((Eq(s1, Concat((c0, c1))), Eq(c2, Const(".")), StartsWith(s2, c3))),
            And((Eq(s1, Concat((c0, c1, c2))), Eq(c3, Const(".")))),
            StartsWith(s1, Concat((c0, c1, c2, c3))),
        ))))
        self.assertEqual(token_check(query, symbolic(4)), expected)
        self.assertFalse(_has_any((query, expected)))

    def test_x_dot_a(self):
        # L1: s1 (the rest after "a") := After(n, "a"); n is the first field's whole name.
        query = relational(GRAMMAR, CHAIN, AFTER_X_DOT_A)
        n = Unknown("s1_full", (), "whole")
        r = Join((
            Scan(VARIABLES, (Const("x"), t0)),
            Select(Scan(FIELDS, (t0, n, t1)), And((StartsWith(n, Const("a")), M(n)))),
            Select(Scan(FIELDS, (t1, s2, None)), M(s2)),
        ))
        self.assertEqual(query, ProjectText(r, Concat((After(n, Const("a")), Const("."), s2))))
        # k = 0 survives: the rest of the name is empty when n = "a".
        expected = NonEmpty(Select(r, Or((
            And((Eq(n, Const("a")), Eq(c0, Const(".")), StartsWith(s2, Concat((c1, c2, c3))))),
            And((Eq(n, Concat((Const("a"), c0))), Eq(c1, Const(".")), StartsWith(s2, Concat((c2, c3))))),
            And((Eq(n, Concat((Const("a"), c0, c1))), Eq(c2, Const(".")), StartsWith(s2, c3))),
            And((Eq(n, Concat((Const("a"), c0, c1, c2))), Eq(c3, Const(".")))),
            StartsWith(n, Concat((Const("a"), c0, c1, c2, c3))),
        ))))
        self.assertEqual(token_check(query, symbolic(4)), expected)

    def test_wrapped_literal_boundaries(self):
        query = relational(WRAPPED_GRAMMAR, WRAPPED, BEFORE_WRAPPED)
        name = Unknown("s1", ("w", "n"), "rest")
        r = Select(Scan(VARIABLES, (name, None)), M(name))
        self.assertEqual(query, ProjectText(r, Concat((Const("("), name, Const(")")))))
        # |name| = 0 or 1 would put ")" at c1 or c2 with more token after it: refuted.
        expected = And((Eq(c0, Const("(")), NonEmpty(Select(r, Or((
            And((Eq(name, Concat((c1, c2))), Eq(c3, Const(")")))),
            StartsWith(name, Concat((c1, c2, c3))),
        ))))))
        self.assertEqual(token_check(query, symbolic(4)), expected)


class Equivalence(unittest.TestCase):
    CASES = [
        (GRAMMAR, CHAIN, AFTER_X_DOT, {"abcd": True, "abc.": True, "ab.b": True, "a.bc": True, "a": True,
                                       "ab.z": False, "d.bc": False, "Q.bc": False, "d": False}),
        (GRAMMAR, CHAIN, AFTER_X_DOT_A, {"b.bc": True, "bcde": True, ".bcd": True, ".": True, "bcd.": False, ".zzz": False, "c": False}),
        (WRAPPED_GRAMMAR, WRAPPED, BEFORE_WRAPPED, {"(x)": True, "(x": True, "(a)": False, "(x))": False, "(x)a": False, "x": False}),
    ]

    def test_token_checks_and_residual_sets(self):
        for grammar, summaries, state, tokens in self.CASES:
            query = optimize(completion_query(grammar, summaries, state))
            rewritten = lower_relational(query)
            self.assertEqual(evaluate(rewritten), strings(query))  # the completion strings
            for token, answer in tokens.items():
                with self.subTest(token=token):
                    w = symbolic(len(token))
                    self.assertEqual(evaluate(token_check(rewritten, w), token), answer)  # rewritten
                    self.assertEqual(allowed(query, token), answer)  # reference
                    remaining = {s[len(token):] for s in strings(query) if s.startswith(token)}
                    self.assertEqual(evaluate(residual(rewritten, w), token), remaining)


class SharedDependency(unittest.TestCase):
    def test_type_is_joined_not_copied(self):
        query = relational(GRAMMAR, CHAIN, AFTER_X_DOT)
        scans = [m.relation if isinstance(m, Select) else m for m in query.relation.relations]
        self.assertEqual([t1 in s.pattern for s in scans], [False, True, True])
        # A mutant whose second scan has its own type column breaks the join: d.bc is
        # accepted, because (2, bcde) exists although (1, d) has type 4.
        first, second, third = query.relation.relations
        broken = ProjectText(Join((first, second, Select(Scan(FIELDS, (Var("t1b"), s2, None)), M(s2)))), query.text)
        self.assertTrue(evaluate(token_check(broken, symbolic(4)), "d.bc"))
        self.assertFalse(evaluate(token_check(query, symbolic(4)), "d.bc"))


class Substitution(unittest.TestCase):
    def test_every_occurrence_is_replaced(self):
        # x.a: the rest s1 occurred in the Match, the key and the text; none is left.
        query = relational(GRAMMAR, CHAIN, AFTER_X_DOT_A)
        rest = Unknown("s1", (), "rest")
        self.assertNotIn(rest, _symbols(query, set()))
        self.assertIn(M(Unknown("s1_full", (), "whole")), query.relation.relations[1].predicate.conditions)
        self.assertEqual(substitute(Concat((rest, Const("."), rest)), {rest: Const("b")}), Concat((Const("b"), Const("."), Const("b"))))

    def test_capture_is_avoided(self):
        s, r = Unknown("s", (), "whole"), Unknown("r", (), "whole")
        # The inner Any binds r, which the replacement mentions: the binder is renamed.
        inner = Any((r,), And((Eq(s, r), M(r))))
        r2 = Unknown("r@2", (), "whole")
        self.assertEqual(substitute(inner, {s: r}), Any((r2,), And((Eq(r, r2), M(r2)))))
        # An Any that rebinds s shadows it: unchanged.
        shadow = Any((s,), M(s))
        self.assertEqual(substitute(And((M(s), shadow)), {s: Const("a")}), And((M(Const("a")), shadow)))

    def test_identity_and_swap(self):
        s, r = Unknown("s", (), "whole"), Unknown("r", (), "whole")
        expr = And((M(s), Eq(s, r)))
        self.assertEqual(substitute(expr, {s: s}), expr)
        self.assertEqual(substitute(expr, {s: r, r: s}), And((M(r), Eq(r, s))))  # simultaneous

    def test_types_are_preserved(self):
        with self.assertRaisesRegex(IRError, "type mismatch"):
            substitute(Eq(t0, Const(1)), {t0: Const("a")})
        with self.assertRaisesRegex(IRError, "type mismatch"):
            substitute(M(s1), {s1: t0})


class Folding(unittest.TestCase):
    def test_empty_strings_and_concatenation(self):
        n = Unknown("n", (), "whole")
        rejects_empty, starts_a = {M(s1)}, {StartsWith(n, Const("a"))}
        self.assertEqual(_predicate(Eq(s1, Const("")), rejects_empty), Const(False))  # E1
        self.assertEqual(_predicate(Eq(After(n, Const("a")), Const("")), starts_a), Eq(n, Const("a")))  # A2
        self.assertEqual(_text(Concat((Const("a"), Const(""), Const("b"), s1)), set()), Concat((Const("ab"), s1)))  # C1
        self.assertEqual(_text(Concat((Const("xa"), After(n, Const("a")))), starts_a), Concat((Const("x"), n)))  # C2
        self.assertEqual(_text(Concat((Const("a"), After(n, Const("a")))), set()), Concat((Const("a"), After(n, Const("a")))))  # no fact
        self.assertEqual(_predicate(And((Eq(s1, Const("")), M(Concat((s1, c0))))), set()), And((Eq(s1, Const("")), M(c0))))  # E2


class Corrections(unittest.TestCase):
    def test_pushdown_keeps_the_remaining_predicates(self):
        s = Scan(FIELDS, (t0, s1, t1))
        r = Scan(FIELDS, (t1, s2, None))
        both = Eq(s1, s2)  # mentions columns of both members: stays above the Join
        self.assertEqual(select(Join((s, r)), And((M(s1), both))), Select(Join((Select(s, M(s1)), r)), both))

    def test_pruning_keeps_repeated_columns(self):
        t, name = Var("t"), Unknown("name", (), "whole")
        self.assertEqual(prune(Scan(FIELDS, (t, name, t)), set()), Scan(FIELDS, (t, None, t)))
        self.assertEqual(prune(Scan(FIELDS, (t, name, t)), {name}), Scan(FIELDS, (t, name, t)))


class Unsupported(unittest.TestCase):
    def test_shapes_raise(self):
        s = Unknown("s", (), "whole")
        cases = {
            "not range-restricted": Query((s,), s, M(s)),  # in no table key
            "composite key": Query((s,), s, HasKey(VARIABLES, Concat((s, Const("x"))))),
            "conflicting change of variables": Query((s,), s, And((HasKey(VARIABLES, s), HasKey(VARIABLES, Concat((Const("a"), s)))))),
            "Or inside": Query((s,), s, Or((HasKey(VARIABLES, s), M(s)))),
        }
        for message, query in cases.items():
            with self.subTest(message), self.assertRaisesRegex(LoweringError, message):
                lower_relational(query)


if __name__ == "__main__":
    unittest.main()
