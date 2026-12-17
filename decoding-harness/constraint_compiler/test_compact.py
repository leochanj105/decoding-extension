"""Tests for completion queries (compact.py): lowering safety, the query before and after
optimization, and equivalence with the next-token baseline (enumerate_token's Or).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_compact
"""

import itertools
import re
import unittest

from .compact import LoweringError, completion_query, hoist, lower, optimize, token_condition
from .evaluate import EvalError
from .field_chain import GRAMMAR
from .grammar import Child, Lexical, Literal
from .ir import TEXT_ONLY, And, Any, Concat, Const, Env, Eq, HasKey, Keys, LetIn, Lookup, Match, NonEmpty, Or, Query, Ref, Require, Residual, Row, RuleSemantics, TokenChar, Tuple, Unknown, Var
from .next_token import Frame, ParseState, enumerate_token, successors
from .summary import SummaryCompiler
from .test_enter import FIELDS, IDENTIFIER, VARIABLES
from .test_next_token import AFTER_X_DOT, CHAIN

# variables: x -> 1; fields: (1, a) (1, ab) (1, abc) (1, abcde) (1, Q) -> 2; (1, d) -> 4;
# (2, bcde) -> 3; type 4 has no fields. Legal chains: x.{a, ab, abc, abcde}.bcde ("Q" fails
# the identifier regex; "d" has type 4, which has no fields).
ENV = Env(
    types={},
    variables={"x": 1},
    fields={(1, "a"): 2, (1, "ab"): 2, (1, "abc"): 2, (1, "abcde"): 2, (1, "Q"): 2, (1, "d"): 4, (2, "bcde"): 3},
)
s1 = Unknown("s1", ("f1", "n"), "rest")  # f1's name (nothing scanned yet: its whole text)
s2 = Unknown("s2", ("f2", "n"), "whole")  # f2's name
t0, t1 = Var("t0"), Var("t1")


# Test-only evaluation by finite enumeration (not a solver). Domains, from the Env:
#   a whole Unknown: the string key components; a rest Unknown: their suffixes, including "";
#   a Var: the non-string key components and the table values.
# Sufficient for a Query when each of its string variables occurs in the key of a must-hold
# HasKey/Row (reached through And/Any only), alone if whole or as a Concat's tail if rest, and
# each Var occurs in such an atom: a satisfying value is then a key component, a suffix of
# one, or a table value. _check_finite raises otherwise. For the baseline Or the same domains
# suffice: its Any binders occur the same way in the inherited requirements, except a scan's
# lexical-only Any(s, Match([a-z]+, p ++ s)), which holds iff it holds with s = "".


def _domains(env):
    components = [c for table in (env.variables, env.fields) for key in table for c in (key if isinstance(key, tuple) else (key,))]
    whole = {c for c in components if isinstance(c, str)}
    values = {c for c in components if not isinstance(c, str)} | set(env.variables.values()) | set(env.fields.values()) | set(env.types)
    return {"whole": sorted(whole), "rest": sorted({w[i:] for w in whole for i in range(len(w) + 1)}), "var": sorted(values)}


def _domain(binder, domains):
    return domains["var"] if isinstance(binder, Var) else domains[binder.part]


def _eval(expr, env, scope, token, domains):
    def ev(e, s=scope):
        return _eval(e, env, s, token, domains)

    if isinstance(expr, Const):
        return expr.value
    if isinstance(expr, Ref):
        return getattr(env, expr.attr) if expr.name == "env" else scope[expr.name]
    if isinstance(expr, (Unknown, Var)):
        return scope[expr.name]
    if isinstance(expr, TokenChar):
        return token[expr.index]
    if isinstance(expr, Concat):
        return "".join(ev(p) for p in expr.parts)
    if isinstance(expr, Tuple):
        return tuple(ev(i) for i in expr.items)
    if isinstance(expr, Match):
        return re.fullmatch(expr.pattern, ev(expr.text)) is not None
    if isinstance(expr, Eq):
        return ev(expr.left) == ev(expr.right)
    if isinstance(expr, HasKey):
        return ev(expr.key) in ev(expr.table)
    if isinstance(expr, Lookup):
        table, key = ev(expr.table), ev(expr.key)
        if key not in table:
            raise EvalError(f"missing key {key!r}")
        return table[key]
    if isinstance(expr, Row):
        table, key = ev(expr.table), ev(expr.key)
        return key in table and table[key] == ev(expr.value)
    if isinstance(expr, LetIn):
        return ev(expr.body, {**scope, expr.name: ev(expr.value)})
    if isinstance(expr, And):
        return all(ev(c) for c in expr.conditions)
    if isinstance(expr, Or):
        return any(ev(c) for c in expr.conditions)
    if isinstance(expr, Any):
        choices = itertools.product(*(_domain(b, domains) for b in expr.bound))
        return any(ev(expr.condition, {**scope, **{b.name: v for b, v in zip(expr.bound, values)}}) for values in choices)
    raise AssertionError(f"not evaluated by the test helper: {expr!r}")


def _check_finite(query):
    covered = set()

    def visit(expr):
        if isinstance(expr, (And, Any)):
            for c in expr.conditions if isinstance(expr, And) else (expr.condition,):
                visit(c)
        elif isinstance(expr, (HasKey, Row)):
            items = expr.key.items if isinstance(expr.key, Tuple) else (expr.key,)
            for item in items + ((expr.value,) if isinstance(expr, Row) else ()):
                if isinstance(item, Var) or (isinstance(item, Unknown) and item.part == "whole"):
                    covered.add(item)
                elif isinstance(item, Unknown) or (isinstance(item, Concat) and isinstance(item.parts[-1], Unknown) and item.parts[-1].part == "rest"):
                    covered.add(item if isinstance(item, Unknown) else item.parts[-1])

    def binders(expr, found):
        if isinstance(expr, Any):
            found.update(expr.bound)
            binders(expr.condition, found)
        elif isinstance(expr, (And, Or)):
            for c in expr.conditions:
                binders(c, found)
        return found

    visit(query.condition)
    missing = (set(query.outputs) | binders(query.condition, set())) - covered
    if missing:
        raise AssertionError(f"finite domains not shown sufficient for {sorted(map(repr, missing))}")


def strings(query, env=ENV):
    """The query's set of completion strings, by finite enumeration."""
    _check_finite(query)
    domains = _domains(env)
    result = set()
    for values in itertools.product(*(_domain(u, domains) for u in query.outputs)):
        scope = {u.name: v for u, v in zip(query.outputs, values)}
        if _eval(query.condition, env, scope, "", domains):
            result.add(_eval(query.text, env, scope, "", domains))
    return result


def allowed(query, token, env=ENV):
    """NonEmpty(Residual(query, token)): some completion string is token ++ suffix."""
    check = token_condition(query, token)
    assert check == NonEmpty(Residual(query, Const(token)))
    return bool({s[len(token):] for s in strings(check.items.query, env) if s.startswith(token)})


def baseline(state, token, grammar=GRAMMAR, summaries=CHAIN, env=ENV):
    """The next-token Or for len(token) characters, with TokenChar(i) = token[i]."""
    _, combined = enumerate_token(grammar, summaries, state, length=len(token))
    return _eval(combined, env, {}, token, _domains(env))


def walk(state, kinds, char, grammar=GRAMMAR, summaries=CHAIN):
    """The state after the first edge of each kind in turn; scans read `char`."""
    for kind in kinds:
        state = next(e for e in successors(grammar, summaries, state, Const(char)) if e.kind == kind).next_state
    return state


AFTER_X_DOT_A = walk(AFTER_X_DOT, ("enter", "enter", "scan"), "a")  # inside f1's name, "a" scanned


class Lowering(unittest.TestCase):
    def test_guarded_lookup_becomes_row_and_shadowing_is_resolved(self):
        guarded = And((HasKey(VARIABLES, Const("x")), LetIn("t", Lookup(VARIABLES, Const("x")), Eq(Ref("t"), Const(1)))))
        t = Var("t")
        self.assertEqual(lower(guarded, ()), And((HasKey(VARIABLES, Const("x")), Any((t,), And((Row(VARIABLES, Const("x"), t), Eq(t, Const(1))))))))
        # The guard mentions the outer t; the last lookup reads the inner t (shadowing), which
        # nothing guards. Expected: rejected, not converted.
        first = Tuple((Ref("t"), Const("a")))
        shadowed = And((
            HasKey(VARIABLES, Const("x")),
            LetIn("t", Lookup(VARIABLES, Const("x")), And((
                HasKey(FIELDS, first),
                LetIn("t", Lookup(FIELDS, first), LetIn("u", Lookup(FIELDS, first), Const(True))),
            ))),
        ))
        with self.assertRaisesRegex(LoweringError, r"unguarded lookup.*t@2"):
            lower(shadowed, ())

    def test_unsafe_lookups_are_rejected(self):
        lookup = LetIn("t", Lookup(VARIABLES, Const("x")), Const(True))
        guard = HasKey(VARIABLES, Const("x"))
        for unsafe in (lookup, Or((guard, lookup)), And((Or((guard, Const(False))), lookup)), And((lookup, guard))):
            with self.subTest(unsafe=unsafe), self.assertRaisesRegex(LoweringError, "unguarded lookup"):
                lower(unsafe, ())

    def test_unsupported_conversions_are_rejected(self):
        guard = HasKey(VARIABLES, Const("x"))
        cases = {
            "Lookup": Eq(Lookup(VARIABLES, Const("x")), Const(1)),  # a Lookup outside a LetIn
            "TokenChar": Match(IDENTIFIER, TokenChar(0)),  # a query must not depend on the token
            "NonEmpty": NonEmpty(Keys(VARIABLES)),
            "not a text": And((guard, LetIn("t", Lookup(VARIABLES, Const("x")), Match(IDENTIFIER, Ref("t"))))),  # a Var as text
            "not an Env table": HasKey(Ref("t"), Const("x")),
            "neither an output": Match(IDENTIFIER, s1),  # a free Unknown that is not an output
            "bad pattern": Match("[", s1),
        }
        for message, expr in cases.items():
            with self.subTest(message), self.assertRaisesRegex(LoweringError, message):
                lower(expr, (s1,) if message == "bad pattern" else ())
        # An inherited binder is hoisted only when one Any, reached through And/Any, binds it.
        for condition in (Or((Any((s2,), Match(IDENTIFIER, s2)),)), And((Any((s2,), Const(True)), Any((s2,), Const(True))))):
            with self.subTest(condition=condition), self.assertRaisesRegex(LoweringError, "not bound exactly once"):
                hoist(condition, s2, (s1,))


class FieldChainAfterXDot(unittest.TestCase):
    def test_query_before_and_after_optimization(self):
        query = completion_query(GRAMMAR, CHAIN, AFTER_X_DOT)
        text = Concat((s1, Const("."), s2))
        first_key = Tuple((t0, s1))
        lowered = And((
            And((Match(IDENTIFIER, s1), Match(IDENTIFIER, s2))),
            And((
                HasKey(VARIABLES, Const("x")),
                Any((t0,), And((Row(VARIABLES, Const("x"), t0), And((
                    HasKey(FIELDS, first_key),
                    Any((t1,), And((Row(FIELDS, first_key, t1), HasKey(FIELDS, Tuple((t1, s2)))))),
                ))))),
            )),
        ))
        self.assertEqual(query, Query((s1, s2), text, lowered))
        compact = Any((t0, t1), And((
            Match(IDENTIFIER, s1), Match(IDENTIFIER, s2),
            Row(VARIABLES, Const("x"), t0), Row(FIELDS, first_key, t1), HasKey(FIELDS, Tuple((t1, s2))),
        )))
        self.assertEqual(optimize(query), Query((s1, s2), text, compact))  # outputs and text unchanged

    def test_completion_strings_and_residuals_match_the_baseline(self):
        query = completion_query(GRAMMAR, CHAIN, AFTER_X_DOT)
        expected = {"a.bcde", "ab.bcde", "abc.bcde", "abcde.bcde"}
        self.assertEqual(strings(query), expected)
        self.assertEqual(strings(optimize(query)), expected)
        tokens = {"abcd": True, "abc.": True, "ab.b": True, "a.bc": True, "a": True,
                  "ab.z": False, "d.bc": False, "Q.bc": False, "d": False}
        for token, answer in tokens.items():
            with self.subTest(token=token):
                self.assertEqual((allowed(optimize(query), token), baseline(AFTER_X_DOT, token)), (answer, answer))

    def test_independent_names_are_not_merged(self):
        # The two rows' keys differ only in s1 versus s2: no rewrite may equate them.
        t2 = Var("t2")
        rows = Any((t0, t1, t2), And((Row(VARIABLES, Const("x"), t0), Row(FIELDS, Tuple((t0, s1)), t1), Row(FIELDS, Tuple((t0, s2)), t2))))
        query = Query((s1, s2), Concat((s1, Const("."), s2)), rows)
        self.assertEqual(optimize(query), query)
        self.assertEqual(strings(query), {f"{a}.{b}" for a in ("a", "ab", "abc", "abcde", "Q", "d") for b in ("a", "ab", "abc", "abcde", "Q", "d")})

    def test_shared_type_witness_is_kept(self):
        query = optimize(completion_query(GRAMMAR, CHAIN, AFTER_X_DOT))
        atoms = query.condition.condition.conditions
        self.assertIn(Row(FIELDS, Tuple((t0, s1)), t1), atoms)
        self.assertIn(HasKey(FIELDS, Tuple((t1, s2))), atoms)
        # A mutant with the witness split in two scopes accepts d.bcde: (1, d) has type 4,
        # but (2, bcde) exists. The string comparison detects it.
        t1b = Var("t1b")
        split = Any((t0,), And((
            *atoms[:3],
            Any((t1,), Row(FIELDS, Tuple((t0, s1)), t1)),
            Any((t1b,), HasKey(FIELDS, Tuple((t1b, s2)))),
        )))
        self.assertIn("d.bcde", strings(Query(query.outputs, query.text, split)) - strings(query))

    def test_identifier_regex_checks_are_kept(self):
        query = optimize(completion_query(GRAMMAR, CHAIN, AFTER_X_DOT))
        atoms = query.condition.condition.conditions
        self.assertEqual(atoms[:2], (Match(IDENTIFIER, s1), Match(IDENTIFIER, s2)))
        # A mutant without the first field's regex accepts Q.bcde, and with it the token "Q.bc".
        mutant = Query(query.outputs, query.text, Any(query.condition.bound, And(atoms[1:])))
        self.assertEqual(strings(mutant) - strings(query), {"Q.bcde"})
        self.assertEqual((allowed(mutant, "Q.bc"), allowed(query, "Q.bc")), (True, False))


class PartialName(unittest.TestCase):
    def test_inside_the_first_field(self):
        # "x.a": f1's name has "a" scanned. The completion is its rest, ".", then f2's name,
        # which is the binder of chain's requirement on f1 (the same object, hoisted).
        query = optimize(completion_query(GRAMMAR, CHAIN, AFTER_X_DOT_A))
        rest = Unknown("s1", (), "rest")
        second = AFTER_X_DOT_A.stack[1].inherited.later[0]
        self.assertEqual(query.text, Concat((rest, Const("."), s2)))
        self.assertIs(query.text.parts[2], second)
        self.assertEqual(query.outputs, (rest, s2))
        self.assertEqual(strings(query), {".bcde", "b.bcde", "bc.bcde", "bcde.bcde"})  # rest = "", b, bc, bcde
        tokens = {"b.bc": True, "bcde": True, ".bcd": True, "c": False, ".z": False}
        for token, answer in tokens.items():
            with self.subTest(token=token):
                self.assertEqual((allowed(query, token), baseline(AFTER_X_DOT_A, token)), (answer, answer))


# root ::= w:wrapped;  wrapped ::= "(" n:identifier ")" (n must be a variable);  identifier ::= [a-z]+
WRAPPED_GRAMMAR = {
    "root": (Child("w", "wrapped"),),
    "wrapped": (Literal("("), Child("n", "identifier"), Literal(")")),
    "identifier": Lexical(IDENTIFIER),
}
WRAPPED = SummaryCompiler(WRAPPED_GRAMMAR, {
    "root": RuleSemantics(completion=()),
    "wrapped": RuleSemantics(completion=(Require(HasKey(VARIABLES, Ref("n", "text"))),)),
    "identifier": TEXT_ONLY,
})
BEFORE_WRAPPED = ParseState((Frame("root", "", None, {}),))
AFTER_OPEN = walk(BEFORE_WRAPPED, ("enter", "scan"), "(", WRAPPED_GRAMMAR, WRAPPED)  # wrapped at n, "(" scanned


class ChildBoundaries(unittest.TestCase):
    """Each unconsumed literal appears once: the child's own ")" is not repeated by its parent,
    and the "(" not yet scanned is kept."""

    def test_remaining_text(self):
        cases = [
            (BEFORE_WRAPPED, Concat((Const("("), Unknown("s1", ("w", "n"), "rest"), Const(")")))),
            (AFTER_OPEN, Concat((Unknown("s1", ("n",), "rest"), Const(")")))),
        ]
        for state, text in cases:
            with self.subTest(text=text):
                self.assertEqual(completion_query(WRAPPED_GRAMMAR, WRAPPED, state).text, text)

    def test_tokens_match_the_baseline(self):
        # The only variable is x, so the only completion from the start is "(x)". "(x)" and
        # "x)" cross the identifier's boundaries; "(x)a" goes past the end of the root.
        cases = [
            (BEFORE_WRAPPED, {"(x)": True, "(x": True, "(": True, "(a)": False, "x": False, "(x))": False, "(x)a": False}),
            (AFTER_OPEN, {"x)": True, "x": True, "a)": False, ")": False, "x))": False}),
        ]
        for state, tokens in cases:
            query = optimize(completion_query(WRAPPED_GRAMMAR, WRAPPED, state))
            for token, answer in tokens.items():
                with self.subTest(text=query.text, token=token):
                    self.assertEqual((allowed(query, token), baseline(state, token, WRAPPED_GRAMMAR, WRAPPED)), (answer, answer))


if __name__ == "__main__":
    unittest.main()
