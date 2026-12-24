"""Tests for equation simplification (equation_simplify.py) and the reference solver
(equation_solver.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_equation_solver
"""

import random
import unittest
from collections import deque
from dataclasses import replace

from .equation_simplify import simplify_branch, simplify_system
from .equation_solver import DOMAIN, EMPTY_TOKEN, FILTER, ROWS, plan_branch, solve
from .equations import FINISH, Apply, Branch, EnvRelation, EquationSystem, InDomain, Summary, Unsupported, completion_equations
from .expr_fragment import (
    BOOL, EXPR_GRAMMAR_WITHOUT_USIZE, GRAMMAR, NAME, TYPE, TYPES, UNIT, USIZE, E, T, Ts, prod, rule_ref, x,
)
from .source import (
    ENV_KIND, Atom, Cons, Constant, Equal, LexicalRule, LiteralText, Nil, RelationRef, RelationSignature, RelEnv,
    RuleSignature, Variable,
)
from .test_equations import LABEL, PLACE, routing_grammar

EXPR = EXPR_GRAMMAR_WITHOUT_USIZE
POINT, LINE, COLOR, SHADE = (Atom(TYPE, name) for name in ("point", "line", "color", "shade"))
# p: point; point.x: usize; point.next: point (a productive cycle);
# pick(bool) -> line and pick(color) -> shade; point.dist(point) -> bool, point.paint(color) -> shade.
# No expression has type color, so the rows returning shade are never usable.
ENV = RelEnv({BOOL, UNIT, USIZE, POINT, LINE, COLOR, SHADE}, {
    "Var": {("p", POINT)},
    "Field": {(POINT, "x", USIZE), (POINT, "next", POINT)},
    "Func": {(("pick",), (BOOL,), LINE), (("pick",), (COLOR,), SHADE)},
    "Method": {(POINT, "dist", (POINT,), BOOL), (POINT, "paint", (COLOR,), SHADE)},
})
ALL_TYPES = (BOOL, UNIT, USIZE, POINT, LINE, COLOR, SHADE)


def solved(grammar, env, simplify=False):
    system = completion_equations(grammar)
    return solve(simplify_system(system) if simplify else system, grammar, env)


def both(test, grammar, env):
    """The solution, after checking that simplification does not change it."""
    plain = solved(grammar, env)
    test.assertEqual(solved(grammar, env, simplify=True), plain)
    return plain


def with_env(*types):
    return {(ENV,) + t for t in types}


class Expressions(unittest.TestCase):
    def test_explicit_results(self):
        s = both(self, EXPR, ENV)
        # atom: p (point), true/false (bool), () (unit), pick(true) (line), and (p.x) (usize:
        # a parenthesized expression). Not shade: pick's shade row needs a color argument.
        self.assertEqual(s["CanFinish_atom"], with_env((BOOL,), (UNIT,), (POINT,), (LINE,), (USIZE,)))
        self.assertEqual(s["CanFinish_expr"], with_env((BOOL,), (UNIT,), (POINT,), (LINE,), (USIZE,)))
        self.assertEqual(s["CanFinish_literal"], with_env((BOOL,), (UNIT,)))
        # tail: epsilon for every type, point.x, point.next (cycle), point.dist(p); not paint.
        self.assertEqual(s["CanFinish_tail"], with_env(*((t, t) for t in ALL_TYPES),
                                                         (POINT, USIZE), (POINT, BOOL)))
        # Type lists: only the declared domain (suffixes of (bool), (color), (point)), and only
        # those whose elements are constructible.
        self.assertEqual(s["CanFinish_args"], with_env(((),), ((BOOL,),), ((POINT,),)))
        self.assertEqual(s["CanFinish_arg_tail"], with_env(((),), ((BOOL,),), ((POINT,),)))
        self.assertEqual(s["CanFinish_function_path"], {(("pick",),)})
        self.assertEqual(s["CanFinish_path_tail"], {(("pick",),), ((),)})

    def test_empty_completion_differs(self):
        s = both(self, EXPR, ENV)
        for rule in ("expr", "atom", "literal", "function_path"):
            self.assertEqual(s[f"CanFinishEmpty_{rule}"], set(), rule)
        self.assertEqual(s["CanFinishEmpty_tail"], with_env(*((t, t) for t in ALL_TYPES)))
        self.assertEqual(s["CanFinishEmpty_args"], with_env(((),)))
        self.assertEqual(s["CanFinishEmpty_arg_tail"], with_env(((),)))
        self.assertEqual(s["CanFinishEmpty_path_tail"], {((),)})

    def test_signature_rows_stay_correlated(self):
        # Mixing pick's rows would give pick(bool) -> shade; mixing paint's would give
        # point -> shade via a constructible argument. Neither appears.
        s = solved(EXPR, ENV)
        self.assertNotIn((ENV, SHADE), s["CanFinish_atom"])
        self.assertNotIn((ENV, POINT, SHADE), s["CanFinish_tail"])
        richer = RelEnv(ENV.atoms, {**ENV.relations, "Var": {("p", POINT), ("c", COLOR)}})
        s = solved(EXPR, richer)  # with a color variable, both shade rows become usable
        self.assertIn((richer, SHADE), s["CanFinish_atom"])
        self.assertIn((richer, POINT, SHADE), s["CanFinish_tail"])

    def test_list_domain_guard_restricts_constructed_lists(self):
        # Without the guard on the head [T | Ts], args would also contain lists outside the
        # declared domain, e.g. [usize] (usize is constructible, but no signature takes it).
        system = completion_equations(EXPR)
        args = system.equation("CanFinish_args")
        cons = args.branches[1]
        unguarded = replace(cons, atoms=tuple(a for a in cons.atoms if a != InDomain(TYPES, Cons(T, Ts))))
        changed = EquationSystem(tuple(replace(e, branches=(e.branches[0], unguarded)) if e is args else e
                                       for e in system.equations))
        self.assertIn((ENV, (USIZE,)), solve(changed, EXPR, ENV)["CanFinish_args"])
        self.assertNotIn((ENV, (USIZE,)), solve(system, EXPR, ENV)["CanFinish_args"])

    def test_multi_step_field_chain(self):
        a, b, c, d = (Atom(TYPE, n) for n in "abcd")
        env = RelEnv({BOOL, UNIT, a, b, c, d}, {"Var": {("v", a)},
                                               "Field": {(a, "f", b), (b, "g", c), (c, "h", d)}})
        s = both(self, EXPR, env)
        self.assertEqual({(u, t) for _, u, t in s["CanFinish_tail"] if u != t},
                         {(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)})
        self.assertEqual({t for _, t in s["CanFinish_expr"]}, {BOOL, UNIT, a, b, c, d})

    def test_lexical_rejection_of_domain_values(self):
        # A Name may be uppercase; a lexical rule for lowercase identifiers rejects "Q".
        lower = LexicalRule("lower", NAME, r"[a-z]+")
        variable_atom = prod("atom", (E, T), [rule_ref("lower", x)], [RelationRef("Var", (E, x, T))])
        grammar = replace(EXPR, lexical=EXPR.lexical + (lower,),
                          productions=tuple(variable_atom if p == EXPR.alternatives("atom")[0] else p
                                            for p in EXPR.productions))
        env = RelEnv({BOOL, UNIT, POINT, LINE}, {"Var": {("p", POINT), ("Q", LINE)}})
        s = both(self, grammar, env)
        self.assertEqual(s["CanFinish_atom"], {(env, BOOL), (env, UNIT), (env, POINT)})


class Cycles(unittest.TestCase):
    def grammar(self, *productions):
        signatures = (RuleSignature("loop", (ENV_KIND,)), RuleSignature("wrap", (ENV_KIND,)))
        return replace(EXPR, signatures=EXPR.signatures + signatures, productions=EXPR.productions + productions)

    def test_cycle_without_base_stays_empty(self):
        grammar = self.grammar(prod("loop", (E,), [rule_ref("loop", E)]),
                               prod("wrap", (E,), [LiteralText("("), rule_ref("wrap", E), LiteralText(")")]))
        s = both(self, grammar, ENV)
        for name in ("CanFinish_loop", "CanFinish_wrap", "CanFinishEmpty_loop", "CanFinishEmpty_wrap"):
            self.assertEqual(s[name], set(), name)

    def test_productive_cycle(self):
        grammar = self.grammar(prod("loop", (E,), [rule_ref("loop", E)]), prod("loop", (E,), [LiteralText("x")]),
                               prod("wrap", (E,), [LiteralText("("), rule_ref("wrap", E), LiteralText(")")]),
                               prod("wrap", (E,)))
        s = both(self, grammar, ENV)
        self.assertEqual((s["CanFinish_loop"], s["CanFinishEmpty_loop"]), ({(ENV,)}, set()))
        self.assertEqual((s["CanFinish_wrap"], s["CanFinishEmpty_wrap"]), ({(ENV,)}, {(ENV,)}))


class GraphReachability(unittest.TestCase):
    """Field-only Envs: tail is reflexive-transitive reachability over Field edges, and expr
    is reachability from the variables' types and the literal types."""

    def test_random_field_graphs(self):
        rng = random.Random(7)
        for trial in range(25):
            types = [Atom(TYPE, f"t{i}") for i in range(rng.randint(1, 6))]
            fields = {(rng.choice(types), f"f{k}", rng.choice(types)) for k in range(rng.randint(0, 9))}
            variables = {(f"v{k}", rng.choice(types)) for k in range(rng.randint(0, 3))}
            env = RelEnv(set(types) | {BOOL, UNIT}, {"Field": fields, "Var": variables})
            with self.subTest(trial=trial, fields=sorted((a.name, f, b.name) for a, f, b in fields)):
                s = both(self, EXPR, env)
                edges = {(a, b) for a, _, b in fields}
                reach = {u: _reachable(u, edges) for u in env.atoms}
                self.assertEqual(s["CanFinish_tail"], {(env, u, t) for u in env.atoms for t in reach[u]})
                starts = {t for _, t in variables} | {BOOL, UNIT}
                self.assertEqual(s["CanFinish_expr"], {(env, t) for u in starts for t in reach[u]})


def _reachable(start, edges):
    seen, queue = {start}, deque([start])
    while queue:
        u = queue.popleft()
        for a, b in edges:
            if a == u and b not in seen:
                seen.add(b)
                queue.append(b)
    return seen


class Routing(unittest.TestCase):
    a, b, c, d = (Atom(PLACE, n) for n in "abcd")

    def env(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        return RelEnv({a, b, c, d}, {
            "Road": {(a, "north", b), (b, "east", c), (c, "west", b)},
            "Named": {("alpha", a), ("bravo", b), ("charlie", c)},  # d has no name
            "Tour": {((a, b, c),), ((d,),)},
        })

    def test_explicit_results(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        env = self.env()
        s = both(self, routing_grammar(), env)
        pairs = {(a, a), (b, b), (c, c), (d, d), (a, b), (a, c), (b, c), (c, b)}
        self.assertEqual(s["CanFinish_walk"], {(env,) + p for p in pairs})
        self.assertEqual(s["CanFinish_stops"], {(env, ()), (env, (c,)), (env, (b, c)), (env, (a, b, c))})  # not (d,)
        self.assertEqual(s["CanFinishEmpty_walk"], {(env, p, p) for p in (a, b, c, d)})
        # label's regex accepts "", but the Label domain ([a-z]+) does not: no empty stop.
        self.assertEqual(routing_grammar().signature("label").capture(""), "")
        self.assertEqual(s["CanFinishEmpty_stops"], {(env, ())})

    def test_pure_filter_on_bound_arguments(self):
        # walk may use only roads whose label has at most four letters.
        grammar = routing_grammar()
        short = RelationSignature("Short", (ENV_KIND, LABEL), "pure", check=lambda label: len(label) <= 4)
        l_, A, B, C = Variable("l"), Variable("A"), Variable("B"), Variable("C")
        step = prod("walk", (E, A, B), [LiteralText("->"), rule_ref("label", l_), rule_ref("walk", E, C, B)],
                    [RelationRef("Road", (E, A, l_, C)), RelationRef("Short", (E, l_))])
        grammar = replace(grammar, relations=grammar.relations + (short,),
                          productions=(grammar.productions[0], step) + grammar.productions[2:])
        env = self.env()
        s = both(self, grammar, env)
        a, b, c, d = self.a, self.b, self.c, self.d
        self.assertEqual(s["CanFinish_walk"], {(env,) + p for p in {(a, a), (b, b), (c, c), (d, d), (b, c), (c, b)}})


class UnsupportedScope(unittest.TestCase):
    def test_full_fragment_reports_the_usize_capture(self):
        with self.assertRaisesRegex(Unsupported, "'USIZE' captures group 1; only whole-text captures"):
            solved(GRAMMAR, ENV)

    def test_lexical_search(self):
        # word(E) ::= identifier(x): x is constrained only by the lexical rule and the Name domain.
        grammar = replace(EXPR, signatures=EXPR.signatures + (RuleSignature("word", (ENV_KIND,)),),
                          productions=EXPR.productions + (prod("word", (E,), [rule_ref("identifier", x)]),))
        with self.assertRaisesRegex(Unsupported, r"CanFinish_word: no finite source binds \['x'\]"):
            solved(grammar, ENV)

    def test_pure_search(self):
        s = Variable("s")
        grammar = replace(GRAMMAR, signatures=GRAMMAR.signatures + (RuleSignature("big", (ENV_KIND,)),),
                          productions=EXPR.productions + (
                              prod("big", (E,), [LiteralText("big")], [RelationRef("ValidUsize", (E, s))], locals=["s"]),))
        with self.assertRaisesRegex(Unsupported, r"CanFinish_big: no finite source binds \['s'\]"):
            solved(grammar, ENV)

    def test_summary_parameter_without_finite_domain(self):
        grammar = replace(EXPR, signatures=EXPR.signatures + (RuleSignature("named", (NAME,)),),
                          productions=EXPR.productions + (prod("named", (x,), [rule_ref("identifier", x)]),))
        with self.assertRaisesRegex(Unsupported, "CanFinish_named: parameter kind .*Name.* has no finite domain"):
            solved(grammar, ENV)


class Planning(unittest.TestCase):
    def test_bind_before_filter(self):
        # Printed: Lexeme[identifier](x), Var(E, x, T), guards. Executed: Var rows bind E, x, T;
        # then the lexical and domain filters.
        branch = completion_equations(EXPR).equation("CanFinish_atom").branches[0]
        plan = plan_branch(branch, EXPR)
        self.assertEqual(plan[0], (ROWS, Apply(branch.atoms[1].relation, (E, x, T))))
        self.assertEqual({k for k, _ in plan[1:]}, {FILTER})

    def test_list_head_bound_from_its_finite_domain(self):
        branch = completion_equations(EXPR).equation("CanFinish_function_path").branches[0]
        kinds = [k for k, _ in plan_branch(branch, EXPR)]
        self.assertIn(DOMAIN, kinds)  # x comes from enumerating PATH values matched to [x | xs]

    def test_empty_lexeme_binds_its_single_capture(self):
        branch = completion_equations(routing_grammar()).equation("CanFinishEmpty_stops").branches[1]
        self.assertEqual(plan_branch(branch, routing_grammar())[0][0], EMPTY_TOKEN)


class Simplification(unittest.TestCase):
    def test_duplicate_branches_removed(self):
        system = completion_equations(EXPR)
        self.assertEqual(len(system.equation("CanFinish_arg_tail").branches), 3)
        self.assertEqual(len(simplify_system(system).equation("CanFinish_arg_tail").branches), 2)
        self.assertEqual(len(simplify_system(system).equation("CanFinish_literal").branches), 2)  # true, false merged

    def test_heads_and_guards_preserved(self):
        system = completion_equations(GRAMMAR)
        for before, after in zip(system.equations, simplify_system(system).equations):
            for b in after.branches:
                with self.subTest(after.summary.name):
                    self.assertIn(b.head, [x.head for x in before.branches])
                    guarded = {a.term for a in b.atoms if isinstance(a, InDomain)}
                    self.assertLessEqual(set(b.head), guarded)

    def test_true_and_false_equalities(self):
        guard = InDomain(TYPE, T)
        self.assertEqual(simplify_branch(Branch((T,), (Equal(T, T), guard), ())).atoms, (guard,))
        self.assertIsNone(simplify_branch(Branch((T,), (Equal(Constant(BOOL, TYPE), Constant(UNIT, TYPE)), guard), ())))
        self.assertIsNone(simplify_branch(Branch((Ts,), (Equal(Cons(T, Ts), Nil(TYPES)),), ("T",))))
        self.assertEqual(simplify_branch(Branch((), (Equal(Nil(TYPES), Constant((), TYPES)),), ())).atoms, ())

    def test_list_equalities_split(self):
        branch = Branch((T, Ts), (Equal(Cons(T, Ts), Constant((BOOL, UNIT), TYPES)),), ())
        self.assertEqual(simplify_branch(branch).atoms,
                         (Equal(T, Constant(BOOL, TYPE)), Equal(Ts, Constant((UNIT,), TYPES))))

    def test_local_substitution_keeps_head_and_guards(self):
        # atom(E,T) ::= identifier(x) where Var(E,x,W), W = T  (W local)
        W = Variable("W")
        atoms = (Apply(Summary(FINISH, "id"), (x,)), Apply(EnvRelation("Var"), (E, x, W)), Equal(W, T),
                 InDomain(TYPE, T), InDomain(TYPE, W))
        result = simplify_branch(Branch((E, T), atoms, ("W", "x")))
        self.assertEqual(result.head, (E, T))
        self.assertEqual(result.atoms, (Apply(Summary(FINISH, "id"), (x,)), Apply(EnvRelation("Var"), (E, x, T)),
                                        InDomain(TYPE, T)))
        self.assertEqual(result.projected, ("x",))

    def test_head_variables_are_not_substituted(self):
        branch = completion_equations(EXPR).equation("CanFinish_tail").branches[0]  # U = T, both in the head
        self.assertEqual(simplify_branch(branch), branch)

    def test_unsimplified_system_is_unchanged(self):
        system = completion_equations(EXPR)
        before = list(system.equations)
        simplify_system(system)
        self.assertEqual(list(system.equations), before)


if __name__ == "__main__":
    unittest.main()
