"""Tests for the symbolic equation-to-plan transformation (equation_plan.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_equation_plan
"""

import random
import unittest
from dataclasses import replace

from .equation_plan import Fixpoint, Reachability, execute_plan, format_plan, plan_equations
from .equation_simplify import simplify_system
from .equation_solver import solve
from .equations import InDomain, completion_equations
from .expr_fragment import (
    BOOL, IDENTIFIER_PATTERN, LEXICAL, NAME, RELATIONS, RESERVED, TYPE, TYPES, E, T, Ts, U, V, f, prod, rule_ref, x,
)
from .source import (
    ENV_KIND, Atom, Cons, Constant, EnvAtoms, Equal, Grammar, LexicalRule, LiteralText, Nil, RelationRef,
    RelationSignature, RelEnv, RuleSignature, Strings, Suffixes, TheEnv, ValueKind, Variable,
)
from .test_equation_solver import ENV as EXPR_ENV, EXPR
from .test_equations import routing_grammar

IDENTIFIER = LEXICAL[0]
VAR, FIELD, _, METHOD, _ = RELATIONS
m = Variable("m")


def field_grammar(*extra, method=False):
    """expr(E,T) ::= identifier(x) chain(E,U,T) where Var(E,x,U)
    chain(E,U,T) ::= epsilon where U = T  |  "." identifier(f) chain(E,V,T) where Field(E,U,f,V)
    with method=True also
    chain(E,U,T) ::= "." identifier(m) "(" margs(E,Ts) ")" chain(E,V,T) where Method(E,U,m,Ts,V)
    margs(E,[]) ::= epsilon  |  margs(E,[T]) ::= identifier(x) where Var(E,x,T)"""
    signatures = [RuleSignature("expr", (ENV_KIND, TYPE)), RuleSignature("chain", (ENV_KIND, TYPE, TYPE))]
    productions = [
        prod("expr", (E, T), [rule_ref("identifier", x), rule_ref("chain", E, U, T)], [RelationRef("Var", (E, x, U))]),
        prod("chain", (E, U, T), [], [Equal(U, T)]),
        prod("chain", (E, U, T), [LiteralText("."), rule_ref("identifier", f), rule_ref("chain", E, V, T)],
             [RelationRef("Field", (E, U, f, V))]),
    ]
    relations, domains = [VAR, FIELD], {ENV_KIND: TheEnv(), TYPE: EnvAtoms(), NAME: Strings(IDENTIFIER_PATTERN, RESERVED)}
    if method:
        signatures.append(RuleSignature("margs", (ENV_KIND, TYPES)))
        productions += [
            prod("chain", (E, U, T), [LiteralText("."), rule_ref("identifier", m), LiteralText("("),
                                      rule_ref("margs", E, Ts), LiteralText(")"), rule_ref("chain", E, V, T)],
                 [RelationRef("Method", (E, U, m, Ts, V))]),
            prod("margs", (E, Nil(TYPES))),
            prod("margs", (E, Cons(T, Nil(TYPES))), [rule_ref("identifier", x)], [RelationRef("Var", (E, x, T))]),
        ]
        relations.append(METHOD)
        domains[TYPES] = Suffixes((("Method", 3),))
    return Grammar(tuple(signatures), (IDENTIFIER,), tuple(productions) + extra, tuple(relations), domains)


def node(plan, name):
    for n in plan.nodes:
        if isinstance(n, Reachability) and n.name == name:
            return n
        if isinstance(n, Fixpoint) and name in [e.summary.name for e in n.equations]:
            return n
    raise KeyError(name)


def reason(plan, name):
    return dict(node(plan, name).reasons)[name]


class Agreement:
    """Mixin: the plan's execution equals the reference solver, simplified or not."""

    def agree(self, grammar, env):
        system = completion_equations(grammar)
        expected = solve(system, grammar, env)
        for s in (system, simplify_system(system)):
            self.assertEqual(execute_plan(plan_equations(s, grammar), grammar, env), expected)
        return expected


def types(*names):
    return [Atom(TYPE, n) for n in names]


class FieldChains(Agreement, unittest.TestCase):
    def test_plan(self):
        plan = plan_equations(completion_equations(field_grammar()), field_grammar())
        self.assertEqual(format_plan(plan), """\
Reachability CanFinish_chain  (U -> T over Type; context: E)
    CanFinish_chain(E, U, T) holds iff T is reachable from U by these edges:
    Edge Project[E, U, V](
            Lexeme[identifier](f)
            Join Field(E, U, f, V)
            Join InDomain[Env](E)
            Join InDomain[Type](U)
            Join InDomain[Name](f)
            Join InDomain[Type](V))

Fixpoint {CanFinish_expr}
    not rewritten: CanFinish_expr: not recursive

Fixpoint {CanFinishEmpty_expr}
    not rewritten: CanFinishEmpty_expr: not recursive

Fixpoint {CanFinishEmpty_chain}
    not rewritten: CanFinishEmpty_chain: not recursive
""")
        chain = node(plan, "CanFinish_chain")
        self.assertEqual((chain.context_positions, chain.source_position, chain.target_position), ((0,), 1, 2))

    def test_random_graphs_agree(self):
        rng = random.Random(11)
        for trial in range(25):
            ts = types(*(f"t{i}" for i in range(rng.randint(1, 6))))
            fields = {(rng.choice(ts), f"f{k}", rng.choice(ts)) for k in range(rng.randint(0, 9))}
            env = RelEnv(set(ts), {"Field": fields, "Var": {(f"v{k}", rng.choice(ts)) for k in range(rng.randint(0, 3))}})
            with self.subTest(trial=trial):
                self.agree(field_grammar(), env)

    def test_isolated_vertices_cycles_and_no_edges(self):
        a, b, c, d = types("a", "b", "c", "d")
        cases = {
            "isolated and cycle": {(a, "f", b), (b, "g", c), (c, "h", b)},  # d isolated; b <-> c
            "self loop": {(a, "me", a)},
            "no edges": set(),
        }
        for label, fields in cases.items():
            with self.subTest(label):
                env = RelEnv({a, b, c, d}, {"Field": fields, "Var": {("v", a)}})
                s = self.agree(field_grammar(), env)
                if label == "no edges":
                    self.assertEqual(s["CanFinish_chain"], {(env, t, t) for t in (a, b, c, d)})
                if label == "isolated and cycle":
                    self.assertIn((env, c, b), s["CanFinish_chain"])
                    self.assertEqual({(u, t) for _, u, t in s["CanFinish_chain"] if d in (u, t)}, {(d, d)})

    def test_multiple_edge_branches_keep_correlations(self):
        # Field edges and method edges are unioned; a method edge needs its argument list.
        grammar = field_grammar(method=True)
        plan = plan_equations(completion_equations(grammar), grammar)
        chain = node(plan, "CanFinish_chain")
        self.assertIsInstance(chain, Reachability)
        self.assertEqual(len(chain.edges), 2)
        self.assertIsInstance(node(plan, "CanFinish_margs"), Fixpoint)  # a separate, earlier node
        names = [n.name if isinstance(n, Reachability) else n.equations[0].summary.name for n in plan.nodes]
        self.assertLess(names.index("CanFinish_margs"), names.index("CanFinish_chain"))
        p, q, r = types("p", "q", "r")
        env = RelEnv({p, q, r}, {"Var": {("v", p)}, "Field": set(),
                                 "Method": {(p, "go", (p,), q), (p, "stop", (r,), r)}})  # no r value exists
        s = self.agree(grammar, env)
        self.assertIn((env, p, q), s["CanFinish_chain"])
        self.assertNotIn((env, p, r), s["CanFinish_chain"])


class Routing(Agreement, unittest.TestCase):
    def test_walk_is_reachability_and_stops_is_not(self):
        grammar = routing_grammar()
        plan = plan_equations(completion_equations(grammar), grammar)
        self.assertIsInstance(node(plan, "CanFinish_walk"), Reachability)
        self.assertIn("head (E, [P | Ps]) is not distinct plain variables", reason(plan, "CanFinish_stops"))
        a, b, c, d = (Atom(ValueKind("Place"), n) for n in "abcd")
        for roads in ({(a, "north", b), (b, "east", c), (c, "west", b)}, set()):
            env = RelEnv({a, b, c, d}, {"Road": roads, "Named": {("alpha", a)}, "Tour": {((a, b),)}})
            with self.subTest(roads=len(roads)):
                self.agree(grammar, env)


class Renaming(Agreement, unittest.TestCase):
    """Different rule, relation, kind and variable names; endpoints and two context
    parameters in a different parameter order; identity by a repeated head variable."""

    NODE, MODE = ValueKind("Node"), ValueKind("Mode")

    def grammar(self):
        NODE, MODE = self.NODE, self.MODE
        dst, w, mode, src, nxt, tag = (Variable(v) for v in ("Dst", "W", "M", "Src", "Nxt", "tag"))
        return Grammar(
            signatures=(RuleSignature("go", (NODE, ENV_KIND, MODE, NODE)),),
            lexical=(LexicalRule("word", NAME, r"[a-z]+"),),
            productions=(
                prod("go", (dst, w, mode, dst)),  # identity as a repeated variable
                prod("go", (dst, w, mode, src), [LiteralText("~"), rule_ref("word", tag), rule_ref("go", dst, w, mode, nxt)],
                     [RelationRef("Link", (w, mode, src, tag, nxt))]),
            ),
            relations=(RelationSignature("Link", (ENV_KIND, MODE, NODE, NAME, NODE), "env"),),
            domains={ENV_KIND: TheEnv(), NODE: EnvAtoms(), MODE: EnvAtoms(), NAME: Strings(r"[a-z]+")},
        )

    def test_recognized_with_positions(self):
        grammar = self.grammar()
        plan = plan_equations(completion_equations(grammar), grammar)
        go = node(plan, "CanFinish_go")
        self.assertIsInstance(go, Reachability)
        self.assertEqual((go.context_positions, go.source_position, go.target_position), ((1, 2), 3, 0))
        n1, n2, n3 = (Atom(self.NODE, n) for n in ("n1", "n2", "n3"))
        car, walk = Atom(self.MODE, "car"), Atom(self.MODE, "walk")
        env = RelEnv({n1, n2, n3, car, walk}, {"Link": {(car, n1, "road", n2), (walk, n2, "path", n3)}})
        s = self.agree(grammar, env)
        self.assertIn((n2, env, car, n1), s["CanFinish_go"])  # n1 -> n2 by car
        self.assertNotIn((n3, env, car, n1), s["CanFinish_go"])  # n2 -> n3 only on foot


class Rejections(Agreement, unittest.TestCase):
    def plan(self, grammar):
        return plan_equations(completion_equations(grammar), grammar)

    def env(self):
        a, b = types("a", "b")
        return RelEnv({a, b, BOOL}, {"Field": {(a, "f", b), (b, "g", a)}, "Var": {("v", a)}})

    def without_field_step(self, *extra):
        g = field_grammar()
        return replace(g, productions=g.productions[:2] + extra)

    def test_target_dependent_guard(self):
        step = prod("chain", (E, U, T), [LiteralText("."), rule_ref("identifier", f), rule_ref("chain", E, V, T)],
                    [RelationRef("Field", (E, U, f, V)), Equal(T, Constant(BOOL, TYPE))])
        grammar = self.without_field_step(step)
        plan = self.plan(grammar)
        self.assertIsInstance(node(plan, "CanFinish_chain"), Fixpoint)
        self.assertIn("depends on the target endpoint T", reason(plan, "CanFinish_chain"))
        self.agree(grammar, self.env())

    def test_nonlinear_recursion(self):
        # chain(E,U,T) ::= chain(E,U,V) ":" chain(E,V,T)  (transitive closure by two references)
        W = Variable("W")
        twice = prod("chain", (E, U, T), [rule_ref("chain", E, U, W), LiteralText(":"), rule_ref("chain", E, W, T)])
        step = field_grammar().productions[2]
        grammar = self.without_field_step(step, twice)
        plan = self.plan(grammar)
        self.assertIn("2 recursive references (nonlinear recursion)", reason(plan, "CanFinish_chain"))
        self.agree(grammar, self.env())

    def test_edge_depending_on_the_same_scc(self):
        # chain's step uses link, and link refers back to chain: one SCC {chain, link}.
        link_sig = RuleSignature("link", (ENV_KIND, TYPE, TYPE))
        grammar = field_grammar()
        step = prod("chain", (E, U, T), [rule_ref("link", E, U, V), rule_ref("chain", E, V, T)])
        links = (prod("link", (E, U, V), [LiteralText("."), rule_ref("identifier", f)], [RelationRef("Field", (E, U, f, V))]),
                 prod("link", (E, U, V), [LiteralText("["), rule_ref("chain", E, U, V), LiteralText("]")]))
        grammar = replace(grammar, signatures=grammar.signatures + (link_sig,),
                          productions=grammar.productions[:2] + (step,) + links)
        plan = self.plan(grammar)
        block = node(plan, "CanFinish_chain")
        self.assertIsInstance(block, Fixpoint)
        self.assertEqual({e.summary.name for e in block.equations}, {"CanFinish_chain", "CanFinish_link"})
        self.assertIn("references CanFinish_link, which is in the same recursive SCC", reason(plan, "CanFinish_chain"))
        self.agree(grammar, self.env())

    def test_mixed_branches_are_not_partially_rewritten(self):
        # A valid field step plus a target-dependent step: the whole equation stays a Fixpoint.
        bad = prod("chain", (E, U, T), [LiteralText("!"), rule_ref("chain", E, V, T)],
                   [RelationRef("Field", (E, U, Constant("g", NAME), V)), Equal(T, Constant(BOOL, TYPE))])
        grammar = field_grammar(bad)
        plan = self.plan(grammar)
        block = node(plan, "CanFinish_chain")
        self.assertIsInstance(block, Fixpoint)
        self.assertEqual(len(block.equations[0].branches), 3)  # every branch kept
        self.assertIn("branch 2", reason(plan, "CanFinish_chain"))
        self.agree(grammar, self.env())

    def test_partial_base_is_not_an_identity(self):
        partial = prod("chain", (E, U, T), [LiteralText("!")], [Equal(U, T), Equal(U, Constant(BOOL, TYPE))])
        grammar = field_grammar(partial)
        plan = self.plan(grammar)
        self.assertIn("base branch 2: not an identity over the declared domain: extra condition U = bool", reason(plan, "CanFinish_chain"))
        self.agree(grammar, self.env())

    def test_expression_fragment_stays_one_fixpoint(self):
        plan = self.plan(EXPR)
        block = node(plan, "CanFinish_tail")
        self.assertEqual({e.summary.name for e in block.equations},
                         {"CanFinish_expr", "CanFinish_atom", "CanFinish_tail", "CanFinish_args", "CanFinish_arg_tail"})
        self.assertIn("references CanFinish_args, which is in the same recursive SCC", reason(plan, "CanFinish_tail"))
        self.agree(EXPR, EXPR_ENV)


class Guards(unittest.TestCase):
    def test_edge_keeps_guards_except_the_targets(self):
        grammar = field_grammar()
        chain = node(plan_equations(completion_equations(grammar), grammar), "CanFinish_chain")
        (edge,) = chain.edges
        self.assertEqual(edge.head, (E, U, V))
        self.assertNotIn(InDomain(TYPE, T), edge.atoms)
        for guard in (InDomain(ENV_KIND, E), InDomain(TYPE, U), InDomain(TYPE, V), InDomain(NAME, f)):
            self.assertIn(guard, edge.atoms)


if __name__ == "__main__":
    unittest.main()


class PureArgumentDomains(unittest.TestCase):
    """A pure relation's arguments must be in their declared domains before its check runs;
    an out-of-domain argument (here a constructed list) makes the relation false."""

    def grammar(self, check):
        # pair(E,T) ::= "<" identifier(x) ">" where Var(E,x,T), Takes(E,[T])
        base = field_grammar(method=True)
        takes = RelationSignature("Takes", (ENV_KIND, TYPES), "pure", check=check)
        pair = prod("pair", (E, T), [LiteralText("<"), rule_ref("identifier", x), LiteralText(">")],
                    [RelationRef("Var", (E, x, T)), RelationRef("Takes", (E, Cons(T, Nil(TYPES))))])
        return replace(base, signatures=base.signatures + (RuleSignature("pair", (ENV_KIND, TYPE)),),
                       relations=base.relations + (takes,), productions=base.productions + (pair,))

    def env(self):
        p, q = types("p", "q")
        # The list domain is the suffixes of Method parameter lists: {[p], []}. [q] is outside it.
        return p, q, RelEnv({p, q}, {"Var": {("v", p), ("w", q)}, "Field": set(), "Method": {(p, "go", (p,), p)}})

    def results(self, grammar, env):
        system = completion_equations(grammar)
        out = []
        for s in (system, simplify_system(system)):
            out.append(solve(s, grammar, env))
            out.append(execute_plan(plan_equations(s, grammar), grammar, env))
        return out

    def test_out_of_domain_list_argument_is_false_without_calling_the_check(self):
        p, q, env = self.env()

        def check(types_list):
            if q in types_list:
                raise AssertionError(f"check called with an argument outside the declared domain: {types_list}")
            return True

        for label, result in zip(("solve", "execute_plan", "solve simplified", "execute_plan simplified"),
                                 self.results(self.grammar(check), env)):
            with self.subTest(label):
                self.assertEqual(result["CanFinish_pair"], {(env, p)})

    def test_check_errors_on_valid_arguments_propagate(self):
        p, q, env = self.env()

        def check(types_list):
            raise RuntimeError(f"checker failed on {types_list}")

        grammar = self.grammar(check)
        system = completion_equations(grammar)
        for s in (system, simplify_system(system)):
            for run in (lambda: solve(s, grammar, env), lambda: execute_plan(plan_equations(s, grammar), grammar, env)):
                with self.subTest(simplified=s is not system), self.assertRaisesRegex(RuntimeError, r"checker failed on \(Atom"):
                    run()
