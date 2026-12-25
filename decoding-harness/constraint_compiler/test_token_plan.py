"""Tests for token plans (token_plan.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_token_plan

Symbolic compilation by length expands every path shape of that length (on EXPR about 3x per
character), so single tokens here have at most 5 characters; longer texts are fed as several
tokens.
"""

import itertools
import re
import unittest
from dataclasses import replace
from unittest import mock

from . import token_plan
from .equations import Apply, EnvRelation, Lexeme, StartsWith, Unsupported, format_branch
from .expr_fragment import BOOL, TYPE, USIZE, E, T, prod, rule_ref
from .requirements import Cursor, after_lexical, after_literal, complete_child, enter_child
from .source import ENV_KIND, Atom, Constant, Equal, Grammar, LiteralText, RelEnv, RuleSignature, SourceError, TheEnv
from .test_compact import AFTER_X_DOT as LEGACY_AFTER_X_DOT, CHAIN as LEGACY_SUMMARIES, ENV as COMPACT_ENV, GRAMMAR as LEGACY_GRAMMAR
from .test_equation_solver import EXPR, LINE, SHADE, ENV as PICK_ENV
from .test_mask import EXAMPLE, chains, source
from .test_reference_evaluator import ENV_A, ENV_B
from .test_requirements import CHAIN, FULL_GRAMMAR, chain_cursor, field_env, legacy_env, type_requirement
from .token_plan import (
    CompiledPath, Deferred, Evaluator, PlanStore, TokenText, advance, compile_paths, compile_token_plan, format_config,
    TokenPlan, bind, bind_query, format_guard, format_path, format_plan, partial_eval,
)


def after_x_dot(grammar=CHAIN):
    """chain ::= variable_use "." field_use "." field_use, with "x." consumed."""
    root = Cursor(grammar.productions[0], 0)
    return after_literal(complete_child(grammar, after_lexical(grammar, enter_child(grammar, root, 0), "x")))


def expr_root(requirement_=None):
    return Cursor(EXPR.alternatives("expr")[0], 0, (), requirement_)


def run(plan, evaluator, *tokens):
    for token in tokens:
        plan = advance(plan, token, evaluator)
    return plan


def chunks(text, size=3):
    return tuple(text[i:i + size] for i in range(0, len(text), size))


def verdict(plan, evaluator, *tokens):
    """(the tokens are allowed, EOS allowed after them); no tokens: the plan's start state."""
    residual = run(plan, evaluator, *(tokens or ("",)))
    return bool(residual.live), residual.eos(evaluator)


def configs(plan):
    """The live configurations with the known input bound."""
    return {format_config(plan.store.grammar, bind(n.config, plan.text)) for n in plan.nodes}


def reference(plan, text, evaluator):
    """The runtime loop of the specification over the materialized compiled paths: the
    configurations of the surviving paths, with the input bound."""
    survivors, grammar, full = set(), plan.store.grammar, plan.text + text
    for path in compile_paths(plan, len(text)):
        if all(plan.store.holds(g, full) for g in path.guards) and evaluator.query(bind_query(path.query, full, grammar)):
            survivors.add(format_config(grammar, bind(path.end.config, full)))
    return survivors


def converted(env):
    """A legacy ir.Env as a RelEnv; type ids become Type atoms t<id>; names failing the
    identifier domain ([a-z]+) are dropped (the legacy regex rejects them anyway)."""
    ids = set(env.variables.values()) | {t for t, _ in env.fields} | set(env.fields.values())
    atom = {i: Atom(TYPE, f"t{i}") for i in ids}
    ok = re.compile(r"[a-z]+").fullmatch
    return RelEnv(set(atom.values()), {
        "Var": {(n, atom[t]) for n, t in env.variables.items() if ok(n)},
        "Field": {(atom[a], n, atom[b]) for (a, n), b in env.fields.items() if ok(n)},
    })


def strings(alphabet, longest):
    return ["".join(p) for k in range(longest + 1) for p in itertools.product(alphabet, repeat=k)]


def has_token_text(x):
    if isinstance(x, TokenText):
        return True
    if isinstance(x, tuple):
        return any(has_token_text(i) for i in x)
    if isinstance(x, Apply):
        return has_token_text(x.args)
    if isinstance(x, Equal):
        return has_token_text((x.left, x.right))
    if isinstance(x, StartsWith):
        return has_token_text((x.term, x.prefix))
    return False


def shape(trace):
    """L for a lexical character, " " for layout, else the literal character."""
    return "".join(" " if e.kind == "layout" else e.label or "L" for e in trace if e.consumed)


# Scenarios: (name, grammar, start cursors, Env, texts)
FIELD_A, FIELD_B = legacy_env(ENV_A), legacy_env(ENV_B)
_, _, C_TYPE, FIELD_ENV = field_env()  # v: a, a.f: b, b.g: c
SCENARIOS = [
    ("chain, Env A", CHAIN, [after_x_dot()], FIELD_A, ["a.b", "ab.c", " a . b ", "a.bc", "q.b"]),
    ("chain, Env B", CHAIN, [after_x_dot()], FIELD_B, ["a.b", "b.c", "c.d"]),
    ("expr c, field chain", EXPR, [expr_root(type_requirement(C_TYPE))], FIELD_ENV, ["v.f", "(v.", "( v", "v.g", "tru"]),
    ("expr line, calls", EXPR, [expr_root(type_requirement(LINE))], PICK_ENV, ["pic", "p.d", "(t", "pi"]),
]
_S, _T, _U, _V = (Atom(TYPE, n) for n in "STUV")
SIBLINGS = RelEnv({_S, _T, _U, _V}, {  # same-shape candidates that survive and then differ
    "Var": {("x", _S)},
    "Field": {(_S, "ab", _T), (_S, "ac", _U), (_S, "a", _T), (_S, "b", _U), (_T, "c", _V), (_U, "d", _V)},
})
FOLLOW = ["", ".", "g", ")", " ", "(", ".g", "e)"]


class CompiledBeforeText(unittest.TestCase):
    def test_complete_symbolic_constraints_exist_before_any_token(self):
        # EXPR with a type requirement, three characters, no token and no Env supplied.
        plan = compile_token_plan(EXPR, [expr_root(type_requirement(C_TYPE))])
        paths = compile_paths(plan, 3)
        self.assertTrue(paths)
        self.assertTrue(all(isinstance(p, CompiledPath) and p.end.depth == 3 for p in paths))
        self.assertGreater(plan.store.stats["prefix_queries"], 0)
        # "L.L": a variable, a field step, and a partial field name, all from w.
        (path,) = [p for p in paths if shape(p.trace) == "L.L" and p.end.config.partial is not None
                   and p.end.config.production is EXPR.alternatives("tail")[1]]  # a field, not a method
        guards = [format_guard(g) for g in path.guards]
        self.assertIn('c1 = "."', guards)
        self.assertIn("match[identifier](w[0:1])", guards)
        self.assertIn("prefix[identifier](w[2:3])", guards)
        atoms = path.query.atoms
        self.assertTrue(any(isinstance(a, Apply) and a.relation == EnvRelation("Var") for a in atoms))
        self.assertTrue(any(isinstance(a, Apply) and a.relation == EnvRelation("Field") for a in atoms))
        terms = [t for a in atoms if isinstance(a, Apply) for t in a.args] + \
                [t for a in atoms if isinstance(a, Equal) for t in (a.left, a.right)]
        self.assertIn(Constant(C_TYPE, TYPE), terms)  # the root requirement
        self.assertTrue(any(isinstance(a, StartsWith) and a.prefix == TokenText("", 2, 3) for a in atoms))
        self.assertTrue(any(isinstance(a, Apply) and isinstance(a.relation, Lexeme) for a in atoms))
        self.assertTrue(has_token_text(atoms))  # w stays symbolic
        self.assertIsNone(path.stop)  # inside an identifier: EOS is decided on the finish path

    def test_runtime_reuses_the_compiled_constraints(self):
        plan = compile_token_plan(EXPR, [expr_root(type_requirement(C_TYPE))])
        for n in range(4):
            compile_paths(plan, n)
        before = dict(plan.store.stats)
        evaluator = Evaluator(EXPR, FIELD_ENV)
        for token in ("v", "v.", "v.f", "(v.", "w.g", "tru", "( v"):
            advance(plan, token, evaluator)
        stats = plan.store.stats
        for key in ("prefix_queries", "expansions", "transitions"):
            self.assertEqual(stats[key], before[key], key)  # nothing rebuilt after substitution

    def test_advance_equals_the_specified_loop(self):
        # for path in compiled_paths[len(token)]: bind, check, keep the survivors.
        for name, grammar, cursors, env, _ in SCENARIOS[:3]:
            plan, evaluator = compile_token_plan(grammar, cursors), Evaluator(grammar, env)
            for text in strings("av.(fg", 2) + ["a.b", " a.", "v.f", "v.g"]:
                with self.subTest(scenario=name, text=text):
                    self.assertEqual(configs(advance(plan, text, evaluator)), reference(plan, text, evaluator))


class AcceptanceAndSurvivors(unittest.TestCase):
    def test_partial_identifiers(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        residual = advance(plan, "a", evaluator)
        # Both readings survive: the identifier stays open, or it ends and "." must follow.
        self.assertEqual(configs(residual), {'chain#0@2 {n^0 = "x"} > field_use#0@0 partial "a"',
                                             'chain#0@3 {n^0 = "x", n^2 = "a"}'})
        self.assertEqual(verdict(residual, evaluator, "."), (True, False))
        self.assertEqual(verdict(residual, evaluator, ".b"), (True, True))
        self.assertEqual(verdict(plan, evaluator, "q"), (False, False))  # no field starts with q

    def test_survivors_keep_their_semantic_context(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        residual = advance(plan, "a.", evaluator)
        (live,) = residual.live
        start = live.node
        self.assertEqual(format_config(CHAIN, bind(start.config, residual.text)),
                         'chain#0@4 {n^0 = "x", n^2 = "a"} > field_use#0@0')
        self.assertIsNotNone(start.config.requirement)  # the child requirement of the last field
        self.assertIs(start.config.continuation.production, CHAIN.productions[0])  # the stack
        # The live node is the original symbolic node (no rebuilt configuration); its saved
        # query, bound, is a relational query, not True or a witness.
        self.assertIn(start, [p.end for p in compile_paths(compile_token_plan(CHAIN, [after_x_dot()], store=plan.store), 2)])
        self.assertIn("n^2 = w[0:1]", format_config(CHAIN, start.config))
        query = bind_query(plan.store.queries(start)[0], residual.text, CHAIN)
        self.assertIn("Field", format_branch(query))
        self.assertFalse(has_token_text(query.atoms))

    def test_cross_rule_tokens(self):
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(C_TYPE))]), Evaluator(EXPR, FIELD_ENV)
        residual = advance(plan, "v.f.g", evaluator)  # atom, then two tail frames
        self.assertTrue(any(c.count("tail#1") == 2 and c.endswith('partial "g"') for c in configs(residual)))
        self.assertEqual(verdict(residual, evaluator, ""), (True, True))
        self.assertEqual(verdict(plan, evaluator, "(v", ".f", ").g"), (True, True))  # ")" after an epsilon tail

    def test_caller_and_signature_requirements(self):
        evaluator = Evaluator(EXPR, PICK_ENV)
        line = compile_token_plan(EXPR, [expr_root(type_requirement(LINE))])
        shade = compile_token_plan(EXPR, [expr_root(type_requirement(SHADE))], store=line.store)
        free = compile_token_plan(EXPR, [expr_root(None)], store=line.store)
        self.assertEqual(verdict(line, evaluator, *chunks("pick(true)")), (True, True))  # pick(bool) -> line
        self.assertEqual(verdict(shade, evaluator, *chunks("pick(true")), (False, False))  # pick(color) -> shade
        self.assertEqual(verdict(free, evaluator, *chunks("pick(true)")), (True, True))
        self.assertEqual(verdict(free, evaluator, *chunks("pick(p)")), (False, False))  # no pick(point)
        # The same text, as the whole expression and as pick's argument, with a line required.
        self.assertEqual(verdict(line, evaluator, *chunks("p.dist(p)")), (False, False))  # a bool, not a line
        self.assertEqual(verdict(line, evaluator, "pic", "k(", *chunks("p.dist(p)")), (True, False))
        self.assertEqual(verdict(line, evaluator, "pic", "k(", *chunks("p.dist(p)"), ")"), (True, True))


class IncrementalEqualsFresh(unittest.TestCase):
    """advance on a, then b, against advance on a + b: the surviving configurations, allowed,
    EOS, and the verdicts after every further token in FOLLOW."""

    def test_every_split(self):
        for name, grammar, cursors, env, texts in SCENARIOS:
            plan, evaluator = compile_token_plan(grammar, cursors), Evaluator(grammar, env)
            for text in texts:
                fresh = advance(plan, text, evaluator)
                expected = {more: verdict(plan, evaluator, text + more) for more in FOLLOW}
                for more in FOLLOW:
                    self.assertEqual(verdict(fresh, evaluator, more), expected[more], (name, text, more))
                for k in range(len(text) + 1):
                    split = run(plan, evaluator, text[:k], text[k:])
                    with self.subTest(scenario=name, text=text, split=k):
                        self.assertEqual(configs(split), configs(fresh))
                        self.assertEqual(set(split.nodes), set(fresh.nodes))  # the same original nodes
                        self.assertEqual(split.eos(evaluator), fresh.eos(evaluator))
                        for more in FOLLOW:
                            self.assertEqual(verdict(split, evaluator, more), expected[more], more)

    def test_one_character_at_a_time(self):
        for name, grammar, cursors, env, texts in SCENARIOS:
            plan, evaluator = compile_token_plan(grammar, cursors), Evaluator(grammar, env)
            for text in texts:
                with self.subTest(scenario=name, text=text):
                    self.assertEqual(configs(run(plan, evaluator, *text)), configs(advance(plan, text, evaluator)))
                    self.assertEqual(verdict(plan, evaluator, *text), verdict(plan, evaluator, text))


class Reuse(unittest.TestCase):
    def test_shared_prefix_candidates(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, SIBLINGS)
        ab = advance(plan, "ab", evaluator)
        before = dict(plan.store.stats)
        ac = advance(plan, "ac", evaluator)
        stats = plan.store.stats
        for key in ("prefix_queries", "expansions", "transitions"):
            self.assertEqual(stats[key], before[key], key)
        self.assertEqual(stats["nodes"], before["nodes"])  # no node is built for the residual
        # The same compiled paths: identical edges and live nodes; only the bound text differs.
        self.assertEqual([[id(e) for e in l.trace] for l in ab.live], [[id(e) for e in l.trace] for l in ac.live])
        self.assertTrue(ab.nodes)
        self.assertEqual([id(n) for n in ab.nodes], [id(n) for n in ac.nodes])
        self.assertEqual((ab.text, ac.text), ("ab", "ac"))
        advance(plan, "a.", evaluator)  # another shape of length 2: compiled with "ab" already
        self.assertEqual(stats["prefix_queries"], before["prefix_queries"])
        advance(plan, "a.b", evaluator)
        self.assertGreater(stats["prefix_queries"], before["prefix_queries"])  # length 3: compiled now

    def test_vocabulary_of_candidates(self):
        # Identifier-only candidates up to three characters cost exactly what compiling the
        # lengths 1 to 3 costs.
        evaluator = Evaluator(CHAIN, FIELD_A)
        alone = compile_token_plan(CHAIN, [after_x_dot()])
        for n in (1, 2, 3):
            compile_paths(alone, n)
        plan = compile_token_plan(CHAIN, [after_x_dot()])
        starts = set()
        for token in ("a", "ab", "abc", "b", "bc", "zz", "q"):
            starts |= set(advance(plan, token, evaluator).nodes)
        stats, single = plan.store.stats, alone.store.stats
        for key in ("prefix_queries", "expansions", "transitions", "nodes"):
            self.assertEqual(stats[key], single[key], key)
        self.assertTrue(starts <= set(plan.store.nodes.values()))

    def test_continuing_after_a_selected_token(self):
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(LINE))]), Evaluator(EXPR, PICK_ENV)
        selected = run(plan, evaluator, "pic", "k(")
        again = run(plan, evaluator, "pic", "k(")
        self.assertEqual([id(n) for n in selected.nodes], [id(n) for n in again.nodes])  # the same nodes
        advance(selected, "p.", evaluator)
        after_first = dict(plan.store.stats)
        for token in ("q.", "z.", "x."):  # the same shape as "p." (a letter, then ".")
            advance(selected, token, evaluator)
        for key in ("prefix_queries", "expansions", "transitions"):
            self.assertEqual(plan.store.stats[key], after_first[key], key)
        advance(selected, "true", evaluator)
        self.assertGreater(plan.store.stats["prefix_queries"], after_first["prefix_queries"])

    def test_compiling_a_length_twice(self):
        plan = compile_token_plan(CHAIN, [after_x_dot()])
        first = compile_paths(plan, 3)
        index, stats = len(plan.store.reach), dict(plan.store.stats)
        second = compile_paths(plan, 3)
        self.assertEqual((len(plan.store.reach), dict(plan.store.stats)), (index, stats))
        self.assertEqual([id(p.end) for p in first], [id(p.end) for p in second])
        self.assertEqual([id(p.query) for p in first], [id(p.query) for p in second])  # the saved queries

    def test_frontier_extends_lazily(self):
        plan = compile_token_plan(CHAIN, [after_x_dot()])
        compile_paths(plan, 2)
        expanded = [n for n in plan.store.nodes.values() if n.edges is not None]
        self.assertTrue(all(n.depth <= 2 for n in expanded))
        compile_paths(plan, 4)
        self.assertTrue(any(n.depth == 3 and n.edges is not None for n in plan.store.nodes.values()))

    def test_evaluator_caches_query_results(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        verdict(plan, evaluator, "a")
        evaluated = evaluator.stats["evaluated"]
        verdict(plan, evaluator, "a")
        self.assertEqual(evaluator.stats["evaluated"], evaluated)
        self.assertGreater(evaluator.stats["cached"], 0)


NO_LAYOUT_CHAIN = replace(CHAIN, layout="")


class CharacterPlacement(unittest.TestCase):
    """test_next_token.FieldChainAfterXDot on the new IR (no layout, as in the legacy grammar):
    four characters w[0..3] after "x."; every path ends at a scan-ready node."""

    def test_layouts_and_placement(self):
        plan = compile_token_plan(NO_LAYOUT_CHAIN, [after_x_dot(NO_LAYOUT_CHAIN)])
        paths = compile_paths(plan, 4)
        placed = {(shape(p.trace), format_config(NO_LAYOUT_CHAIN, p.end.config)) for p in paths}
        self.assertEqual(placed, {
            ("LLLL", 'chain#0@2 {n^0 = "x"} > field_use#0@0 partial w[0:4]'),
            ("LLLL", 'chain#0@3 {n^0 = "x", n^2 = w[0:4]}'),  # the identifier may also end here
            ("LLL.", 'chain#0@4 {n^0 = "x", n^2 = w[0:3]} > field_use#0@0'),
            ("LL.L", 'chain#0@4 {n^0 = "x", n^2 = w[0:2]} > field_use#0@0 partial w[3:4]'),
            ("LL.L", 'chain#0@5 {n^0 = "x", n^2 = w[0:2], n^4 = w[3:4]}'),
            ("L.LL", 'chain#0@4 {n^0 = "x", n^2 = w[0:1]} > field_use#0@0 partial w[2:4]'),
            ("L.LL", 'chain#0@5 {n^0 = "x", n^2 = w[0:1], n^4 = w[2:4]}'),
        })
        (dot,) = [p for p in paths if shape(p.trace) == "LLL."]
        self.assertEqual([e.kind for e in dot.trace], ["enter", "scan", "scan", "scan", "finish", "complete", "scan", "enter"])

    def test_substituted_placement(self):
        env = converted(EXAMPLE)  # x.ab.cat
        plan = compile_token_plan(NO_LAYOUT_CHAIN, [after_x_dot(NO_LAYOUT_CHAIN)])
        evaluator = Evaluator(NO_LAYOUT_CHAIN, env)
        residual = advance(plan, "ab.c", evaluator)
        self.assertEqual(configs(residual), {'chain#0@4 {n^0 = "x", n^2 = "ab"} > field_use#0@0 partial "c"'})
        self.assertFalse(residual.eos(evaluator))  # chain#0@5 with n^4 = "c" did not survive: no field c

    def test_input_cursor_unchanged(self):
        cursor = after_x_dot()
        before = repr(cursor), cursor.facts
        advance(compile_token_plan(CHAIN, [cursor]), "ab.c", Evaluator(CHAIN, FIELD_A))
        self.assertEqual((repr(cursor), cursor.facts), before)


# stmt(E) ::= variable_use(E,T) ";"   (test_next_token.RootTermination)
STMT = Grammar(
    signatures=(RuleSignature("stmt", (ENV_KIND,)),) + CHAIN.signatures[1:2],
    lexical=CHAIN.lexical,
    productions=(prod("stmt", (E,), [rule_ref("variable_use", E, T), LiteralText(";")]), CHAIN.productions[1]),
    relations=CHAIN.relations,
    domains=CHAIN.domains,
    layout="",
)


class RootTermination(unittest.TestCase):
    def test_root_finishing_early_gives_no_path(self):
        plan = compile_token_plan(STMT, [Cursor(STMT.productions[0], 0)])
        self.assertEqual({shape(p.trace) for p in compile_paths(plan, 4)}, {"LLL;", "LLLL"})

    def test_finished_root(self):
        done = Cursor(STMT.productions[0], 2)
        self.assertEqual(compile_paths(compile_token_plan(STMT, [done]), 1), ())
        with_layout = replace(STMT, layout=r"\s*")
        done = Cursor(with_layout.productions[0], 2)
        self.assertEqual([shape(p.trace) for p in compile_paths(compile_token_plan(with_layout, [done]), 1)], [" "])


class StartStateEos(unittest.TestCase):
    """EOS of a plan before any token counts termination reached with no input: finishing a
    partial lexical item, completing a finished child."""

    def test_partial_lexical_cursor(self):
        evaluator = Evaluator(CHAIN, FIELD_A)
        self.assertTrue(compile_token_plan(CHAIN, [chain_cursor("x.a.b")]).eos(evaluator))
        # no field c of T; no field bb; the chain unfinished; no variable q
        for prefix in ("x.a.c", "x.a.bb", "x.a.", "x.a", "x.", "x", "q.a.b"):
            with self.subTest(prefix=prefix):
                self.assertFalse(compile_token_plan(CHAIN, [chain_cursor(prefix)]).eos(evaluator))

    def test_zero_character_completion(self):
        evaluator = Evaluator(CHAIN, FIELD_A)
        before_field = replace(chain_cursor("x.a."), partial=None)
        for text, stops in (("b", True), ("c", False)):
            with self.subTest(field=text):
                plan = compile_token_plan(CHAIN, [after_lexical(CHAIN, before_field, text)])
                self.assertEqual([e.kind for e in plan.store.edges(plan.nodes[0])], ["complete"])
                self.assertEqual(plan.eos(evaluator), stops)

    def test_equals_eos_after_the_empty_token(self):
        # Start plans (every syntactically valid chain prefix, and the scenarios) and residuals:
        # eos() agrees with advance(.., "").eos(), which then adds nothing to the store.
        evaluator, store, plans = Evaluator(CHAIN, FIELD_A), PlanStore(CHAIN), []
        for prefix in strings("abx.", 5):
            if chain_cursor(prefix) is not None:
                plans.append((prefix, evaluator, compile_token_plan(CHAIN, [chain_cursor(prefix)], store=store)))
        for name, grammar, cursors, env, texts in SCENARIOS:
            scenario_evaluator = Evaluator(grammar, env)
            plan = compile_token_plan(grammar, cursors)
            plans += [(name, scenario_evaluator, plan)]
            plans += [(f"{name}: {t!r}", scenario_evaluator, advance(plan, t, scenario_evaluator)) for t in texts]
        self.assertIn(True, [p.eos(e) for _, e, p in plans])
        for name, evaluator, plan in plans:
            with self.subTest(plan=name):
                eos = plan.eos(evaluator)
                before = dict(plan.store.stats)
                self.assertEqual(advance(plan, "", evaluator).eos(evaluator), eos)
                self.assertEqual(dict(plan.store.stats), before)


class LegacyComparison(unittest.TestCase):
    """The field chain after "x." against the legacy pipeline (completion_query, relational
    lowering, mask.Continuation) on the shared subset: no layout characters, names [a-z]+.
    Allowed is compared with legacy can_continue; EOS with the oracle (complete chains)."""

    def check(self, legacy_env_):
        legacy = source(LEGACY_GRAMMAR, LEGACY_SUMMARIES, LEGACY_AFTER_X_DOT, legacy_env_)
        complete = {c[2:].decode() for c in chains(legacy_env_)}  # without the consumed "x."
        env = converted(legacy_env_)
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, env)
        for text in strings("abcdtx.Q", 3):
            with self.subTest(text=text):
                self.assertEqual(verdict(plan, evaluator, text), (legacy.can_continue(text.encode()), text in complete))
        for first in ("a", "ab", "a.", "ab.c"):  # continuing from a residual
            residual = advance(plan, first, evaluator)
            for more in strings("abcde.", 2):
                with self.subTest(first=first, more=more):
                    self.assertEqual(verdict(residual, evaluator, more),
                                     (legacy.can_continue((first + more).encode()), first + more in complete))

    def test_example_env(self):
        self.check(EXAMPLE)  # x.ab.cat

    def test_compact_env(self):
        self.check(COMPACT_ENV)  # x.{a, ab, abc, abcde}.bcde; "Q" fails the identifier pattern


class RecursiveAndNested(unittest.TestCase):
    def test_recursive_field_chain(self):
        # PICK_ENV: p: point; point.next: point; point.x: usize.
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(USIZE))]), Evaluator(EXPR, PICK_ENV)
        self.assertEqual(verdict(plan, evaluator, "p", ".ne", "xt.", "next", ".x"), (True, True))
        self.assertEqual(verdict(plan, evaluator, "p.ne", "xt.ne", "xt"), (True, False))
        self.assertEqual(verdict(plan, evaluator, "p.x", ".next"), (False, False))  # usize has no fields
        # A later field reaches the required type: "v.f" (type b) is viable for c through .g.
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(C_TYPE))]), Evaluator(EXPR, FIELD_ENV)
        self.assertEqual(verdict(plan, evaluator, "v.f"), (True, False))
        self.assertEqual(verdict(plan, evaluator, "v.f.g"), (True, True))
        self.assertEqual(verdict(plan, evaluator, "v.f.f"), (False, False))

    def test_nested_calls(self):
        line = compile_token_plan(EXPR, [expr_root(type_requirement(LINE))])
        shade = compile_token_plan(EXPR, [expr_root(type_requirement(SHADE))], store=line.store)
        evaluator = Evaluator(EXPR, PICK_ENV)
        for text, as_line, as_shade in (
                ("pick(p.dist(", (True, False), (False, False)),  # pick(color) needs a color: none exists
                ("pick(p.dist(p", (True, False), (False, False)),
                ("pick(p.dist(p))", (True, True), (False, False)),
                ("pick((p.dist(p)))", (True, True), (False, False)),
                ("pick(p.paint(", (False, False), (False, False)),  # paint needs a color
                ("pick(p.dist(p).", (False, False), (False, False))):  # bool has no fields
            with self.subTest(text=text):
                self.assertEqual(verdict(line, evaluator, *chunks(text)), as_line)
                self.assertEqual(verdict(shade, evaluator, *chunks(text)), as_shade)

    def test_epsilon_returns_and_layout(self):
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(C_TYPE))]), Evaluator(EXPR, FIELD_ENV)
        for tokens, expected in (
                ((" ( v ", ". f ", ") . g", " "), (True, True)),  # layout before, between and after tokens
                (("(v.f)", ".g", " "), (True, True)),
                (("v .", "f.g"), (True, True)),
                (("v.f.g", ")"), (False, False))):
            with self.subTest(tokens=tokens):
                self.assertEqual(verdict(plan, evaluator, *tokens), expected)

    def test_token_boundaries_do_not_force_completion(self):
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(LINE))]), Evaluator(EXPR, PICK_ENV)
        pi = advance(plan, "pi", evaluator)
        self.assertTrue(any(c.endswith('partial "pi"') for c in configs(pi)))  # the identifier stays open
        self.assertEqual(verdict(pi, evaluator, ""), (True, False))
        self.assertEqual(verdict(pi, evaluator, "ck(", *chunks("true)")), (True, True))
        self.assertEqual(verdict(pi, evaluator, "x"), (False, False))  # no name starts with "pix"

    def test_partial_literals(self):
        # PICK_ENV has one variable, p, so after "t" / "tr" only the literal "true" survives.
        evaluator = Evaluator(EXPR, PICK_ENV)
        boolean = compile_token_plan(EXPR, [expr_root(type_requirement(BOOL))])
        line = compile_token_plan(EXPR, [expr_root(type_requirement(LINE))], store=boolean.store)
        for tokens in (("tr",), ("t", "r")):
            residual = run(boolean, evaluator, *tokens)
            (only,) = configs(residual)
            self.assertTrue(only.endswith('literal#0@0 partial "tr"'), only)
            self.assertEqual(verdict(residual, evaluator, ""), (True, False))  # "ue" is still needed
            self.assertEqual(verdict(residual, evaluator, "ue"), (True, True))
            self.assertEqual(verdict(residual, evaluator, "ux"), (False, False))
        self.assertEqual(verdict(line, evaluator, "tr"), (False, False))  # true is not a line
        self.assertEqual(verdict(line, evaluator, "pic", "k(", "fal", "se", ")"), (True, True))

    def test_partial_literal_start_cursor(self):
        # Starting inside the literal "true" with "tr" scanned: completion is possible, EOS is not.
        evaluator = Evaluator(EXPR, PICK_ENV)
        root = expr_root(type_requirement(BOOL))
        literal = replace(enter_child(EXPR, enter_child(EXPR, root, 1), 0), partial="tr")
        plan = compile_token_plan(EXPR, [literal])
        self.assertFalse(plan.eos(evaluator))
        self.assertEqual(verdict(plan, evaluator), (True, False))
        self.assertEqual(verdict(plan, evaluator, "u"), (True, False))
        self.assertEqual(verdict(plan, evaluator, "ue"), (True, True))
        self.assertEqual(verdict(plan, evaluator, "ux"), (False, False))
        # A fully consumed literal stored as partial (or a non-prefix) is no valid cursor.
        paren = Cursor(EXPR.alternatives("atom")[2], 0, partial="(")
        for bad in (replace(literal, partial="true"), paren, replace(literal, partial="x"), replace(literal, partial="")):
            with self.subTest(partial=bad.partial), self.assertRaisesRegex(SourceError, "not a proper prefix"):
                compile_token_plan(EXPR, [bad])


class ScopeAndIsolation(unittest.TestCase):
    def test_context_isolation(self):
        line = compile_token_plan(EXPR, [expr_root(type_requirement(LINE))])
        shade = compile_token_plan(EXPR, [expr_root(type_requirement(SHADE))], store=line.store)
        self.assertIsNot(line.nodes[0], shade.nodes[0])  # different requirements: different nodes
        full = Evaluator(EXPR, PICK_ENV)
        self.assertFalse(set(map(id, run(line, full, "pic", "k(").nodes)) &
                         set(map(id, run(shade, full, "pic", "k(").nodes)))
        # The same compiled paths, two Envs: without pick(bool) -> line the constraint fails.
        no_line = RelEnv(PICK_ENV.atoms, {k: v for k, v in PICK_ENV.relations.items() if k != "Func"} |
                         {"Func": {r for r in PICK_ENV.relations["Func"] if r[2] != LINE}})
        reduced = Evaluator(EXPR, no_line)
        selected = run(line, full, "pic", "k(")
        self.assertTrue(advance(selected, "true", full).live)
        self.assertFalse(advance(selected, "true", reduced).live)
        self.assertTrue(advance(selected, "true", full).live)  # unaffected by the other Evaluator

    def test_recursive_frames_keep_separate_scopes(self):
        # Two tail frames of the same production in one stack: each keeps its own field name.
        plan, evaluator = compile_token_plan(EXPR, [expr_root(type_requirement(C_TYPE))]), Evaluator(EXPR, FIELD_ENV)
        self.assertEqual(configs(advance(plan, "v.f.g", evaluator)), {
            'expr#0@1 {x^0 = "v"} > tail#1@2 {f = "f"} > tail#1@1 partial "g"',  # open: two tail frames
            'expr#0@2 {x^0 = "v", f^1 = "f", f^2^1 = "g"}',  # completed: f^1 and f^2^1 stay distinct
        })
        self.assertEqual(verdict(plan, evaluator, "v.g.f"), (False, False))


class AcceptAll:
    """A stub evaluator accepting every bound query (FULL_GRAMMAR's summaries cannot be solved)."""

    def query(self, query):
        return query is not None


class DeferredUnsupported(unittest.TestCase):
    # USIZE captures group 1: a partial USIZE literal has no prefix query. Compilation records
    # it; a token raises only if it reaches that path.

    def setUp(self):
        root = Cursor(FULL_GRAMMAR.alternatives("expr")[0], 0, (), type_requirement(USIZE))
        self.plan = compile_token_plan(FULL_GRAMMAR, [root])

    def test_unsupported_query_raised_only_when_reached(self):
        self.assertTrue(any(isinstance(p.query, Deferred) for p in compile_paths(self.plan, 2)))
        self.assertTrue(advance(self.plan, "", AcceptAll()).live)  # no character: the path is not reached
        with self.assertRaisesRegex(Unsupported, "only whole-text captures"):
            advance(self.plan, "12", AcceptAll())

    @unittest.skipUnless(token_plan._regex, "needs the regex package (partial matching)")
    def test_regex_pruning_avoids_the_path(self):
        self.assertTrue(advance(self.plan, "p.", AcceptAll()).live)  # "p" is no USIZE prefix

    def test_without_regex_the_path_is_reached(self):
        with mock.patch.object(token_plan, "_regex", None):  # "p" may start a USIZE literal
            with self.assertRaisesRegex(Unsupported, "only whole-text captures"):
                advance(self.plan, "p.", AcceptAll())


class WithoutRegexPruning(unittest.TestCase):
    def test_same_verdicts_without_the_regex_package(self):
        # Without partial regex matching every lexical prefix guard holds; the relational
        # query alone then rejects impossible prefixes. Guards are decided when a token is
        # advanced, so the pruned runs happen outside the patch and the unpruned ones inside.
        for name, grammar, cursors, env, texts in SCENARIOS:
            evaluator = Evaluator(grammar, env)
            tokens = texts + ["1", "a1", "v.9"]
            pruned_plan = compile_token_plan(grammar, cursors)
            pruned = {t: (configs(advance(pruned_plan, t, evaluator)), verdict(pruned_plan, evaluator, t)) for t in tokens}
            with mock.patch.object(token_plan, "_regex", None):
                unpruned_plan = compile_token_plan(grammar, cursors)
                for text in tokens:
                    with self.subTest(scenario=name, text=text):
                        unpruned = advance(unpruned_plan, text, evaluator)
                        self.assertEqual((configs(unpruned), verdict(unpruned_plan, evaluator, text)), pruned[text])

    @staticmethod
    def identifier_path():
        plan = compile_token_plan(CHAIN, [after_x_dot()])
        (path,) = [p for p in compile_paths(plan, 2) if shape(p.trace) == "LL" and p.end.config.partial is not None]
        return plan, path

    @unittest.skipUnless(token_plan._regex, "needs the regex package (partial matching)")
    def test_regex_prunes_the_guard(self):
        plan, path = self.identifier_path()
        self.assertFalse(all(plan.store.holds(g, "a1") for g in path.guards))  # "a1" is no identifier prefix

    def test_fallback_guard_holds(self):
        plan, path = self.identifier_path()
        with mock.patch.object(token_plan, "_regex", None):
            self.assertTrue(all(plan.store.holds(g, "a1") for g in path.guards))


class StaticChecks(unittest.TestCase):
    def test_left_recursion_is_unsupported(self):
        left = Grammar(signatures=(RuleSignature("r", (ENV_KIND,)),), lexical=(),
                       productions=(prod("r", (E,), [rule_ref("r", E), LiteralText("x")]), prod("r", (E,), [LiteralText("y")])),
                       relations=(), domains={ENV_KIND: TheEnv()})
        with self.assertRaisesRegex(Unsupported, "not consumption-guarded: r -> r"):
            PlanStore(left)

    def test_layout_shapes(self):
        with self.assertRaisesRegex(Unsupported, "layout"):
            PlanStore(replace(CHAIN, layout=r"(\s|//[^\n]*\n)*"))
        PlanStore(replace(CHAIN, layout=r"[ \t]*"))

    def test_store_of_another_grammar(self):
        with self.assertRaises(SourceError):
            compile_token_plan(EXPR, [expr_root()], store=PlanStore(CHAIN))


class PartialEvaluation(unittest.TestCase):
    def test_binding_example(self):
        # c1 = "." and Field(E, A, c0, U) and Field(E, U, c2, C), with c0 = "a", c1 = "." bound.
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        (path,) = [p for p in compile_paths(plan, 3) if shape(p.trace) == "L.L" and p.end.config.partial is None]
        residual = advance(plan, "a.", evaluator)
        bound = partial_eval(residual, path)
        self.assertEqual([format_guard(g) for g in bound.guards],
                         ["prefix[identifier](w[2:3])", "match[identifier](w[2:3])"])  # c1, w[0:1] decided
        fields = [a for a in bound.query.atoms if isinstance(a, Apply) and a.relation == EnvRelation("Field")]
        identifier = CHAIN.signature("identifier")
        self.assertEqual([f.args[2] for f in fields],
                         [Constant("a", identifier.kind), TokenText("", 2, 3, identifier)])  # c2 still symbolic
        original = {id(a) for a in path.query.atoms}
        self.assertIn(id(fields[1]), original)  # the unbound Field atom is shared, not copied
        self.assertNotIn(id(fields[0]), original)
        self.assertIs(bound.end, path.end)  # the original continuation
        self.assertIs(partial_eval(compile_token_plan(CHAIN, [after_x_dot()], store=plan.store), path).query,
                      path.query)  # nothing known: the very same query

    def test_false_conditions_prune(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        dot = [p for p in compile_paths(plan, 3) if shape(p.trace) == "L.L"]
        self.assertTrue(dot)
        ab = advance(plan, "ab", evaluator)  # c1 = "b", not "."
        self.assertEqual([partial_eval(ab, p) for p in dot], [None] * len(dot))

    def test_unbound_input_stays_symbolic(self):
        self.assertEqual(bind(TokenText("", 0, 3), "ab"), TokenText("ab", 2, 3))  # never "ab" or ""
        self.assertEqual(bind(TokenText("", 2, 3), "ab"), TokenText("", 2, 3))
        self.assertEqual(bind(TokenText("", 0, 3), ""), TokenText("", 0, 3))
        self.assertEqual(bind(TokenText("q", 0, 2), "ab"), "qab")
        # A partial identifier across a boundary: its known characters are bound, the rest is not.
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, SIBLINGS)
        ab = advance(plan, "ab", evaluator)
        longer = [partial_eval(ab, p) for p in compile_paths(ab, 1)]
        longer = [p for p in longer if p is not None and p.end.config.partial is not None and shape(p.trace[-1:]) == "L"]
        self.assertTrue(longer)
        for p in longer:
            self.assertIn(StartsWith(p.query.atoms[-1].term, TokenText("ab", 2, 3)), p.query.atoms)
            self.assertEqual([format_guard(g) for g in p.guards], ['prefix[identifier]("ab" + w[2:3])'])

    def test_precompiled_region_is_reused(self):
        # Every boundary through four characters is compiled first; consuming two characters,
        # then one more, then asking EOS adds no node, expansion, transition or prefix query.
        for name, grammar, cursors, env, tokens in (
                ("chain", CHAIN, [after_x_dot()], FIELD_A, [("a.", "b"), ("a", "."), (" a", "."), ("a", ".b")]),
                ("expr", EXPR, [expr_root(type_requirement(C_TYPE))], FIELD_ENV, [("v.", "f"), ("(v", "."), ("( ", "v")])):
            plan, evaluator = compile_token_plan(grammar, cursors), Evaluator(grammar, env)
            for n in range(5):
                compile_paths(plan, n)
            before, queries = dict(plan.store.stats), dict(plan.store.compiled)
            for first, second in tokens:
                with self.subTest(scenario=name, tokens=(first, second)):
                    residual = advance(advance(plan, first, evaluator), second, evaluator)
                    self.assertTrue(residual.live)
                    residual.eos(evaluator)
                    self.assertEqual(dict(plan.store.stats), before)
                    for node in residual.nodes:
                        self.assertIs(plan.store.queries(node), queries[node])  # the saved queries
                    self.assertEqual(set(residual.nodes), set(advance(plan, first + second, evaluator).nodes))

    def test_later_boundaries_extend_only_the_frontier(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        for n in range(3):
            compile_paths(plan, n)
        residual = advance(plan, "a.", evaluator)
        expanded = {n for n in plan.store.nodes.values() if n.edges is not None}
        advance(residual, "bc", evaluator)  # depth 4: beyond the compiled region
        newly = {n for n in plan.store.nodes.values() if n.edges is not None} - expanded
        self.assertTrue(newly)
        self.assertTrue(all(n.depth >= 2 for n in newly))  # only nodes after the bound input

    def test_candidate_bindings_are_isolated(self):
        # "a." and "b." reach the same live node with different bound text; each continues
        # with its own binding (SIBLINGS: x.a.c and x.b.d).
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, SIBLINGS)
        a, b = advance(plan, "a.", evaluator), advance(plan, "b.", evaluator)
        self.assertTrue(a.live)
        self.assertEqual(a.nodes, b.nodes)
        self.assertEqual(configs(a), {'chain#0@4 {n^0 = "x", n^2 = "a"} > field_use#0@0'})
        self.assertEqual(configs(b), {'chain#0@4 {n^0 = "x", n^2 = "b"} > field_use#0@0'})
        self.assertEqual((verdict(a, evaluator, "c"), verdict(a, evaluator, "d")), ((True, True), (False, False)))
        self.assertEqual((verdict(b, evaluator, "c"), verdict(b, evaluator, "d")), ((False, False), (True, True)))
        self.assertEqual(verdict(a, evaluator, "c"), (True, True))  # unchanged after b's use
        # Partial identifiers: "ab" and "ac" share nodes; ab.c and ac.d, not the reverse.
        ab, ac = advance(plan, "ab", evaluator), advance(plan, "ac", evaluator)
        self.assertEqual(ab.nodes, ac.nodes)
        self.assertEqual((verdict(ab, evaluator, ".c"), verdict(ac, evaluator, ".c")), ((True, True), (False, False)))
        self.assertEqual((verdict(ab, evaluator, ".d"), verdict(ac, evaluator, ".d")), ((False, False), (True, True)))


class Readable(unittest.TestCase):
    def test_path_before_and_after_partial_evaluation(self):
        plan, evaluator = compile_token_plan(CHAIN, [after_x_dot()]), Evaluator(CHAIN, FIELD_A)
        (path,) = [p for p in compile_paths(plan, 3) if shape(p.trace) == "L.L" and p.end.config.partial is None]
        before = format_path(CHAIN, path)
        self.assertIn('c1 = "."', before)
        self.assertIn("Field(E^4@0, U^2@0, w[0:1], U^4@0)", before)
        after = format_path(CHAIN, partial_eval(advance(plan, "a.", evaluator), path))
        self.assertNotIn('c1 = "."', after)
        self.assertIn('Field(E^4@0, U^2@0, "a", U^4@0)', after)
        self.assertIn("Field(E^4@0, U^4@0, w[2:3], V^4@0)", after)
        shown = format_plan(advance(plan, "a.", evaluator))
        self.assertIn("bound: w[0:2] = 'a.'", shown)
        self.assertIn('chain#0@4 {n^0 = "x", n^2 = "a"} > field_use#0@0', shown)
        self.assertIn("frontier: not expanded", shown)


if __name__ == "__main__":
    unittest.main()
