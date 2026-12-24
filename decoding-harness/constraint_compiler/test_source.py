"""Tests for the source interface (source.py) and the expression fragment (expr_fragment.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_source
"""

import unittest
from collections import Counter
from dataclasses import replace

from .expr_fragment import (
    BOOL, DIGITS, GRAMMAR, NAME, PATH, TYPE, TYPES, UNIT, USIZE, USIZE_MAX, E, T, Ts, U, V, f, prod, rule_ref,
    valid_usize, x,
)
from .source import (
    ENV_KIND, Atom, Cons, Constant, Equal, EnvAtoms, LexicalRule, ListOf, LiteralText, Nil, Production, RelationRef,
    RelationSignature, RelEnv, RuleRef, RuleSignature, SourceError, Suffixes, Variable, check_env, domain, fresh,
    is_member, structurally_valid, validate_source, variables,
)

POINT, LINE = Atom(TYPE, "point"), Atom(TYPE, "line")
ENV = RelEnv(
    atoms={BOOL, UNIT, USIZE, POINT, LINE},
    relations={
        "Var": {("p", POINT), ("flag", BOOL)},
        "Field": {(POINT, "x", USIZE), (LINE, "start", POINT)},
        "Func": {(("make",), (USIZE, USIZE), POINT), (("make",), (), POINT), (("std", "max"), (USIZE, USIZE), USIZE)},
        "Method": {(POINT, "dist", (POINT,), USIZE)},
    },
)


def with_productions(*extra, signatures=()):
    return replace(GRAMMAR, signatures=GRAMMAR.signatures + tuple(signatures), productions=GRAMMAR.productions + extra)


def rejects(test, grammar, fragment):
    with test.assertRaises(SourceError) as caught:
        validate_source(grammar)
    test.assertIn(fragment, str(caught.exception))


def env_rejects(test, grammar, env, fragment):
    with test.assertRaises(SourceError) as caught:
        check_env(grammar, env)
    test.assertIn(fragment, str(caught.exception))


class Fixture(unittest.TestCase):
    def test_validates(self):
        validate_source(GRAMMAR)
        check_env(GRAMMAR, ENV)

    def test_signature_production_reference(self):
        # Declaring atom's signature, defining one of its productions, referencing it in expr.
        signature = GRAMMAR.signature("atom")
        self.assertEqual(signature, RuleSignature("atom", (ENV_KIND, TYPE)))
        definition = GRAMMAR.alternatives("atom")[0]  # atom(E,T) ::= identifier(x) where Var(E,x,T)
        self.assertEqual(definition, Production("atom", (E, T), (RuleRef("identifier", (x,)),),
                                                frozenset({RelationRef("Var", (E, x, T))})))
        (expr,) = GRAMMAR.alternatives("expr")
        self.assertEqual(expr.body[0], RuleRef("atom", (E, U)))  # expr(E,T) ::= atom(E,U) tail(E,U,T)

    def test_alternatives(self):
        counts = Counter(p.rule for p in GRAMMAR.productions)
        self.assertEqual(counts, {"expr": 1, "atom": 4, "tail": 3, "args": 2, "arg_tail": 3, "literal": 4,
                                  "function_path": 1, "path_tail": 2})
        epsilon = [p for p in GRAMMAR.productions if p.body == ()]
        self.assertEqual(sorted(p.rule for p in epsilon), ["arg_tail", "args", "path_tail", "tail"])

    def test_list_patterns_in_heads(self):
        heads = {p.head[1] for p in GRAMMAR.alternatives("args")}
        self.assertEqual(heads, {Nil(TYPES), Cons(T, Ts)})

    def test_parameter_sharing_in_expr(self):
        (expr,) = GRAMMAR.alternatives("expr")
        atom, tail = expr.body
        self.assertEqual((atom.args[0], tail.args[0]), (expr.head[0], expr.head[0]))  # E reaches both
        self.assertEqual(atom.args[1], tail.args[1])  # U: atom's type is tail's input
        self.assertEqual(tail.args[2], expr.head[1])  # T: tail's output is expr's type

    def test_parameter_sharing_in_field_tail(self):
        field_tail = GRAMMAR.alternatives("tail")[1]
        (constraint,) = field_tail.where
        self.assertEqual(constraint, RelationRef("Field", (E, U, f, V)))
        self.assertEqual(field_tail.body[2].args, (E, V, T))  # V links Field's result and the recursion

    def test_constraint_order_does_not_matter(self):
        a, b = RelationRef("Var", (E, x, T)), Equal(T, T)
        self.assertEqual(prod("atom", (E, T), [rule_ref("identifier", x)], [a, b]),
                         prod("atom", (E, T), [rule_ref("identifier", x)], [b, a]))


class Arity(unittest.TestCase):
    def test_head(self):
        rejects(self, with_productions(prod("expr", (E,), [LiteralText("x")])), "head: 1 arguments, expected 2")

    def test_rule_ref(self):
        rejects(self, with_productions(prod("expr", (E, T), [rule_ref("atom", E)])), "reference to atom: 1 arguments")

    def test_relation_any_arity_but_declared(self):
        rejects(self, with_productions(prod("atom", (E, T), [rule_ref("identifier", x)], [RelationRef("Var", (E, x))])),
                "Var: 2 arguments, expected 3")
        wide = RelationSignature("Wide", (ENV_KIND, TYPE, TYPE, TYPE, TYPE, NAME), "env")
        grammar = replace(GRAMMAR, relations=GRAMMAR.relations + (wide,),
                          productions=GRAMMAR.productions + (
                              prod("atom", (E, T), [rule_ref("identifier", x)],
                                   [RelationRef("Wide", (E, T, T, T, T, x))]),))
        validate_source(grammar)

    def test_undeclared_names(self):
        rejects(self, with_productions(prod("expr", (E, T), [rule_ref("nothing", E)])), "no rule 'nothing'")
        rejects(self, with_productions(prod("atom", (E, T), [rule_ref("identifier", x)], [RelationRef("Nope", (E,))])),
                "no relation 'Nope'")
        rejects(self, with_productions(signatures=[RuleSignature("orphan", (TYPE,))]), "'orphan' has no production")


class Kinds(unittest.TestCase):
    def test_variable_used_at_two_kinds(self):
        rejects(self, with_productions(prod("atom", (E, T), [rule_ref("identifier", T)])), "variable T is used as")

    def test_cons_on_a_non_list(self):
        rejects(self, with_productions(prod("expr", (E, Cons(T, Ts)), [LiteralText("x")])), "a list where")

    def test_nil_of_the_wrong_list_kind(self):
        rejects(self, with_productions(prod("args", (E, Nil(PATH)))), "[] of")

    def test_equal_across_kinds(self):
        rejects(self, with_productions(prod("atom", (E, T), [rule_ref("identifier", x)], [Equal(T, x)])),
                "is used as")

    def test_equal_kind_inferred_through_a_chain(self):
        a, b = Variable("A"), Variable("B")
        validate_source(with_productions(prod("atom", (E, T), [rule_ref("identifier", x)],
                                              [RelationRef("Var", (E, x, a)), Equal(b, a), Equal(T, b)],
                                              locals=["A", "B"])))
        rejects(self, with_productions(prod("atom", (E, T), [LiteralText("x")], [Equal(a, b)], locals=["A", "B"])),
                "cannot infer the kind")


class Constants(unittest.TestCase):
    """Constant values are checked structurally (validate_source), then for membership in
    one Env (check_env)."""

    def literal(self, value, kind=TYPE):
        return with_productions(prod("literal", (E, Constant(value, kind)), [LiteralText("x")]))

    def test_declared_kind_must_match(self):
        rejects(self, self.literal(BOOL, NAME), "has kind")

    def test_value_must_fit_the_kind(self):
        for value in (123, "bool", Atom(NAME, "bool"), None):
            with self.subTest(value):
                rejects(self, self.literal(value), "is not a valid")

    def test_nested_list_values(self):
        def args_constant(value):
            return with_productions(prod("args", (E, Constant(value, TYPES)), [LiteralText("x")]))

        validate_source(args_constant((USIZE, USIZE)))
        for value in ((USIZE, "usize"), ("bool",), [USIZE], (USIZE, (USIZE,)), USIZE):
            with self.subTest(value):
                rejects(self, args_constant(value), "is not a valid")

    def test_env_kind_has_no_constants(self):
        rejects(self, with_productions(prod("literal", (Constant(ENV, ENV_KIND), T), [LiteralText("x")])),
                "is not a valid")

    def test_membership_is_checked_against_the_env(self):
        # (LINE, LINE) is structurally a type list, but not a suffix of any signature's list.
        grammar = with_productions(prod("args", (E, Constant((LINE, LINE), TYPES)), [LiteralText("x")]))
        validate_source(grammar)
        env_rejects(self, grammar, ENV, "not in the domain")
        check_env(with_productions(prod("args", (E, Constant((USIZE,), TYPES)), [LiteralText("x")])), ENV)  # a suffix

    def test_atom_constants_must_be_listed(self):
        env_rejects(self, GRAMMAR, RelEnv({POINT, BOOL, USIZE}, {}), "not in the domain")


class Captures(unittest.TestCase):
    def test_lexical_reference_arity_and_kind(self):
        rejects(self, with_productions(prod("atom", (E, T), [rule_ref("identifier", x, x)])),
                "reference to identifier: 2 arguments")
        rejects(self, with_productions(prod("atom", (E, T), [rule_ref("identifier", x), rule_ref("USIZE", x)])),
                "variable x is used as")

    def test_lexical_rule_checks(self):
        for lex, fragment in ((LexicalRule("bad", NAME, "("), "bad pattern"),
                              (LexicalRule("bad", NAME, "[a-z]+", group=1), "no group 1"),
                              (LexicalRule("bad", TYPE, "[a-z]+"), "needs a Strings domain")):
            with self.subTest(fragment):
                rejects(self, replace(GRAMMAR, lexical=GRAMMAR.lexical + (lex,)), fragment)

    def test_empty_literal_text(self):
        rejects(self, with_productions(prod("expr", (E, T), [LiteralText("")])), "non-empty")

    def test_layout_pattern(self):
        rejects(self, replace(GRAMMAR, layout="[ \t"), "bad layout pattern")
        rejects(self, replace(GRAMMAR, layout=None), "bad layout pattern")

    def test_identifier_and_usize_captures(self):
        identifier, usize = GRAMMAR.signature("identifier"), GRAMMAR.signature("USIZE")
        self.assertEqual([identifier.capture(w) for w in ("abc", "_x", "x9", "_", "true", "self", "9a")],
                         ["abc", "_x", "x9", None, None, None, None])
        self.assertEqual([usize.capture(w) for w in ("12usize", "0usize", "12", "12 usize", "usize")],
                         ["12", "0", None, None, None])


class Binding(unittest.TestCase):
    FIELD_NAME = RuleSignature("field_name", (ENV_KIND, TYPE))

    def test_relation_local_witness(self):
        # field_name(E,U) ::= identifier(f) where Field(E,U,f,V); V is a local witness.
        ok = prod("field_name", (E, U), [rule_ref("identifier", f)], [RelationRef("Field", (E, U, f, V))], locals=["V"])
        validate_source(with_productions(ok, signatures=[self.FIELD_NAME]))

    def test_undeclared_where_only_variable(self):
        typo = prod("field_name", (E, U), [rule_ref("identifier", f)],
                    [RelationRef("Field", (E, U, Variable("g"), V))], locals=["V"])
        rejects(self, with_productions(typo, signatures=[self.FIELD_NAME]), "['g'] occur only in where")

    def test_local_misuse(self):
        unused = prod("field_name", (E, U), [rule_ref("identifier", f)], [RelationRef("Field", (E, U, f, V))],
                      locals=["V", "W"])
        rejects(self, with_productions(unused, signatures=[self.FIELD_NAME]), "['W'] occur in no constraint")
        shadow = prod("field_name", (E, U), [rule_ref("identifier", f)], [RelationRef("Field", (E, U, f, V))],
                      locals=["V", "f"])
        rejects(self, with_productions(shadow, signatures=[self.FIELD_NAME]), "['f'] also occur in the head or body")

    def test_same_name_in_two_productions_does_not_link(self):
        a, b = GRAMMAR.alternatives("atom")[0], GRAMMAR.alternatives("atom")[2]
        self.assertIn("T", variables(a.head) & variables(b.head))  # same name, separate scopes
        fa, fb = fresh(a, 1), fresh(b, 2)
        self.assertEqual(variables((fa.head, fa.where)) & variables((fb.head, fb.where)), set())
        e1, t1, x1 = Variable("E#1"), Variable("T#1"), Variable("x#1")
        self.assertEqual(fa, Production("atom", (e1, t1), (RuleRef("identifier", (x1,)),),
                                        frozenset({RelationRef("Var", (e1, x1, t1))})))

    def test_fresh_renames_locals(self):
        p = prod("field_name", (E, U), [rule_ref("identifier", f)], [RelationRef("Field", (E, U, f, V))], locals=["V"])
        q = fresh(p, 7)
        self.assertEqual(q.locals, frozenset({"V#7"}))
        validate_source(with_productions(q, signatures=[self.FIELD_NAME]))


class Domains(unittest.TestCase):
    def test_finite_domains_from_the_env(self):
        self.assertEqual(domain(GRAMMAR, ENV, TYPE), {BOOL, UNIT, USIZE, POINT, LINE})
        self.assertEqual(domain(GRAMMAR, ENV, TYPES), {(USIZE, USIZE), (USIZE,), (), (POINT,)})
        self.assertEqual(domain(GRAMMAR, ENV, PATH), {("make",), ("std", "max"), ("max",), ()})

    def test_env_kind_domain_is_the_current_env(self):
        self.assertEqual(domain(GRAMMAR, ENV, ENV_KIND), frozenset({ENV}))
        other = RelEnv(ENV.atoms, ENV.relations)
        self.assertTrue(is_member(ENV, ENV_KIND, GRAMMAR, ENV))
        self.assertFalse(is_member(other, ENV_KIND, GRAMMAR, ENV))

    def test_unbounded_kinds_have_no_domain(self):
        for kind in (NAME, DIGITS):
            with self.subTest(kind), self.assertRaises(SourceError):
                domain(GRAMMAR, ENV, kind)

    def test_structural_validity_needs_no_env(self):
        self.assertTrue(structurally_valid((LINE, LINE), TYPES, GRAMMAR))
        self.assertFalse(is_member((LINE, LINE), TYPES, GRAMMAR, ENV))
        self.assertTrue(structurally_valid(Atom(TYPE, "ghost"), TYPE, GRAMMAR))
        self.assertFalse(is_member(Atom(TYPE, "ghost"), TYPE, GRAMMAR, ENV))

    def test_list_of_a_finite_kind_needs_its_own_domain(self):
        pairs = ListOf(TYPES)
        grammar = replace(GRAMMAR, signatures=GRAMMAR.signatures + (RuleSignature("pairs", (pairs,)),),
                          productions=GRAMMAR.productions + (prod("pairs", (Nil(pairs),)),))
        rejects(self, grammar, "has no domain")
        rejects(self, replace(grammar, domains={**GRAMMAR.domains, pairs: EnvAtoms()}), "domain must be Suffixes")

    def test_suffixes_column_must_have_the_list_kind(self):
        grammar = replace(GRAMMAR, domains={**GRAMMAR.domains, TYPES: Suffixes((("Func", 1),))})
        rejects(self, grammar, "is not an env column of that kind")


class Env(unittest.TestCase):
    def test_overloads_are_separate_complete_rows(self):
        make = {row for row in ENV.rows("Func") if row[0] == ("make",)}
        self.assertEqual(make, {(("make",), (USIZE, USIZE), POINT), (("make",), (), POINT)})

    def test_row_arity(self):
        env_rejects(self, GRAMMAR, RelEnv(ENV.atoms, {"Var": {("p",)}}), "1 values, expected 2")

    def test_type_and_name_values_are_distinguished(self):
        # "point" as a plain string is a valid NAME, but not a TYPE value.
        for row in (("p", "point"), (POINT, POINT)):
            with self.subTest(row):
                env_rejects(self, GRAMMAR, RelEnv(ENV.atoms, {"Var": {row}}), "is not a valid")

    def test_bad_strings_and_nested_values(self):
        for name in ("true", "_", "9x"):
            with self.subTest(name):
                env_rejects(self, GRAMMAR, RelEnv(ENV.atoms, {"Var": {(name, POINT)}}), "is not a valid")
        env_rejects(self, GRAMMAR, RelEnv(ENV.atoms, {"Func": {(("make",), (USIZE, "usize"), POINT)}}), "is not a valid")

    def test_unlisted_atom_in_a_row(self):
        env_rejects(self, GRAMMAR, RelEnv(ENV.atoms, {"Var": {("p", Atom(TYPE, "ghost"))}}), "not in the domain")

    def test_type_list_outside_the_suffix_domain(self):
        # Takes' list column is not a Suffixes source: its lists must come from Func/Method.
        takes = RelationSignature("Takes", (ENV_KIND, TYPES), "env")
        grammar = replace(GRAMMAR, relations=GRAMMAR.relations + (takes,))
        validate_source(grammar)
        check_env(grammar, RelEnv(ENV.atoms, {**ENV.relations, "Takes": {((USIZE,),)}}))  # a suffix of (usize, usize)
        env_rejects(self, grammar, RelEnv(ENV.atoms, {**ENV.relations, "Takes": {((LINE, LINE),)}}),
                    "not in the domain")

    def test_malformed_suffix_source_rows_raise_in_any_table_order(self):
        # Takes' membership check reads the Func suffix domain; malformed Func rows must be
        # reported as SourceError before that domain is built, whichever table comes first.
        takes = RelationSignature("Takes", (ENV_KIND, TYPES), "env")
        grammar = replace(GRAMMAR, relations=GRAMMAR.relations + (takes,))
        uses = {((USIZE,),)}
        for bad, fragment in (({(("make",),)}, "1 values, expected 3"),
                              ({(("make",), "usize", POINT)}, "is not a valid")):
            for order in (("Takes", "Func"), ("Func", "Takes")):
                with self.subTest(bad=bad, order=order):
                    tables = {"Takes": uses, "Func": bad}
                    env_rejects(self, grammar, RelEnv(ENV.atoms, {n: tables[n] for n in order}), fragment)

    def test_undeclared_relation_rows(self):
        env_rejects(self, GRAMMAR, RelEnv(ENV.atoms, {"ValidUsize": {("1",)}}), "not a declared env relation")

    def test_env_is_immutable(self):
        rows = {"Var": {("p", POINT)}}
        env = RelEnv(ENV.atoms, rows)
        rows["Var"].add(("q", POINT))
        self.assertEqual(env.rows("Var"), {("p", POINT)})
        with self.assertRaises(TypeError):
            env.relations["Var"] = frozenset()


class PureRelations(unittest.TestCase):
    def test_valid_usize_ground_check(self):
        self.assertIs(GRAMMAR.relation("ValidUsize").check, valid_usize)
        cases = {"0": True, str(USIZE_MAX): True, str(USIZE_MAX + 1): False, "0" * 5000: True,
                 "0" * 5000 + str(USIZE_MAX): True, "0" * 5000 + str(USIZE_MAX + 1): False,
                 "9" * 5000: False, "1" + "0" * 19: True, "2" + "0" * 19: False, "": False, "12a": False, "١٢": False}
        for s, expected in cases.items():
            with self.subTest(s[:30]):
                self.assertIs(valid_usize(s), expected)

    def test_valid_usize_does_not_convert_unbounded_strings(self):
        # int() of a string over sys.get_int_max_str_digits() (4300 by default) digits raises.
        self.assertFalse(valid_usize("1" * 100_000))
        self.assertTrue(valid_usize("0" * 100_000 + "7"))

    def test_declaration_rules(self):
        for signature, fragment in ((RelationSignature("P", (DIGITS,), "pure"), "needs a ground check"),
                                    (RelationSignature("R", (TYPE, TYPE), "env"), "first parameter kind must be ENV_KIND"),
                                    (RelationSignature("R", (ENV_KIND,), "env", check=bool), "not a check"),
                                    (RelationSignature("R", (ENV_KIND,), "magic"), "kind must be")):
            with self.subTest(fragment):
                rejects(self, replace(GRAMMAR, relations=GRAMMAR.relations + (signature,)), fragment)


if __name__ == "__main__":
    unittest.main()
