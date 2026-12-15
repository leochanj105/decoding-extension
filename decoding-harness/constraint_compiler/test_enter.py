"""Tests for parent-to-child requirements (requirement_for, can_enter) and the onenter hook.
Each test states its input (grammar, parsed prefix, child entered or character scanned), the
operation, and the expected IR, written out independently, with a short formula beside it.
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_enter
"""

import unittest

from .field_chain import GRAMMAR, SEMANTICS
from .grammar import Child, Lexical, Literal
from .hooks import onenter, onscan
from .ir import ENV, TEXT_ONLY, And, Any, Concat, Const, HasKey, IRError, LeafText, LetIn, Lookup, Match, Ref, Require, RuleSemantics, Tuple, Unknown
from .prefix import ChildRequirement, EntryState, PrefixState, can_enter, prefixify, requirement_for
from .summary import SummaryCompiler
from .test_reference_evaluator import ENV_A
from .test_summary import DOTTED_GRAMMAR, DOTTED_SEMANTICS

IDENTIFIER = "[a-z]+"
VARIABLES = Ref(ENV, "variables")
FIELDS = Ref(ENV, "fields")
CHAIN = SummaryCompiler(GRAMMAR, SEMANTICS)  # chain ::= v:variable_use "." f1:field_use "." f2:field_use

# Symbols used in the expected IR.
first_field_name = LeafText(("n",))  # f1's name: free in the requirement (relative to field_use)
some_first_field_name = Unknown("child:n", ("n",), "whole")  # f1's name, quantified by the entry check
second_field_name = Unknown("s2", ("f2", "n"), "whole")  # f2's name, quantified by the requirement
remaining_text = Unknown("s1", ("n",), "rest")  # what f1 still needs after the scanned text


def chain_after_x(first_field):
    """Expected requirement of chain on f1 after "x.", with f1's name given by `first_field`:

        exists second_field_name:
            [a-z]+ matches first_field and second_field_name
            and x is a variable
            and t0 = type of x; (t0, first_field) is a field
            and t1 = that field's type; (t1, second_field_name) is a field
    """
    first_key = Tuple((Ref("t0"), first_field))
    second_key = Tuple((Ref("t1"), second_field_name))
    return Any(
        (second_field_name,),
        And((
            And((Match(IDENTIFIER, first_field), Match(IDENTIFIER, second_field_name))),
            And((
                HasKey(VARIABLES, Const("x")),
                LetIn("t0", Lookup(VARIABLES, Const("x")),
                      And((HasKey(FIELDS, first_key),
                           LetIn("t1", Lookup(FIELDS, first_key), HasKey(FIELDS, second_key))))),
            )),
        )),
    )


class MockEvaluator:
    """Records what it is given and returns a fixed answer. Its True checks wiring only: it is
    not a semantic acceptance."""

    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def __call__(self, condition, env):
        self.calls.append((condition, env))
        return self.answer


class Requirements(unittest.TestCase):
    def test_enter_first_field(self):
        # Input: chain, "x." parsed, entering f1.
        entry = EntryState(completed={("v", "n"): "x"}, child=("f1",))
        # Operation.
        requirement = requirement_for(GRAMMAR, CHAIN.summary("chain"), entry)
        entry_check = can_enter(GRAMMAR, requirement)
        # Expected: the requirement keeps f1's name free and quantifies f2's ...
        self.assertEqual(requirement, ChildRequirement("field_use", chain_after_x(first_field_name)))
        # ... and the entry check also quantifies f1's: exists some_first_field_name: chain_after_x(...).
        self.assertEqual(entry_check, Any((some_first_field_name,), chain_after_x(some_first_field_name)))

    def test_enter_composite_child(self):
        # Input: lookup_dotted ::= "(" d:dotted ")", dotted ::= a "." b; nothing parsed but
        # "(" (a literal), entering d.
        summary = SummaryCompiler(DOTTED_GRAMMAR, DOTTED_SEMANTICS).summary("lookup_dotted")
        requirement = requirement_for(DOTTED_GRAMMAR, summary, EntryState(completed={}, child=("d",)))
        # Expected: d's whole text is first_name + "." + second_name, both names free:
        #   [a-z]+ matches first_name and second_name
        #   and first_name is a variable and first_name + "." + second_name is a variable
        first_name, second_name = LeafText(("a",)), LeafText(("b",))
        whole_text = Concat((first_name, Const("."), second_name))
        self.assertEqual(
            requirement,
            ChildRequirement("dotted", And((
                And((Match(IDENTIFIER, first_name), Match(IDENTIFIER, second_name))),
                And((HasKey(VARIABLES, first_name), HasKey(VARIABLES, whole_text))),
            ))),
        )

    def test_enter_last_field(self):
        # Input: chain, "x.a." parsed, entering f2 (no later leaves, so no Any).
        entry = EntryState(completed={("v", "n"): "x", ("f1", "n"): "a"}, child=("f2",))
        requirement = requirement_for(GRAMMAR, CHAIN.summary("chain"), entry)
        # Expected, with f2's name free:
        #   [a-z]+ matches second_field
        #   and x is a variable
        #   and t0 = type of x; (t0, "a") is a field; t1 = its type; (t1, second_field) is a field
        second_field = LeafText(("n",))
        first_key = Tuple((Ref("t0"), Const("a")))
        self.assertEqual(
            requirement,
            ChildRequirement("field_use", And((
                Match(IDENTIFIER, second_field),
                And((
                    HasKey(VARIABLES, Const("x")),
                    LetIn("t0", Lookup(VARIABLES, Const("x")),
                          And((HasKey(FIELDS, first_key),
                               LetIn("t1", Lookup(FIELDS, first_key),
                                     HasKey(FIELDS, Tuple((Ref("t1"), second_field))))))),
                )),
            ))),
        )

    def test_wrong_inherited_rule(self):
        # Input: chain entering f1, but inheriting a requirement written for variable_use.
        entry = EntryState(completed={("v", "n"): "x"}, child=("f1",))
        wrong = ChildRequirement("variable_use", Const(True))
        with self.assertRaises(IRError):
            requirement_for(GRAMMAR, CHAIN.summary("chain"), entry, inherited=wrong)


# outer ::= m:mid "." tail:identifier, mid ::= h:identifier "." tail:identifier. Both levels
# have a later child named tail, so both tails would get the same path, ("tail",).
NEST_GRAMMAR = {
    "outer": (Child("m", "mid"), Literal("."), Child("tail", "identifier")),
    "mid": (Child("h", "identifier"), Literal("."), Child("tail", "identifier")),
    "identifier": Lexical(IDENTIFIER),
}
NEST_SEMANTICS = {
    "outer": RuleSemantics((Require(HasKey(VARIABLES, Ref("tail", "text"))),)),  # outer's tail is a variable
    "mid": RuleSemantics((Require(HasKey(VARIABLES, Ref("tail", "text"))),)),  # mid's tail is a variable
    "identifier": TEXT_ONLY,
}
NEST = SummaryCompiler(NEST_GRAMMAR, NEST_SEMANTICS)

# The two tails have the same path, ("tail",), but are distinct symbols (names from
# prefixify's numbering: outer's tail is its 3rd open leaf, mid's tail its 2nd).
outer_tail = Unknown("s3", ("tail",), "whole")  # bound when entering mid
inner_tail = Unknown("s2", ("tail",), "whole")  # bound when entering h


def outer_requirement(head, mid_tail):
    """Expected requirement of outer on mid, given mid's head and tail texts:

        exists outer_tail: [a-z]+ matches head, mid_tail, outer_tail
                           and mid_tail is a variable and outer_tail is a variable
    """
    return Any(
        (outer_tail,),
        And((
            And((Match(IDENTIFIER, head), Match(IDENTIFIER, mid_tail), Match(IDENTIFIER, outer_tail))),
            And((HasKey(VARIABLES, mid_tail), HasKey(VARIABLES, outer_tail))),
        )),
    )


class NestedEntry(unittest.TestCase):
    def test_outer_enters_mid(self):
        # Input: outer, nothing parsed, entering m.
        requirement = requirement_for(NEST_GRAMMAR, NEST.summary("outer"), EntryState({}, ("m",)))
        # Expected: mid's head and tail stay free; outer's tail is bound as outer_tail.
        self.assertEqual(requirement, ChildRequirement("mid", outer_requirement(LeafText(("h",)), LeafText(("tail",)))))

    def test_mid_enters_head_inheriting_outer(self):
        # Input: mid, nothing parsed, entering h, inheriting outer's requirement on mid.
        inherited = requirement_for(NEST_GRAMMAR, NEST.summary("outer"), EntryState({}, ("m",)))
        requirement = requirement_for(NEST_GRAMMAR, NEST.summary("mid"), EntryState({}, ("h",)), inherited=inherited)
        # Expected:
        #   exists inner_tail: [a-z]+ matches head and inner_tail
        #                      and inner_tail is a variable
        #                      and outer_requirement(head, inner_tail)
        # Inside the inherited part, mid's tail is inner_tail and outer's is still outer_tail.
        head = LeafText(())
        self.assertEqual(
            requirement,
            ChildRequirement("identifier", Any(
                (inner_tail,),
                And((
                    And((Match(IDENTIFIER, head), Match(IDENTIFIER, inner_tail))),
                    And((HasKey(VARIABLES, inner_tail), outer_requirement(head, inner_tail))),
                )),
            )),
        )
        self.assertNotEqual(inner_tail, outer_tail)  # the same path, but distinct symbols

    def test_new_symbol_avoids_an_inherited_name(self):
        # Input: inside f1 (field_use) with "a" scanned, inheriting a requirement that already
        # binds a symbol named s1. Operation: prefixify.
        taken = Unknown("s1", ("elsewhere",), "whole")
        inherited = ChildRequirement("field_use", Any((taken,), Match(IDENTIFIER, taken)))
        state = PrefixState(completed={}, active_leaf=("n",), scanned="a")
        suffix = prefixify(GRAMMAR, CHAIN.summary("field_use"), state, inherited)
        # Expected: the new rest symbol is renamed s1#2, and the inherited binding is untouched:
        #   [a-z]+ matches "a" + rest   and   inherited: exists s1: [a-z]+ matches s1
        rest = Unknown("s1#2", ("n",), "rest")
        self.assertEqual(suffix.unknowns, (rest,))
        self.assertEqual(suffix.grammar_condition, Match(IDENTIFIER, Concat((Const("a"), rest))))
        self.assertEqual(suffix.semantic_condition, Any((taken,), Match(IDENTIFIER, taken)))


class Hooks(unittest.TestCase):
    def test_onenter_wiring(self):
        # Input: chain, "x." parsed, entering f1; a mock evaluator answering True.
        entry = EntryState(completed={("v", "n"): "x"}, child=("f1",))
        mock = MockEvaluator(True)
        # Operation.
        decision, requirement = onenter(GRAMMAR, CHAIN.summary("chain"), entry, ENV_A, evaluate=mock)
        # Expected: the evaluator gets the entry check and the Env; its answer is forwarded.
        ((condition, env),) = mock.calls
        self.assertEqual(condition, Any((some_first_field_name,), chain_after_x(some_first_field_name)))
        self.assertIs(env, ENV_A)
        self.assertIs(decision, True)  # the mock's answer: wiring, not acceptance
        self.assertEqual(requirement, ChildRequirement("field_use", chain_after_x(first_field_name)))
        self.assertEqual(entry, EntryState(completed={("v", "n"): "x"}, child=("f1",)))  # unchanged

    def test_child_onscan_with_inherited_requirement(self):
        # Input: inside f1 (field_use) with "a" scanned, chain's requirement inherited; scan "b".
        inherited = ChildRequirement("field_use", chain_after_x(first_field_name))
        state = PrefixState(completed={}, active_leaf=("n",), scanned="a")
        mock = MockEvaluator(True)
        # Operation.
        answer = onscan(GRAMMAR, CHAIN.summary("field_use"), state, ENV_A, "b", inherited=inherited, evaluate=mock)
        # Expected: f1's name becomes "ab" + remaining_text in field_use's own Match and in the
        # inherited requirement:
        #   exists remaining_text: [a-z]+ matches "ab" + remaining_text
        #                          and chain_after_x("ab" + remaining_text)
        typed_so_far = Concat((Const("ab"), remaining_text))
        ((condition, env),) = mock.calls
        self.assertEqual(
            condition,
            Any((remaining_text,), And((Match(IDENTIFIER, typed_so_far), chain_after_x(typed_so_far)))),
        )
        self.assertIs(env, ENV_A)
        self.assertIs(answer, True)  # the mock's answer: wiring, not acceptance
        self.assertEqual(state, PrefixState(completed={}, active_leaf=("n",), scanned="a"))  # unchanged

    def test_real_evaluator_unsupported(self):
        # Input: chain, "x." parsed, entering f1, with the real evaluator: the entry check has
        # two quantified names, a shape it does not support yet.
        entry = EntryState(completed={("v", "n"): "x"}, child=("f1",))
        with self.assertRaises(NotImplementedError):
            onenter(GRAMMAR, CHAIN.summary("chain"), entry, ENV_A)


if __name__ == "__main__":
    unittest.main()
