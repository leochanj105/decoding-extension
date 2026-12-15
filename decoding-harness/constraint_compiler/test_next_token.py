"""Tests for symbolic next-token enumeration (four characters, c0..c3 = TokenChar(0..3)).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_next_token
"""

import copy
import unittest

from .field_chain import GRAMMAR, SEMANTICS, VARIABLE_USE
from .grammar import Child, Lexical, Literal
from .ir import TEXT_ONLY, And, Any, Concat, Const, Eq, HasKey, LetIn, Lookup, Match, Or, Ref, RuleSemantics, TokenChar, Tuple, Unknown
from .next_token import Frame, ParseState, enumerate_token
from .summary import SummaryCompiler
from .test_enter import FIELDS, IDENTIFIER, VARIABLES, chain_after_x

CHAIN = SummaryCompiler(GRAMMAR, SEMANTICS)  # chain ::= v:variable_use "." f1:field_use "." f2:field_use
c0, c1, c2, c3 = (TokenChar(i) for i in range(4))
remaining_text = Unknown("s1", (), "rest")  # what the identifier being scanned still needs

# "x." parsed: chain is before f1 (part 2), with v's name "x".
AFTER_X_DOT = ParseState((Frame("chain", "", None, {("v", "n"): "x"}, position=2),))


def layout(path):
    """L for a character inside an identifier, else the literal character."""
    return "".join(edge.label or "L" for edge in path.trace if edge.kind == "scan")


def enumerate_after_x_dot():
    paths, combined = enumerate_token(GRAMMAR, CHAIN, AFTER_X_DOT)
    return {layout(path): path for path in paths}, paths, combined


class FieldChainAfterXDot(unittest.TestCase):
    def test_layouts(self):
        by_layout, paths, _ = enumerate_after_x_dot()
        self.assertEqual(sorted(by_layout), ["L.LL", "LL.L", "LLL.", "LLLL"])
        for path in paths:
            self.assertEqual(sum(edge.consumed for edge in path.trace), 4)
            self.assertEqual(path.trace[-1].kind, "scan")  # stops right after the fourth scan

    def test_character_placement(self):
        by_layout, _, _ = enumerate_after_x_dot()
        # Expected: the text of each identifier, and the literal scan's condition.
        chain, f1, n = by_layout["LLLL"].end_state.stack
        self.assertEqual((f1.label, n.scanned), ("f1", Concat((c0, c1, c2, c3))))
        chain, = by_layout["LLL."].end_state.stack
        self.assertEqual((chain.completed[("f1", "n")], chain.position), (Concat((c0, c1, c2)), 4))
        self.assertEqual(by_layout["LLL."].trace[-1].condition, Eq(c3, Const(".")))
        chain, f2, n = by_layout["LL.L"].end_state.stack
        self.assertEqual((chain.completed[("f1", "n")], f2.label, n.scanned), (Concat((c0, c1)), "f2", c3))
        chain, f2, n = by_layout["L.LL"].end_state.stack
        self.assertEqual((chain.completed[("f1", "n")], f2.label, n.scanned), (c0, "f2", Concat((c2, c3))))

    def test_completed_child_text_propagates(self):
        # L.LL: f1 completes with c0. Expected: its completion condition is chain's requirement
        # on f1 with f1's name = c0, still quantifying f2's name (chain_after_x, test_enter).
        by_layout, _, _ = enumerate_after_x_dot()
        complete_f1 = [edge for edge in by_layout["L.LL"].trace if edge.kind == "complete" and edge.label == "f1"]
        self.assertEqual([edge.condition for edge in complete_f1], [chain_after_x(c0)])

    def test_second_field_keeps_suffix_requirement(self):
        # L.LL ends inside f2's name, which is c2 + c3 + remaining_text. Expected end condition:
        #   exists remaining_text: [a-z]+ matches f2's name (once per level: identifier, field_use,
        #   chain) and x is a variable and (type of x, c0) is a field and (its type, f2's name) is
        #   a field
        by_layout, _, _ = enumerate_after_x_dot()
        second = Concat((c2, c3, remaining_text))
        first_key = Tuple((Ref("t0"), c0))
        chain_semantics = And((
            HasKey(VARIABLES, Const("x")),
            LetIn("t0", Lookup(VARIABLES, Const("x")),
                  And((HasKey(FIELDS, first_key),
                       LetIn("t1", Lookup(FIELDS, first_key), HasKey(FIELDS, Tuple((Ref("t1"), second))))))),
        ))
        matches = Match(IDENTIFIER, second)
        expected = Any((remaining_text,), And((matches, And((matches, And((matches, chain_semantics)))))))
        self.assertEqual(by_layout["L.LL"].condition.conditions[-1], expected)

    def test_combined_condition(self):
        _, paths, combined = enumerate_after_x_dot()
        self.assertEqual(combined, Or(tuple(path.condition for path in paths)))
        self.assertEqual([len(path.condition.conditions) for path in paths], [len(path.trace) + 1 for path in paths])

    def test_input_state_unchanged(self):
        before = copy.deepcopy(AFTER_X_DOT)
        enumerate_token(GRAMMAR, CHAIN, AFTER_X_DOT)
        self.assertEqual(AFTER_X_DOT, before)


# stmt ::= v:variable_use ";"  -- the root finishes after ";".
STMT_GRAMMAR = {
    "stmt": (Child("v", "variable_use"), Literal(";")),
    "variable_use": GRAMMAR["variable_use"],
    "identifier": Lexical(IDENTIFIER),
}
STMT = SummaryCompiler(STMT_GRAMMAR, {"stmt": RuleSemantics(completion=()), "variable_use": VARIABLE_USE, "identifier": TEXT_ONLY})


class RootTermination(unittest.TestCase):
    def test_root_finishing_early_gives_no_path(self):
        # From the start of stmt: "L;" and "LL;" finish the root before four characters.
        paths, _ = enumerate_token(STMT_GRAMMAR, STMT, ParseState((Frame("stmt", "", None, {}),)))
        self.assertEqual(sorted(layout(path) for path in paths), ["LLL;", "LLLL"])

    def test_finished_root(self):
        done = ParseState((Frame("stmt", "", None, {("v", "n"): "x"}, position=2),))
        self.assertEqual(enumerate_token(STMT_GRAMMAR, STMT, done), ((), Const(False)))


if __name__ == "__main__":
    unittest.main()
