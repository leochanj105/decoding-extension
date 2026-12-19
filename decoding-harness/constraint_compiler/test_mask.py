"""Tests for token masks (mask.py) and vocabularies (vocabulary.py).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_mask

Fixtures:
    JOINED: test_execute's joined fixture as a residual-language query,
        ProjectText(R, name1 ++ "." ++ name2) with context receiver = x, target = D,
        whose legal remaining strings are {"ab.xy", "ac.yz"}.
    Compiler-backed states (field_chain.GRAMMAR, test_compact.WRAPPED_GRAMMAR) with Envs
        EXAMPLE (complete chain x.ab.cat), test_compact.ENV (x.{a, ab, abc, abcde}.bcde),
        WRAPPED_ENV (variables ab, abc, x).
Oracle for the compiler-backed states (no IR): the complete strings enumerated directly from
the Env, as bytes; a token is allowed iff some complete string starts with the consumed
prefix followed by the token. Masks are compared bit by bit, reporting the differing ids.
Qwen tests need data/qwen2.5-coder-0.5b-instruct (scripts/fetch_tokenizer.sh) and
build/dump_tokenizer_info; they are skipped without them.
The Continuation tests run three times: with eager precomputation (the default) and, in the
classes at the end, without precomputation (...NoPrecompute) and with lazy shared results
(...Lazy).
"""

import itertools
import re
import unittest
from unittest import mock

from .compact import LoweringError, completion_query, optimize
from .evaluate import EvalError
from .execute import accepts, prepare
from .ir import Concat, Const, Env, Eq, ProjectText, Ref, Scan, TokenChar
from .mask import Continuation, VocabularyTrie, token_mask
from .relational import lower_relational
from .test_compact import AFTER_OPEN, AFTER_X_DOT, AFTER_X_DOT_A, BEFORE_WRAPPED, CHAIN, ENV, GRAMMAR, WRAPPED, WRAPPED_GRAMMAR
from .test_enter import IDENTIFIER, VARIABLES
from .test_execute import CONTEXT, FIXTURE_ENV, name1, name2, relation
from .vocabulary import DUMP_TOOL, QWEN_DIR, Vocabulary, load_qwen

EXAMPLE = Env(types={}, variables={"x": 1}, fields={(1, "ab"): 2, (1, "ax"): 3, (2, "cat"): 4})
WRAPPED_ENV = Env(types={}, variables={"ab": 1, "abc": 2, "x": 3}, fields={})
JOINED = ProjectText(relation(Ref("receiver"), Ref("target")), Concat((name1, Const("."), name2)))


def _name(text):
    return re.fullmatch(IDENTIFIER, text) is not None


def chains(env):
    return [f"{v}.{f1}.{f2}".encode() for v, t in env.variables.items() if _name(v)
            for (o1, f1), u in env.fields.items() if o1 == t and _name(f1)
            for (o2, f2), _ in env.fields.items() if o2 == u and _name(f2)]


def wrapped(env):
    return [f"({v})".encode() for v in env.variables if _name(v)]


def oracle(complete, prefix, data):
    return any(c.startswith(prefix + data) for c in complete)


def source(grammar, summaries, state, env):
    return Continuation(lower_relational(optimize(completion_query(grammar, summaries, state))), env)


STATES = [  # (name, grammar, summaries, state, env, complete strings, consumed prefix, alphabet)
    ("x. EXAMPLE", GRAMMAR, CHAIN, AFTER_X_DOT, EXAMPLE, chains(EXAMPLE), b"x.", b"abctx."),
    ("x. ENV", GRAMMAR, CHAIN, AFTER_X_DOT, ENV, chains(ENV), b"x.", b"abce."),
    ("x.a ENV", GRAMMAR, CHAIN, AFTER_X_DOT_A, ENV, chains(ENV), b"x.a", b"bcde."),
    ("wrapped start", WRAPPED_GRAMMAR, WRAPPED, BEFORE_WRAPPED, WRAPPED_ENV, wrapped(WRAPPED_ENV), b"", b"abcx()"),
    ("wrapped after (", WRAPPED_GRAMMAR, WRAPPED, AFTER_OPEN, WRAPPED_ENV, wrapped(WRAPPED_ENV), b"(", b"abcx()"),
]

# A synthetic vocabulary: sparse ids, two ids with the same bytes (5 and 6), a non-ASCII
# token, a stop id (30) and ids that are neither ordinary nor stop (0, 1, 4, 39).
SYNTHETIC = Vocabulary(40, (
    (2, b"a"), (3, b"x"), (5, b"ab"), (6, b"ab"), (7, b"ab."), (8, b"ab.c"), (9, b"ab.cat"),
    (10, b"ab.cats"), (11, b"ax"), (12, b"ax.c"), (13, b"abc"), (14, b"abcd"), (15, b"abcde.b"),
    (16, b"abcde.bcde"), (17, b"."), (18, b"b"), (19, b"\xc3\xa9"), (20, b"(ab"), (21, b"(x)"),
    (22, b"ab)"), (23, b"abc)"), (24, b"x)"), (25, b")"), (26, b"("), (27, b"zz"), (28, b"zzz"),
), stop=(30,))


def expected_mask(vocabulary, complete, prefix, can_stop=False):
    mask = [False] * vocabulary.size
    for token_id, data in vocabulary.ordinary:
        mask[token_id] = oracle(complete, prefix, data)
    for token_id in vocabulary.stop:
        mask[token_id] = can_stop
    return mask


class MaskAssertions(unittest.TestCase):
    def assertMask(self, actual, expected):
        """Bit by bit; a failure lists the differing ids (not a diff of two long lists)."""
        self.assertEqual(len(actual), len(expected))
        self.assertEqual([i for i, (a, e) in enumerate(zip(actual, expected)) if a != e], [])


class Recording(Continuation):
    """A Continuation that records every prefix it is asked about."""

    def __init__(self, *args):
        super().__init__(*args)
        self.asked = []

    def can_continue(self, data):
        self.asked.append(data)
        return super().can_continue(data)


class ExplicitLength(unittest.TestCase):
    def test_length_is_not_inferred_from_token_characters(self):
        prepared = prepare(Eq(Const("a"), Const("a")), ENV, {}, 3)  # folds to True: no TokenChar left
        self.assertEqual((prepared.check, prepared.length), (Const(True), 3))
        self.assertTrue(accepts(prepared, "abc"))
        with self.assertRaises(EvalError):
            accepts(prepared, "ab")

    def test_token_character_beyond_the_length(self):
        with self.assertRaises(LoweringError):
            prepare(Eq(TokenChar(3), Const(".")), ENV, {}, 3)

    def test_length_must_be_a_non_negative_integer(self):
        with self.assertRaises(LoweringError):
            prepare(Const(True), ENV, {}, -1)


class CanContinue(unittest.TestCase):
    def test_lengths_0_to_6_agree_with_oracle(self):
        for name, grammar, summaries, state, env, complete, prefix, alphabet in STATES:
            s = source(grammar, summaries, state, env)
            with self.subTest(name):
                accepted = 0
                for n in range(7):
                    for data in map(bytes, itertools.product(alphabet, repeat=n)):
                        expected = oracle(complete, prefix, data)
                        accepted += expected
                        self.assertEqual(s.can_continue(data), expected, data)
                self.assertGreater(accepted, 0)

    def test_short_token_while_the_rule_is_incomplete(self):
        s = source(GRAMMAR, CHAIN, AFTER_X_DOT, EXAMPLE)
        self.assertTrue(s.can_continue(b"a"))  # x.a: inside the first field name
        self.assertTrue(s.can_continue(b"ab."))  # x.ab.: the second name not started
        self.assertFalse(s.can_continue(b"ax."))  # type 3 has no fields

    def test_prepared_checks_cached_by_length(self):
        s = source(GRAMMAR, CHAIN, AFTER_X_DOT, EXAMPLE)
        for data in (b"a", b"ab", b"x", b"ab.c", b"ax.c"):
            s.can_continue(data)
        self.assertEqual(sorted(s._prepared), [1, 2, 4])
        first = s.prepared(4)
        s.can_continue(b"ab.z")
        self.assertIs(s.prepared(4), first)

    def test_non_ascii_bytes_are_rejected_by_ascii_text(self):
        self.assertFalse(source(GRAMMAR, CHAIN, AFTER_X_DOT, EXAMPLE).can_continue(b"\xc3\xa9"))

    def test_non_ascii_env_text_is_unsupported(self):
        env = Env(types={}, variables={"x": 1}, fields={(1, "é"): 2})
        with self.assertRaises(LoweringError):
            source(GRAMMAR, CHAIN, AFTER_X_DOT, env)


class JoinedFixture(MaskAssertions):
    TOKENS = [b"a", b"ab", b"ab.", b"ab.x", b"ab.y", b"ab.xy", b"ab.xyz", b"ac.y", b"ab!x"]
    MASK = [True, True, True, True, False, True, False, True, False]
    # ids 0..8: TOKENS; 9: b"ab" again (duplicate payload); 10: EOS; 11, 12: unused
    VOCABULARY = Vocabulary(13, tuple(enumerate(TOKENS)) + ((9, b"ab"),), stop=(10,))
    EXPECTED = MASK + [True, False, False, False]  # dup ab allowed; EOS: "" is not legal here

    def source(self):
        return Recording(JOINED, FIXTURE_ENV, CONTEXT)

    def test_explicit_mask_unpruned(self):
        self.assertMask(token_mask(self.source(), self.VOCABULARY), self.EXPECTED)

    def test_explicit_mask_pruned(self):
        self.assertMask(token_mask(self.source(), self.VOCABULARY, VocabularyTrie(self.VOCABULARY)), self.EXPECTED)

    def test_four_character_tokens_as_before(self):
        s = self.source()
        for token, expected in {"ab.x": True, "ab.y": False, "ac.y": True, "ab!x": False}.items():
            self.assertEqual(s.can_continue(token.encode()), expected, token)

    def test_terminal_nodes_with_children(self):
        trie = VocabularyTrie(self.VOCABULARY)
        node = trie.root
        for byte in b"ab":
            node = node[0][byte]
        self.assertEqual(node[1], [1, 9])  # ab: two ids, and children
        self.assertEqual(sorted(node[0]), [ord("!"), ord(".")])
        for byte in b".x":
            node = node[0][byte]
        self.assertEqual((node[1], sorted(node[0])), ([3], [ord("y")]))  # ab.x: one id, child y

    def test_pruning_skips_descendants_of_a_rejected_prefix(self):
        # ab! is rejected, so its descendant ab!x is never asked. ab.xyz is asked (and
        # rejected): its parent ab.xy is allowed.
        s = self.source()
        token_mask(s, self.VOCABULARY, VocabularyTrie(self.VOCABULARY))
        self.assertIn(b"ab!", s.asked)
        self.assertNotIn(b"ab!x", s.asked)
        self.assertIn(b"ab.xyz", s.asked)

    def test_rejected_subtree_is_not_asked(self):
        vocabulary = Vocabulary(8, ((1, b"z"), (2, b"zz"), (3, b"zzz"), (4, b"zq"), (5, b"a")))
        s = self.source()
        self.assertMask(token_mask(s, vocabulary, VocabularyTrie(vocabulary)), [False, False, False, False, False, True, False, False])
        self.assertEqual(sorted(s.asked), [b"", b"a", b"z"])  # zz, zzz, zq never asked
        s = self.source()
        token_mask(s, vocabulary)
        self.assertEqual(sorted(s.asked), [b"a", b"z", b"zq", b"zz", b"zzz"])


class Stop(MaskAssertions):
    VOCABULARY = Vocabulary(6, ((0, b"x"), (1, b"ab")), stop=(3, 4))  # 2 and 5 unused

    def test_eos_allowed_iff_the_empty_string_is_legal(self):
        done = ProjectText(Scan(VARIABLES, (Ref("receiver"), None)), Const(""))
        s = Continuation(done, FIXTURE_ENV, CONTEXT)
        self.assertTrue(s.can_stop())
        for trie in (None, VocabularyTrie(self.VOCABULARY)):
            self.assertMask(token_mask(s, self.VOCABULARY, trie), [False, False, False, True, True, False])

    def test_eos_denied_when_nothing_satisfies_the_relation(self):
        done = ProjectText(Scan(VARIABLES, (Ref("receiver"), None)), Const(""))
        s = Continuation(done, FIXTURE_ENV, {"receiver": "nobody"})
        self.assertFalse(s.can_stop())
        self.assertMask(token_mask(s, self.VOCABULARY), [False] * 6)

    def test_eos_denied_mid_program(self):
        self.assertFalse(source(GRAMMAR, CHAIN, AFTER_X_DOT, ENV).can_stop())
        self.assertFalse(Continuation(JOINED, FIXTURE_ENV, CONTEXT).can_stop())


class SyntheticMasks(MaskAssertions):
    def test_both_modes_agree_with_oracle(self):
        trie = VocabularyTrie(SYNTHETIC)
        for name, grammar, summaries, state, env, complete, prefix, _ in STATES:
            expected = expected_mask(SYNTHETIC, complete, prefix)
            with self.subTest(name):
                self.assertMask(token_mask(source(grammar, summaries, state, env), SYNTHETIC), expected)
                self.assertMask(token_mask(source(grammar, summaries, state, env), SYNTHETIC, trie), expected)

    def test_example_mask(self):
        mask = token_mask(source(GRAMMAR, CHAIN, AFTER_X_DOT, EXAMPLE), SYNTHETIC)
        self.assertEqual([i for i, m in enumerate(mask) if m], [2, 5, 6, 7, 8, 9])  # a, ab, ab, ab., ab.c, ab.cat

    def test_trie_reused_across_mask_calls(self):
        trie = VocabularyTrie(SYNTHETIC)
        before = repr(trie.root)
        for name, grammar, summaries, state, env, complete, prefix, _ in STATES + STATES:
            with self.subTest(name):
                self.assertMask(token_mask(source(grammar, summaries, state, env), SYNTHETIC, trie), expected_mask(SYNTHETIC, complete, prefix))
        self.assertEqual(repr(trie.root), before)  # mask calls never change the trie

    def test_trie_of_another_vocabulary_is_rejected(self):
        with self.assertRaises(ValueError):
            token_mask(source(GRAMMAR, CHAIN, AFTER_X_DOT, ENV), SYNTHETIC, VocabularyTrie(Stop.VOCABULARY))


@unittest.skipUnless((QWEN_DIR / "tokenizer.json").exists() and DUMP_TOOL.exists(), "Qwen tokenizer or build/dump_tokenizer_info missing")
class Qwen(MaskAssertions):
    @classmethod
    def setUpClass(cls):
        cls.vocabulary = load_qwen()
        cls.trie = VocabularyTrie(cls.vocabulary)

    def test_vocabulary(self):
        # As the C++ harness loads it: 151936 ids, 151663 ordinary, EOS 151643 and 151645
        # (151643 is also the pad id: a stop id, not padding); the rest are denied.
        self.assertEqual((self.vocabulary.size, len(self.vocabulary.ordinary), self.vocabulary.stop), (151936, 151663, (151643, 151645)))
        self.assertEqual(dict(self.vocabulary.ordinary)[284], b" =")  # "Ġ=" in tokenizer.json

    def test_both_modes_agree_with_oracle_on_every_bit(self):
        expected = expected_mask(self.vocabulary, chains(ENV), b"x.")
        self.assertMask(token_mask(source(GRAMMAR, CHAIN, AFTER_X_DOT, ENV), self.vocabulary), expected)
        self.assertMask(token_mask(source(GRAMMAR, CHAIN, AFTER_X_DOT, ENV), self.vocabulary, self.trie), expected)

    def test_pruned_agrees_with_oracle_on_other_states(self):
        for name, grammar, summaries, state, env, complete, prefix, _ in STATES:
            with self.subTest(name):
                mask = token_mask(source(grammar, summaries, state, env), self.vocabulary, self.trie)
                self.assertMask(mask, expected_mask(self.vocabulary, complete, prefix))


# The same tests without precomputation (the existing path) and with lazy shared results


class _NoPrecompute:
    MODE = "off"

    def setUp(self):
        patcher = mock.patch.object(Continuation, "default_precompute", self.MODE)
        patcher.start()
        self.addCleanup(patcher.stop)
        super().setUp()


class _Lazy(_NoPrecompute):
    MODE = "lazy"


class CanContinueNoPrecompute(_NoPrecompute, CanContinue):
    pass


class JoinedFixtureNoPrecompute(_NoPrecompute, JoinedFixture):
    pass


class StopNoPrecompute(_NoPrecompute, Stop):
    pass


class SyntheticMasksNoPrecompute(_NoPrecompute, SyntheticMasks):
    pass


class QwenNoPrecompute(_NoPrecompute, Qwen):
    pass


class CanContinueLazy(_Lazy, CanContinue):
    pass


class JoinedFixtureLazy(_Lazy, JoinedFixture):
    pass


class StopLazy(_Lazy, Stop):
    pass


class SyntheticMasksLazy(_Lazy, SyntheticMasks):
    pass


class QwenLazy(_Lazy, Qwen):
    pass


if __name__ == "__main__":
    unittest.main()
