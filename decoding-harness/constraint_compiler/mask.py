"""Token masks for one fixed parser state, from its residual-language query
ProjectText(R, text) and the direct relational evaluator (execute.py).

    source = Continuation(query, env, context)
    source.can_continue(data)    some suffix completes `data` into a string the query permits
                                 (a short token may be allowed while a rule is incomplete)
    source.can_stop()            the program can stop here: NonEmpty(Select(R, text == ""))
    token_mask(source, vocabulary, trie=None)

token_mask follows the special-token policy of vocabulary.py: an ordinary id is allowed iff
can_continue(its decoded bytes); a stop id iff can_stop(); every other id stays False.
Unpruned (trie=None, the correctness baseline): one can_continue per ordinary token, written
by id. Pruned (a VocabularyTrie of the same vocabulary): depth first from the root,
    visit(node, prefix): if not can_continue(prefix): return   (the subtree stays False)
                         allow node's ids; visit each child with prefix + its byte
which is exact: if no suffix completes p, none completes an extension of p.

can_continue(data) evaluates relational.token_check(query, (TokenChar(0), ..., TokenChar(n-1)))
with n = len(data), on the whole byte sequence at once; the prepared check for each length is
built once per Continuation (its query, Env and context) and kept.

Precomputation (precompute.py), precompute = "off" | "lazy" | "eager" (the default; True and
False mean "eager" and "off"). With "lazy" or "eager", the token-independent relational
subtrees shown safe to evaluate eagerly get one cache each, shared by every prepared length
and the EOS check of this Continuation (complete records, so correlations between columns
are kept); token checks are built from the query with those subtrees marked as boundaries.
"eager" produces all their records at construction; "lazy" produces records only when a
check reads past the buffered ones, resuming the same producer. A check whose predicates
over a boundary are not shown to be error-free is built from the original query with fresh
caches, as with "off" (the existing path: fresh caches per prepared check). Nothing is
reused across Continuations, so a changed Env or context gets fresh results.

Bytes. Executor token character i is chr(data[i]): the latin-1 decoding, a lossless
one-to-one map between bytes and the characters U+0000..U+00FF, so lengths, trie edges and
executor inputs all count bytes. Comparing these characters with the query's and the Env's
strings equals comparing bytes only when those strings are ASCII, so the Continuation
rejects non-ASCII text there (LoweringError). Patterns are matched one byte at a time.
"""

import time

from .compact import LoweringError
from .execute import _specialize, accepts, prepare
from .ir import Const, Eq, Match, NonEmpty, ProjectText, Select, TokenChar
from .precompute import precompute as precompute_relations
from .relational import token_check


def _is_ascii(value):
    if isinstance(value, str):
        return value.isascii()
    if isinstance(value, tuple):
        return all(_is_ascii(v) for v in value)
    return True


def _strings(expr):
    """The string constants and regex patterns in `expr`."""
    if isinstance(expr, Const):
        yield expr.value
    elif isinstance(expr, tuple):
        for item in expr:
            yield from _strings(item)
    elif hasattr(expr, "__dataclass_fields__"):
        if isinstance(expr, Match):
            yield expr.pattern
        for name in expr.__dataclass_fields__:
            yield from _strings(getattr(expr, name))


class Continuation:
    """can_continue and can_stop for one fixed parser state."""

    default_precompute = "eager"  # used when the precompute argument is None
    MODES = {"off": "off", "lazy": "lazy", "eager": "eager", False: "off", True: "eager"}

    def __init__(self, query, env, context=None, precompute=None):
        if not isinstance(query, ProjectText):
            raise LoweringError(f"not a residual-language query (ProjectText): {query!r}")
        context = dict(context or {})
        tables = [getattr(env, name) for name in ("types", "variables", "fields")]
        texts = list(_strings(query)) + list(context.values()) + [x for t in tables for kv in t.items() for x in kv]
        bad = [x for x in texts if not _is_ascii(x)]
        if bad:
            raise LoweringError(f"byte-level matching needs ASCII text; found {bad[:3]!r}")
        self.query, self.env, self.context = query, env, context
        self._prepared = {}  # token length -> Prepared
        self._stop = None
        self.calls = 0  # can_continue evaluations
        self.prepare_seconds = 0.0  # time spent building and preparing checks (for reports)
        self.precompute = self.MODES[self.default_precompute if precompute is None else precompute]
        self.shared = {}  # relation -> execute.Cache, shared by the checks that use boundaries
        self.precomputed = None
        self.precompute_seconds = 0.0
        if self.precompute != "off":
            start = time.perf_counter()
            self.precomputed = precompute_relations(query, env, self.context, self.shared, self.precompute == "eager")
            self.precompute_seconds = time.perf_counter() - start

    def _prepare(self, build, length):
        """`build(query)` -> a check; prepared from the bounded query when allowed."""
        pre = self.precomputed
        if pre is not None and pre.query is not None:
            check = build(pre.query)
            if pre.uses_boundaries(check):
                return prepare(check, self.env, self.context, length, self.shared)
        return prepare(build(self.query), self.env, self.context, length)

    def prepared(self, length):
        if length not in self._prepared:
            start = time.perf_counter()
            w = tuple(TokenChar(i) for i in range(length))
            self._prepared[length] = self._prepare(lambda q: token_check(q, w), length)
            self.prepare_seconds += time.perf_counter() - start
        return self._prepared[length]

    def can_continue(self, data):
        self.calls += 1
        return accepts(self.prepared(len(data)), data.decode("latin-1"))

    def can_stop(self):
        if self._stop is None:
            start = time.perf_counter()
            self._stop = self._prepare(lambda q: NonEmpty(Select(q.relation, Eq(q.text, Const("")))), 0)
            self.prepare_seconds += time.perf_counter() - start
        return accepts(self._stop, "")

    def caches(self):
        """Every cache this Continuation holds, each once (shared caches are not repeated)."""
        seen = {}
        prepared = [p for p in list(self._prepared.values()) + [self._stop] if p is not None]
        for caches in [self.shared] + [p.caches for p in prepared]:
            for cache in caches.values():
                seen.setdefault(id(cache), cache)
        return list(seen.values())

    def materialized(self):
        """(records produced so far, exhausted) for each boundary's shared cache."""
        if self.precomputed is None:
            return []
        caches = [self.shared[_specialize(s, self.context, 0)] for s in self.precomputed.proven]
        return [(len(c.buffer), c.exhausted) for c in caches]

    def materialized_rows(self):
        return sum(rows for rows, _ in self.materialized())


class VocabularyTrie:
    """A byte trie over a vocabulary's ordinary tokens, built once and reused across mask
    calls. A node is [children: byte -> node, ids ending here]; every id is kept, including
    several ids with the same bytes, and a node may have both ids and children."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.root = [{}, []]
        for token_id, data in vocabulary.ordinary:
            node = self.root
            for byte in data:
                node = node[0].setdefault(byte, [{}, []])
            node[1].append(token_id)


def token_mask(source, vocabulary, trie=None):
    mask = [False] * vocabulary.size
    if trie is None:
        for token_id, data in vocabulary.ordinary:
            mask[token_id] = source.can_continue(data)
    else:
        if trie.vocabulary is not vocabulary:
            raise ValueError("the trie was built for another vocabulary")
        stack = [(trie.root, b"")]
        while stack:
            node, prefix = stack.pop()
            if not source.can_continue(prefix):
                continue  # this node and all its descendants stay False
            for token_id in node[1]:
                mask[token_id] = True
            for byte, child in node[0].items():
                stack.append((child, prefix + bytes((byte,))))
    if vocabulary.stop:
        stop = source.can_stop()
        for token_id in vocabulary.stop:
            mask[token_id] = stop
    return mask
