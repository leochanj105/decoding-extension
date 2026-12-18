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

Bytes. Executor token character i is chr(data[i]): the latin-1 decoding, a lossless
one-to-one map between bytes and the characters U+0000..U+00FF, so lengths, trie edges and
executor inputs all count bytes. Comparing these characters with the query's and the Env's
strings equals comparing bytes only when those strings are ASCII, so the Continuation
rejects non-ASCII text there (LoweringError). Patterns are matched one byte at a time.
"""

import time

from .compact import LoweringError
from .execute import accepts, prepare
from .ir import Const, Eq, Match, NonEmpty, ProjectText, Select, TokenChar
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

    def __init__(self, query, env, context=None):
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

    def prepared(self, length):
        if length not in self._prepared:
            start = time.perf_counter()
            check = token_check(self.query, tuple(TokenChar(i) for i in range(length)))
            self._prepared[length] = prepare(check, self.env, self.context, length)
            self.prepare_seconds += time.perf_counter() - start
        return self._prepared[length]

    def can_continue(self, data):
        self.calls += 1
        return accepts(self.prepared(len(data)), data.decode("latin-1"))

    def can_stop(self):
        if self._stop is None:
            start = time.perf_counter()
            check = NonEmpty(Select(self.query.relation, Eq(self.query.text, Const(""))))
            self._stop = prepare(check, self.env, self.context, 0)
            self.prepare_seconds += time.perf_counter() - start
        return accepts(self._stop, "")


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
