"""Token plans: next-token constraints on the relational source IR (source.py), compiled per
symbolic path before any token text is known, from the cursors, scoped facts and prefix queries
of requirements.py.

    plan = compile_token_plan(grammar, cursors)     # start configurations; nothing consumed
    paths = compile_paths(plan, n)                  # every path of n more characters, each with
                                                    # its complete constraint (no text, no Env)
    residual = advance(plan, token, evaluator)      # the input so far bound; live nodes are the
                                                    # surviving original nodes; the token is
                                                    # allowed iff residual.live is non-empty
    residual.eos(evaluator)                         # EOS allowed after the token
    advance(residual, next_token, evaluator)        # binds the next input positions
    partial_eval(residual, path)                    # a compiled path with the known input bound

Adapted from next_token.py: the enter/scan/complete transitions, literal offsets and each
path's trace and end state are kept; the fixed-length DFS of enumerate_token is replaced by a
shared, lazily expanded graph, and the legacy leaf facts, SummaryCompiler and prefixify by
requirements.py (child requirements, facts renamed apart, completion summaries).
next_token.py, relational.py, mask.py and their callers are unchanged.

Configurations. A configuration is a requirements.Cursor: one production occurrence per
frame, the root first through `continuation`, with its matched-prefix facts and partial text.
A frame waiting for a child keeps its full state, so caller and signature correlations stay
in the stack until the child completes.

Nodes and edges. A Node is one configuration at token position `depth` (characters of the
current token consumed before it). Its edges are computed once, on first use (PlanStore.edges):
    enter      before a child rule reference: one edge per alternative; the child cursor
               carries child_requirement as its requirement and the parent as continuation
    complete   at the end of a child: requirements.complete_child (the child's actual facts
               join its parent only)
    finish     inside a lexical item: the item ends here; fact capture = the text so far
    scan       consumes one character: the next character of literal text, or one more
               character of a lexical item
    layout     consumes one layout character at a token boundary (before literal text, before
               a lexical item, or after the root's end); the configuration is unchanged
enter, complete and finish consume nothing; scan and layout consume one character. A node is
scan-ready if it is inside or before a token (literal text or a lexical item) or is the
finished root; every other node only has consuming-nothing edges. A token may end at any
scan-ready node: token boundaries force neither lexical nor grammar completion.

Symbolic text. Characters of the input are never enumerated: w is the whole input consumed
since the plan's start nodes, and a node's depth is its absolute position in w. Text taken
from the input is the term TokenText(base, i, j) = base + w[i:j] (base: text before the start
nodes, from a concrete partial cursor). Partial lexical text and captured facts hold such
terms, so nodes reached by inputs of the same shape are the same node. Guards are token-only conditions on
edges:
    c_i = "x"                     CharIs: character i of w is "x" (literal text)
    layout(c_i)                   IsLayout: character i of w is a layout character
    prefix[L](t)                  LexicalPrefix: t can still be extended to a token of L
                                  (needs the `regex` package; without it the guard holds and
                                  the relational query decides)
    match[L](t)                   LexicalMatch: t is a token of L (pattern, not reserved)

Compiled paths (compile_paths(plan, n)). A path is a sequence of edges from a live node that
consumes exactly n characters and ends at a scan-ready node (trailing consuming-nothing edges
included). Its CompiledPath holds
    trace, guards   the edges and the conjunction of their guards (character/lexical part)
    end             the symbolic end node: the continuation, expanded lazily on later use
    query           prefix_query(end, COMPLETE): every frame's matched facts (with w[i:j]
                    terms), constraints, domain guards and remaining completions, and the
                    root's requirement; for a partial lexical item Lexeme[L](t) and
                    StartsWith(t, base + w[i:j])
    stop            prefix_query(end, STOP) (EOS); None inside a lexical item or literal text
                    (the path that finishes the item covers EOS there)
constraint(w, E) = guards(w) and query(w, E) is non-empty. The Env is not part of the
constraint: the query refers to Env relations, which an Evaluator reads. The per-length index
(PlanStore.reach: node, remaining characters -> the edges that still lead to an end node) and
the per-node queries (PlanStore.compiled) are built once and shared by every plan of the store;
nodes beyond length n stay unexpanded until a longer token asks for them. A query that
prefix_query cannot express (Unsupported, e.g. a partial capture of a group other than 0) is
recorded and raised only if a token reaches that path.

Residual plans and binding. A TokenPlan is (store, text, live): text = w[0:k] is the known
input, and the live nodes are original symbolic nodes at depth k, each with one trace (its
original edges). No configuration is rebuilt after a token: the live nodes keep their scoped
facts, requirements and stacks, with w[0:k] bound only when a condition is evaluated.
bind(x, text) binds exactly the known characters: a TokenText inside w[0:k] becomes its text
(or the Constant of its capture), one that starts before k and ends after it keeps its unbound
part symbolic (base + known characters, start k), and one after k is unchanged. Missing input
never becomes "". bind_query then decides ground equalities, StartsWith and Lexeme atoms
(true: removed; false: the query is None), and keeps every other atom, unchanged ones as the
same objects. partial_eval(plan, path) does the same for a compiled path's guards and queries.
Different candidates are different residuals with their own text over the same nodes.

advance(plan, token, evaluator). The token binds w[k:k+m] (m = len(token)). From the live
nodes it walks the compiled index of m characters (store.index: extended only where not yet
compiled), taking the edges whose guards hold; at each end node at depth k+m, the saved COMPLETE
query of that node, bound and simplified, is evaluated by the evaluator (cached per bound
query). The surviving end nodes are the new live nodes. residual.eos binds the saved STOP queries
of the end nodes reached from the live nodes with no more input (finish, complete and enter
edges), so a start plan inside a lexical item counts the finished item.
advance(advance(p, a), b) and advance(p, a + b) reach the same live nodes, so viability, EOS
and every later continuation agree.

Reuse and caching. A PlanStore (one per grammar) interns nodes by (configuration, depth) and
keeps their edges, index entries and queries; stats counts nodes, expansions, transitions
(enter/complete constructions) and prefix_queries. Paths compiled once serve every token and
every residual that reaches them: compiling lengths up to n from the start nodes compiles every
boundary up to n, so tokens consumed within that region add no node, expansion or query. The
structure depends only on the grammar and the cursors (requirements included); results
depending on an Env are kept by an Evaluator, one per (grammar, Env); RelEnv is immutable, so
they stay valid for the Evaluator's lifetime. Since depths are absolute, the same
configuration at two input positions is two nodes.

Cost. The number of symbolic nodes within n characters grows with the grammar's branching: on
the field chain (test_requirements.CHAIN) 63 at n = 4 and 739 at n = 8; on the expression
grammar (test_equation_solver.EXPR) 731 at n = 4 and 55195 at n = 8 (about 3x per character).

Supported fragment (compile_token_plan raises Unsupported otherwise): consumption-guarded
grammars (no rule reaches itself through items that can all be empty: checked statically),
and a layout pattern that is empty or one repeated single-character class (e.g. \\s*).
Layout may occur before, between and after tokens.
"""

import re
from collections import Counter
from dataclasses import dataclass, fields, replace
from typing import Any

from .equations import Apply, Branch, InDomain, Lexeme, PureRelation, StartsWith, Unsupported, format_branch
from .requirements import (
    COMPLETE, STOP, Cursor, child_requirement, complete_child, evaluate_query, frames, prefix_query, summaries,
)
from .source import Cons, Constant, Equal, LexicalRule, LiteralText, Nil, RuleRef, SourceError, Variable

try:  # partial regex matching: used only to prune lexical prefixes early
    import regex as _regex
except ImportError:  # pragma: no cover
    _regex = None


@dataclass(frozen=True)
class TokenText:
    """base + w[start:end], w the input since the plan's start nodes. With `lexical` (a LexicalRule), the term
    denotes that rule's capture of the text (a fact's value); otherwise the raw text."""

    base: str
    start: int
    end: int
    lexical: Any = None

    def raw(self, text):
        return self.base + text[self.start:self.end]


@dataclass(frozen=True)
class CharIs:
    index: int
    char: str


@dataclass(frozen=True)
class IsLayout:
    index: int


@dataclass(frozen=True)
class LexicalPrefix:
    lexical: Any
    text: TokenText


@dataclass(frozen=True)
class LexicalMatch:
    lexical: Any
    text: TokenText


@dataclass(frozen=True, eq=False)
class Edge:
    kind: str  # "enter", "complete", "finish" (consume nothing); "scan", "layout" (one character)
    label: str  # enter: rule#alternative; complete/finish: the rule; scan: the literal character or ""
    guards: tuple
    target: Any  # Node

    @property
    def consumed(self):
        return 1 if self.kind in ("scan", "layout") else 0


class Node:
    """One configuration at token position `depth`; `edges` is None until expanded."""

    __slots__ = ("config", "depth", "id", "edges")

    def __init__(self, config, depth, id_):
        self.config, self.depth, self.id, self.edges = config, depth, id_, None

    def __repr__(self):
        return f"Node(N{self.id}, depth={self.depth})"


@dataclass(frozen=True, eq=False)
class Live:
    """An original symbolic node at the residual's boundary, with one trace reaching it."""

    node: Any  # Node
    trace: tuple = ()  # Edges from a start node of the compiled plan


@dataclass(frozen=True, eq=False)
class TokenPlan:
    """A plan after `text` = w[0:k] (the input since the start nodes; k = len(text)): the live
    nodes are original symbolic nodes at depth k, with w[0:k] bound and later input unbound."""

    store: Any  # PlanStore
    text: str
    live: tuple  # Live

    @property
    def nodes(self):
        return tuple(l.node for l in self.live)

    def eos(self, evaluator):
        """Whether the input may end here: the saved STOP queries, bound, of the end nodes
        reached from the live nodes with no more input (finish, complete and enter edges; e.g.
        finishing a partial lexical item)."""
        return any(evaluator.query(_reached(bind_query(self.store.queries(node)[1], self.text, self.store.grammar)))
                   for node, _ in _ends(self.store, self.live, self.text))


@dataclass(frozen=True, eq=False)
class CompiledPath:
    """One symbolic path (see the module docstring): constraint(w, E) = all guards hold and
    `query` is non-empty; `end` is the continuation."""

    trace: tuple  # Edges
    end: Any  # Node (symbolic)
    guards: tuple
    query: Any  # Branch with TokenText terms, None (impossible) or Deferred
    stop: Any  # the same for EOS


@dataclass(frozen=True)
class Deferred:
    """A query prefix_query could not express; raised if a token reaches its path."""

    error: Exception


class PlanStore:
    """Interned nodes and their edges for one grammar (structure only: no Env)."""

    def __init__(self, grammar):
        _check_consumption_guarded(grammar)
        self.grammar = grammar
        self.layout = _layout_char(grammar)
        self.nodes = {}  # (config, depth) -> Node
        self.reach = {}  # (node, remaining characters) -> (edges leading to an end node, node is an end node)
        self.compiled = {}  # end node -> (COMPLETE query, STOP query), TokenText symbolic
        self.stats = Counter()  # nodes, expansions, transitions, prefix_queries

    def node(self, config, depth):
        key = (config, depth)
        found = self.nodes.get(key)
        if found is None:
            found = self.nodes[key] = Node(config, depth, len(self.nodes))
            self.stats["nodes"] += 1
        return found

    def edges(self, node):
        if node.edges is None:
            node.edges = self._expand(node.config, node.depth)
            self.stats["expansions"] += 1
        return node.edges

    def holds(self, guard, text):
        """Whether `guard` holds when w = text (every character it reads is in `text`)."""
        return self.bind_guard(guard, text) is True

    def bind_guard(self, guard, text):
        """`guard` with w[0:len(text)] = text known: True, False, or the guard with only its
        unbound characters left symbolic."""
        k = len(text)
        if isinstance(guard, CharIs):
            return guard if guard.index >= k else text[guard.index] == guard.char
        if isinstance(guard, IsLayout):
            return guard if guard.index >= k else self.layout.fullmatch(text[guard.index]) is not None
        t = guard.text
        if t.end <= k:
            raw = t.raw(text)
            return _can_extend(guard.lexical, raw) if isinstance(guard, LexicalPrefix) else guard.lexical.capture(raw) is not None
        if t.start >= k:
            return guard
        known = _bind_text(t, text)
        if isinstance(guard, LexicalPrefix) and not _can_extend(guard.lexical, known.base):
            return False
        return replace(guard, text=known)

    # Compilation by length

    def index(self, node, remaining):
        """(edges of `node` from which an end node is reachable with exactly `remaining` more
        characters, whether `node` itself is an end node); compiles the end nodes' queries."""
        key = (node, remaining)
        found = self.reach.get(key)
        if found is None:
            end = remaining == 0 and _scan_ready(self.grammar, node.config)
            edges = tuple(e for e in self.edges(node) if e.consumed <= remaining and self._live(e.target, remaining - e.consumed))
            found = self.reach[key] = (edges, end)
            if end:
                self.queries(node)
        return found

    def _live(self, node, remaining):
        edges, end = self.index(node, remaining)
        return end or bool(edges)

    def queries(self, node):
        """(COMPLETE, STOP) prefix queries of an end node, compiled once."""
        found = self.compiled.get(node)
        if found is None:
            found = self.compiled[node] = (self._query(node.config, COMPLETE), self._query(node.config, STOP))
        return found

    def _query(self, cursor, mode):
        if mode == STOP and cursor.partial is not None:
            return None  # an unfinished literal cannot stop; a lexical item stops on its finish path
        self.stats["prefix_queries"] += 1
        try:
            return prefix_query(self.grammar, cursor, mode)
        except Unsupported as error:
            return Deferred(error)

    # Expansion (the transitions of next_token.successors on the new IR)

    def _expand(self, c, d):
        grammar, body = self.grammar, c.production.body
        if c.partial is not None:
            item = body[c.position]
            if isinstance(item, LiteralText):
                return (self._literal(c, item, c.partial, d),)
            lexical = grammar.signature(item.rule)
            text = c.partial if isinstance(c.partial, TokenText) else TokenText(c.partial, d, d)
            longer = replace(text, end=text.end + 1)
            scan = Edge("scan", "", (LexicalPrefix(lexical, longer),), self.node(replace(c, partial=longer), d + 1))
            return (scan,) + self._finish(c, item, lexical, c.partial, d)
        if c.position == len(body):
            if c.continuation is None:  # the finished root
                return self._layout(c, d)
            self.stats["transitions"] += 1
            return (Edge("complete", c.production.rule, (), self.node(complete_child(grammar, c), d)),)
        item = body[c.position]
        if isinstance(item, LiteralText):
            return (self._literal(c, item, "", d),) + self._layout(c, d)
        callee = grammar.signature(item.rule)
        if isinstance(callee, LexicalRule):
            first = TokenText("", d, d + 1)
            edges = (Edge("scan", "", (LexicalPrefix(callee, first),), self.node(replace(c, partial=first), d + 1)),)
            if callee.capture("") is not None:  # the item may be empty
                edges += self._finish(c, item, callee, "", d)
            return edges + self._layout(c, d)
        requirement = child_requirement(grammar, c)
        self.stats["transitions"] += 1
        return tuple(Edge("enter", f"{item.rule}#{i}", (), self.node(Cursor(alt, 0, (), requirement, c), d))
                     for i, alt in enumerate(grammar.alternatives(item.rule)))

    def _literal(self, c, item, scanned, d):
        char = item.text[len(scanned)]
        now = scanned + char
        target = replace(c, position=c.position + 1, partial=None) if now == item.text else replace(c, partial=now)
        return Edge("scan", char, (CharIs(d, char),), self.node(target, d + 1))

    def _finish(self, c, item, lexical, partial, d):
        if isinstance(partial, TokenText):
            guards, value = (LexicalMatch(lexical, partial),), replace(partial, lexical=lexical)
        else:
            capture = lexical.capture(partial)
            if capture is None:
                return ()
            guards, value = (), Constant(capture, lexical.kind)
        done = replace(c, position=c.position + 1, facts=c.facts + (Equal(item.args[0], value),), partial=None)
        return (Edge("finish", lexical.name, guards, self.node(done, d)),)

    def _layout(self, c, d):
        return () if self.layout is None else (Edge("layout", "", (IsLayout(d),), self.node(c, d + 1)),)


# The three operations


def compile_token_plan(grammar, cursors, store=None):
    """The plan whose start nodes are `cursors` (alternative configurations, combined with OR).
    `store`: a PlanStore of the same grammar to share nodes with, or None for a new one."""
    store = PlanStore(grammar) if store is None else store
    if store.grammar is not grammar:
        raise SourceError("the plan store belongs to a different grammar")
    for cursor in cursors:
        for frame in frames(cursor):
            if frame.production not in grammar.productions:
                raise SourceError(f"a cursor's production of {frame.production.rule!r} is not in the grammar")
            if isinstance(frame.partial, TokenText):
                raise SourceError("a cursor's partial text must be concrete")
            item = frame.production.body[frame.position] if frame.position < len(frame.production.body) else None
            if isinstance(item, LiteralText) and frame.partial is not None and not (
                    0 < len(frame.partial) < len(item.text) and item.text.startswith(frame.partial)):
                raise SourceError(f"partial {frame.partial!r} is not a proper prefix of literal {item.text!r}")
    return TokenPlan(store, "", tuple(Live(n) for n in dict.fromkeys(store.node(c, 0) for c in cursors)))


def compile_paths(plan, length):
    """Every symbolic path of `length` more characters from the plan's live nodes, with its
    complete constraint (CompiledPath), compiled before the characters are known (the guards
    and queries are the saved, unbound ones; see partial_eval). The index is kept in the
    store; the returned tuple is built on each call (for inspection)."""
    store, out = plan.store, []

    def visit(node, remaining, trace, guards):
        edges, end = store.index(node, remaining)
        if end:
            out.append(CompiledPath(trace, node, guards, *store.queries(node)))
        for edge in edges:
            visit(edge.target, remaining - edge.consumed, trace + (edge,), guards + edge.guards)

    for live in plan.live:
        visit(live.node, length, live.trace, ())
    return tuple(out)


def partial_eval(plan, path):
    """`path` with the plan's known input w[0:k] bound: decided guards removed, ground
    conditions simplified, unchanged subterms shared; None if a condition is false. Unbound
    characters (index >= k) stay symbolic; the end node is the same original node."""
    store, guards = plan.store, []
    for guard in path.guards:
        bound = store.bind_guard(guard, plan.text)
        if bound is False:
            return None
        if bound is not True:
            guards.append(bound)
    query = bind_query(path.query, plan.text, store.grammar)
    if query is None:
        return None
    return CompiledPath(path.trace, path.end, tuple(guards), query, bind_query(path.stop, plan.text, store.grammar))


def advance(plan, token, evaluator):
    """The plan after `token`: the compiled paths from the live nodes whose guards hold for
    the token's characters (w[k:k+len(token)]) and whose saved query at the new boundary,
    bound, is non-empty. Their end nodes (original nodes) are the new live nodes."""
    store, text = plan.store, plan.text + token
    return TokenPlan(store, text, tuple(
        Live(node, trace) for node, trace in _ends(store, plan.live, text)
        if evaluator.query(_reached(bind_query(store.queries(node)[0], text, store.grammar)))))


class Evaluator:
    """Evaluates queries without token terms for one grammar and Env, caching each query's
    result (valid for the Evaluator's lifetime: RelEnv is immutable)."""

    def __init__(self, grammar, env):
        self.grammar, self.env = grammar, env
        self.relations = summaries(grammar, env)
        self.results = {}
        self.stats = Counter()  # evaluated, cached

    def query(self, query):
        """Whether `query` (a Branch, or None: impossible) is non-empty."""
        if query is None:
            return False
        if query in self.results:
            self.stats["cached"] += 1
        else:
            self.stats["evaluated"] += 1
            self.results[query] = bool(evaluate_query(query, self.grammar, self.env, self.relations))
        return self.results[query]


# Helpers


def _ends(store, live, text):
    """(end node at depth len(text), one trace) for each end node reachable from the live
    nodes (at depth <= len(text)) by edges whose guards hold for w = text."""
    n = len(text)
    reached, work = {}, []
    for l in live:
        if l.node not in reached:
            reached[l.node] = l.trace
            work.append(l.node)
    while work:  # depth first over the index; a node is reached with one trace
        node = work.pop()
        for edge in store.index(node, n - node.depth)[0]:
            if edge.target not in reached and all(store.holds(g, text) for g in edge.guards):
                reached[edge.target] = reached[node] + (edge,)
                work.append(edge.target)
    return [(node, trace) for node, trace in reached.items() if node.depth == n and store.reach[(node, 0)][1]]


def _scan_ready(grammar, c):
    body = c.production.body
    if c.partial is not None:
        return True
    if c.position == len(body):
        return c.continuation is None
    item = body[c.position]
    return isinstance(item, LiteralText) or isinstance(grammar.signature(item.rule), LexicalRule)


_TERMS = (Cursor, Branch, Apply, Equal, InDomain, StartsWith, Cons)
_NO_CAPTURE = object()  # the capture of a fully bound text its lexical rule rejects


def _bind_text(t, text):
    """TokenText `t` with w[0:len(text)] = text known: its text (raw) or capture (Constant)
    if fully bound; else the same term with the bound characters moved into its base."""
    k = len(text)
    if t.end <= k:
        raw = t.raw(text)
        if t.lexical is None:
            return raw
        capture = t.lexical.capture(raw)
        return _NO_CAPTURE if capture is None else Constant(capture, t.lexical.kind)
    if t.start >= k:
        return t
    return replace(t, base=t.base + text[t.start:k], start=k)


def bind(x, text):
    """A term, atom, query or configuration with w[0:len(text)] = text bound; unbound
    characters stay symbolic (never ""). Unchanged subterms are returned as the same objects."""
    if isinstance(x, TokenText):
        return _bind_text(x, text)
    if isinstance(x, tuple):
        items = tuple(bind(i, text) for i in x)
        return x if all(a is b for a, b in zip(items, x)) else items
    if isinstance(x, _TERMS):
        changed = {}
        for f in fields(x):
            if f.name != "production":
                old = getattr(x, f.name)
                new = bind(old, text)
                if new is not old:
                    changed[f.name] = new
        return replace(x, **changed) if changed else x
    return x


def bind_query(query, text, grammar):
    """A compiled query with w[0:len(text)] bound, then simplified: ground equalities,
    StartsWith and Lexeme atoms are decided (true: removed; false: None); every other atom is
    kept, unchanged ones as the same objects. None and Deferred are returned as they are."""
    if query is None or isinstance(query, Deferred):
        return query
    bound = bind(query, text)
    if bound is query:
        return query
    atoms = []
    for atom in bound.atoms:
        decided = _decide(atom, grammar)
        if decided is False:
            return None
        if decided is None:
            atoms.append(atom)
    return replace(bound, atoms=tuple(atoms)) if len(atoms) < len(bound.atoms) else bound


def _decide(atom, grammar):
    """True or False for an atom whose terms are ground; None otherwise (left to the evaluator)."""
    if isinstance(atom, Equal):
        left, right = _ground(atom.left), _ground(atom.right)
        if _NO_CAPTURE in (left, right):
            return False
        return None if _UNKNOWN in (left, right) else left == right
    if isinstance(atom, StartsWith) and isinstance(atom.prefix, str):
        value = _ground(atom.term)
        return None if value is _UNKNOWN else (value is not _NO_CAPTURE and isinstance(value, str)
                                               and value.startswith(atom.prefix))
    if isinstance(atom, Apply) and isinstance(atom.relation, Lexeme):
        value = _ground(atom.args[0])
        if value is _UNKNOWN:
            return None
        return value is not _NO_CAPTURE and isinstance(value, str) and grammar.signature(atom.relation.rule).capture(value) == value
    if isinstance(atom, Apply) and any(t is _NO_CAPTURE for t in atom.args):
        return False
    return None


_UNKNOWN = object()


def _ground(term):
    if term is _NO_CAPTURE:
        return _NO_CAPTURE
    if isinstance(term, Constant):
        return term.value
    if isinstance(term, Nil):
        return ()
    if isinstance(term, Cons):
        head, tail = _ground(term.head), _ground(term.tail)
        if _UNKNOWN in (head, tail) or _NO_CAPTURE in (head, tail) or not isinstance(tail, tuple):
            return _UNKNOWN
        return (head,) + tail
    return _UNKNOWN


def _reached(query):
    """A query a token has reached: a Deferred one raises its error now."""
    if isinstance(query, Deferred):
        raise query.error
    return query


_LAYOUT = re.compile(r"(\\[sSdDwW]|\[(?:\\.|[^\]\\])+\]|[^\\\[\]().*+?{}|^$])\*")


def _layout_char(grammar):
    """A compiled single-character pattern, or None for the empty layout."""
    if grammar.layout == "":
        return None
    m = _LAYOUT.fullmatch(grammar.layout)
    if m is None:
        raise Unsupported(f"layout {grammar.layout!r}: only the empty layout or one repeated single-character "
                          "class (e.g. \\s*) is supported")
    return re.compile(m.group(1))


def _can_extend(lexical, text):
    if _regex is None:
        return True
    return _regex.fullmatch(lexical.pattern, text, partial=True) is not None


def _check_consumption_guarded(grammar):
    """Unsupported if some rule reaches itself through items that can all be empty (left
    recursion): then expansion without consuming a character would not terminate."""
    nullable, changed = set(), True

    def can_be_empty(item):
        if isinstance(item, LiteralText):
            return False
        callee = grammar.signature(item.rule)
        return callee.capture("") is not None if isinstance(callee, LexicalRule) else item.rule in nullable

    while changed:
        changed = False
        for p in grammar.productions:
            if p.rule not in nullable and all(can_be_empty(i) for i in p.body):
                nullable.add(p.rule)
                changed = True
    first = {s.name: [] for s in grammar.signatures}
    for p in grammar.productions:
        for item in p.body:
            if isinstance(item, RuleRef) and not isinstance(grammar.signature(item.rule), LexicalRule):
                first[p.rule].append(item.rule)
            if not can_be_empty(item):
                break
    state = {}

    def visit(rule, path):
        state[rule] = "open"
        for child in first[rule]:
            if state.get(child) == "open":
                cycle = path[path.index(child):] + [child]
                raise Unsupported(f"not consumption-guarded: {' -> '.join(cycle)} consumes nothing")
            if child not in state:
                visit(child, path + [child])
        state[rule] = "done"

    for rule in first:
        if rule not in state:
            visit(rule, [rule])


# Printing


def format_text(t):
    if isinstance(t, TokenText):
        w = f"w[{t.start}:{t.end}]"
        return f'"{t.base}" + {w}' if t.base else w
    return '"' + str(t) + '"'


def format_guard(g):
    if isinstance(g, CharIs):
        return f'c{g.index} = "{g.char}"'
    if isinstance(g, IsLayout):
        return f"layout(c{g.index})"
    if isinstance(g, LexicalPrefix):
        return f"prefix[{g.lexical.name}]({format_text(g.text)})"
    return f"match[{g.lexical.name}]({format_text(g.text)})"


def format_config(grammar, cursor):
    """The stack, root first: rule#alternative@position, with partial text and the facts that
    hold token text, e.g. chain#0@2 {n^0 = "x"} > field_use#0@0 > partial w[0:2]."""
    out = []
    for frame in frames(cursor):
        alt = grammar.alternatives(frame.production.rule).index(frame.production)
        text = f"{frame.production.rule}#{alt}@{frame.position}"
        captured = [f"{a.left.name} = {format_text(_text_value(a.right))}" for a in frame.facts
                    if isinstance(a, Equal) and _text_value(a.right) is not None]
        if captured:
            text += " {" + ", ".join(captured) + "}"
        if frame.partial is not None:
            text += f" partial {format_text(frame.partial)}"
        out.append(text)
    return " > ".join(out)


def _text_value(term):
    if isinstance(term, TokenText):
        return term
    if isinstance(term, Constant) and isinstance(term.value, str):
        return term.value
    return None


def format_edge(edge):
    guards = " and ".join(format_guard(g) for g in edge.guards)
    label = f" {edge.label}" if edge.label and edge.kind != "scan" else ""
    return f"{edge.kind}{label}" + (f" [{guards}]" if guards else "") + f" -> N{edge.target.id}"


def format_plan(plan, limit=None):
    """The bound input, the live nodes (with their traces and configurations with the known
    input bound) and every expanded node reached from them, breadth first, symbolic;
    unexpanded nodes are listed as frontier."""
    grammar = plan.store.grammar
    lines = [f"bound: w[0:{len(plan.text)}] = {plan.text!r}", "live: " + ", ".join(f"N{n.id}" for n in plan.nodes)]
    for live in plan.live:
        lines.append(f"  N{live.node.id} = {format_config(grammar, bind(live.node.config, plan.text))}")
        lines.append("    via " + (", ".join(_trace_step(e) for e in live.trace) or "(nothing)"))
    seen, queue = set(), list(plan.nodes)
    while queue and (limit is None or len(seen) < limit):
        node = queue.pop(0)
        if node.id in seen:
            continue
        seen.add(node.id)
        state = "" if node.edges is not None else "  (frontier: not expanded)"
        lines.append(f"N{node.id} d{node.depth}  {format_config(grammar, node.config)}{state}")
        for edge in node.edges or ():
            lines.append("    " + format_edge(edge))
            queue.append(edge.target)
    return "\n".join(lines)


def _trace_step(edge):
    if edge.kind == "scan":
        return "scan " + (f'"{edge.label}"' if edge.label else "lexical")
    return edge.kind + (f" {edge.label}" if edge.label else "")


def _format_query(query):
    if query is None:
        return "    impossible"
    if isinstance(query, Deferred):
        return f"    unsupported: {query.error}"
    return format_branch(_printable(query))


def _printable(x):
    """`x` for printing only: TokenText terms become variables named w[i:j] (or "base" + w[i:j]),
    and StartsWith(t, w[i:j]) an application with that variable as its second argument."""
    if isinstance(x, TokenText):
        return Variable(format_text(x))
    if isinstance(x, tuple):
        return tuple(_printable(i) for i in x)
    if isinstance(x, StartsWith) and isinstance(x.prefix, TokenText):
        return Apply(PureRelation("StartsWith"), (_printable(x.term), _printable(x.prefix)))
    if isinstance(x, (Branch, Apply, Equal, InDomain, StartsWith, Cons)):
        return replace(x, **{f.name: _printable(getattr(x, f.name)) for f in fields(x)})
    return x


def format_path(grammar, path):
    """A compiled path: its trace, end configuration, guards and relational queries."""
    guards = " and ".join(format_guard(g) for g in path.guards) or "true"
    return "\n".join([
        "trace:  " + (", ".join(_trace_step(e) for e in path.trace) or "(nothing)"),
        f"end:    N{path.end.id}  {format_config(grammar, path.end.config)}",
        f"guards: {guards}",
        "COMPLETE query:", _format_query(path.query),
        "STOP query:", _format_query(path.stop),
    ])
