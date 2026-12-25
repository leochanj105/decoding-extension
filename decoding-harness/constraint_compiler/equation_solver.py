"""Reference solver for completion equations (equations.py): the least fixed point by a
monotone worklist. Written for correctness and readability, not speed.

    solution = solve(system, grammar, env)      # summary name -> frozenset of tuples
    print(format_solution(system, solution))

Supported scope (anything else raises Unsupported before solving starts):
- Every summary parameter kind has a finite domain (TheEnv, EnvAtoms or Suffixes), so the
  summaries are finite and the iteration terminates.
- Every variable of a branch gets its values from a finite source: summary rows, Env
  relation rows, a finite domain (InDomain on a finite kind, matched as a pattern), an
  equality with an already bound side, or a zero-character lexical capture (one value).
  Lexical atoms, StartsWith, pure relations, and string-domain guards are filters only: they run once
  their arguments are bound. A variable that only such filters constrain would need an
  unbounded search: Unsupported. Strings are never truncated and no production is skipped.
- Lexeme atoms require whole-text captures (group 0): the filter tests that the value is a
  token the lexical rule accepts. EmptyLexeme works for any group: its only token is "".
- Pure relations run on fully bound arguments; the Env arguments are not passed. Every
  argument is first checked against its declared domain (lists included): one outside it
  makes the relation false and the check is not called. Errors from the check propagate.

Evaluation of a branch: a static plan orders its atoms so that values are bound before they
are filtered; the printed atom order is not the execution order. At each step the planner
takes the first applicable atom of the first applicable category:
    1. filter      every variable of the atom is bound: a membership or value test
    2. equality    one side is bound: match the other side against its value
    3. empty token EmptyLexeme with an unbound capture: the single value of the capture of ""
    4. rows        a summary or Env relation: enumerate its rows, matching the arguments
    5. domain      InDomain on a finite kind: enumerate the domain, matching the term
Matching binds unbound variables, compares bound ones, and destructures list patterns.

Worklist: every summary starts empty and every equation is queued. Until the queue is empty:
evaluate one equation on the current relations, add its new head tuples to its summary, and
if the summary grew, queue the equations that reference it. Rows are sets. All atoms are
positive (no negation), so evaluation is monotone and the result is the least fixed point;
a cycle without a productive base case stays empty.

check_env(grammar, env) runs first: the solver assumes a valid Env.
"""

from collections import deque

from .equations import (
    Apply, EmptyLexeme, EnvRelation, InDomain, Lexeme, PureRelation, StartsWith, Summary, Unsupported, format_branch,
)
from .source import (
    ENV_KIND, Atom, Cons, Constant, EnvAtoms, Equal, Nil, RelEnv, Strings, Suffixes, TheEnv, Variable, check_env, domain,
    structurally_valid,
)

FILTER, EQUALITY, EMPTY_TOKEN, ROWS, DOMAIN = "filter", "equality", "empty token", "rows", "domain"


def is_finite(kind, grammar):
    return isinstance(grammar.domains.get(kind), (TheEnv, EnvAtoms, Suffixes))


# Planning


def plan_system(system, grammar):
    """{(summary name, branch index): plan}; raises Unsupported outside the supported scope."""
    plans = {}
    for e in system.equations:
        for kind in e.parameter_kinds:
            if not is_finite(kind, grammar):
                raise Unsupported(f"{e.summary.name}: parameter kind {kind!r} has no finite domain")
        for i, branch in enumerate(e.branches):
            plans[(e.summary.name, i)] = plan_branch(branch, grammar, e.summary.name)
    return plans


def plan_branch(branch, grammar, where=""):
    """The branch's atoms as an ordered tuple of (step kind, atom)."""
    for atom in branch.atoms:
        if isinstance(atom, Apply) and isinstance(atom.relation, Lexeme):
            group = grammar.signature(atom.relation.rule).group
            if group != 0:
                raise Unsupported(f"{where}: lexical rule {atom.relation.rule!r} captures group {group}; "
                                  "only whole-text captures (group 0) are supported")
    bound, remaining, steps = set(), list(branch.atoms), []
    while remaining:
        step = next(((kind, a) for kind in (FILTER, EQUALITY, EMPTY_TOKEN, ROWS, DOMAIN)
                     for a in remaining if _applicable(kind, a, bound, grammar)), None)
        if step is None:
            unbound = sorted(set().union(*(_names(a) for a in remaining)) - bound)
            raise Unsupported(
                f"{where}: no finite source binds {unbound} in branch\n{format_branch(branch)}\n"
                f"(lexical atoms, pure relations and string-domain guards only filter bound values; "
                f"an unbounded search would be needed)")
        steps.append(step)
        remaining.remove(step[1])
        bound |= _names(step[1])
    return tuple(steps)


def _applicable(kind, atom, bound, grammar):
    if kind == FILTER:
        return _names(atom) <= bound
    if kind == EQUALITY:
        return isinstance(atom, Equal) and (_names(atom.left) <= bound or _names(atom.right) <= bound)
    if kind == EMPTY_TOKEN:
        return isinstance(atom, Apply) and isinstance(atom.relation, EmptyLexeme)
    if kind == ROWS:
        return isinstance(atom, Apply) and isinstance(atom.relation, (Summary, EnvRelation))
    return isinstance(atom, InDomain) and is_finite(atom.kind, grammar)


# Execution


class _Context:
    def __init__(self, grammar, env, relations):
        self.grammar, self.env, self.relations = grammar, env, relations
        self._domains = {}

    def domain(self, kind):
        if kind not in self._domains:
            self._domains[kind] = domain(self.grammar, self.env, kind)
        return self._domains[kind]

    def member(self, kind, value):
        if is_finite(kind, self.grammar):
            return value in self.domain(kind)
        return isinstance(self.grammar.domains.get(kind), Strings) and structurally_valid(value, kind, self.grammar)

    def rows(self, atom):
        """(argument terms, rows) to match: the Env argument of an Env relation is the Env."""
        if isinstance(atom.relation, Summary):
            return atom.args, self.relations[atom.relation.name]
        return atom.args, {(self.env,) + row for row in self.env.rows(atom.relation.name)}

    def holds(self, atom, binding):
        if isinstance(atom, Equal):
            return evaluate(atom.left, binding) == evaluate(atom.right, binding)
        if isinstance(atom, InDomain):
            return self.member(atom.kind, evaluate(atom.term, binding))
        if isinstance(atom, StartsWith):
            value = evaluate(atom.term, binding)
            return isinstance(value, str) and value.startswith(atom.prefix)
        values = tuple(evaluate(a, binding) for a in atom.args)
        relation = atom.relation
        if isinstance(relation, (Summary, EnvRelation)):
            return values in self.rows(atom)[1]
        if isinstance(relation, Lexeme):
            return isinstance(values[0], str) and self.grammar.signature(relation.rule).capture(values[0]) == values[0]
        if isinstance(relation, EmptyLexeme):
            return values[0] == self.grammar.signature(relation.rule).capture("")
        if isinstance(relation, PureRelation):
            # The check is defined on its declared domains only: an argument outside its kind's
            # domain (e.g. a constructed list that is not a declared suffix) makes the relation
            # false without calling the check. Errors the check raises on valid arguments propagate.
            signature = self.grammar.relation(relation.name)
            if not all(self.member(k, v) for v, k in zip(values, signature.parameter_kinds, strict=True)):
                return False
            return bool(signature.check(*(v for v, k in zip(values, signature.parameter_kinds) if k != ENV_KIND)))
        raise TypeError(f"not an atom: {atom!r}")


def evaluate(term, binding):
    if isinstance(term, Variable):
        return binding[term.name]
    if isinstance(term, Constant):
        return term.value
    if isinstance(term, Nil):
        return ()
    if isinstance(term, Cons):
        return (evaluate(term.head, binding),) + evaluate(term.tail, binding)
    raise TypeError(f"not a term: {term!r}")


def match(term, value, binding):
    """`binding` extended so that `term` evaluates to `value`, or None."""
    if isinstance(term, Variable):
        if term.name in binding:
            return binding if binding[term.name] == value else None
        return {**binding, term.name: value}
    if isinstance(term, Constant):
        return binding if term.value == value else None
    if isinstance(term, Nil):
        return binding if value == () else None
    if isinstance(term, Cons):
        if not isinstance(value, tuple) or not value:
            return None
        head = match(term.head, value[0], binding)
        return None if head is None else match(term.tail, value[1:], head)
    raise TypeError(f"not a term: {term!r}")


def _match_all(terms, values, binding):
    for t, v in zip(terms, values, strict=True):
        binding = match(t, v, binding)
        if binding is None:
            return None
    return binding


def _run(steps, binding, ctx):
    """Every binding satisfying the steps, extending `binding`."""
    if not steps:
        yield binding
        return
    (kind, atom), rest = steps[0], steps[1:]
    if kind == FILTER:
        if ctx.holds(atom, binding):
            yield from _run(rest, binding, ctx)
    elif kind == EQUALITY:
        known, other = (atom.left, atom.right) if _names(atom.left) <= binding.keys() else (atom.right, atom.left)
        extended = match(other, evaluate(known, binding), binding)
        if extended is not None:
            yield from _run(rest, extended, ctx)
    elif kind == EMPTY_TOKEN:
        capture = ctx.grammar.signature(atom.relation.rule).capture("")
        extended = None if capture is None else match(atom.args[0], capture, binding)
        if extended is not None:
            yield from _run(rest, extended, ctx)
    elif kind == ROWS:
        terms, rows = ctx.rows(atom)
        for row in tuple(rows):
            extended = _match_all(terms, row, binding)
            if extended is not None:
                yield from _run(rest, extended, ctx)
    else:  # DOMAIN
        for value in ctx.domain(atom.kind):
            extended = match(atom.term, value, binding)
            if extended is not None:
                yield from _run(rest, extended, ctx)


def evaluate_branch(branch, plan, ctx):
    return {tuple(evaluate(t, b) for t in branch.head) for b in _run(plan, {}, ctx)}


# Worklist


def solve(system, grammar, env, given=None):
    """The least fixed point: summary name -> frozenset of parameter tuples. `given`: summary
    relations already computed (e.g. by earlier plan nodes), read but not changed; the
    result contains only the system's own summaries."""
    check_env(grammar, env)
    plans = plan_system(system, grammar)
    given = {} if given is None else given
    relations = {e.summary.name: set() for e in system.equations}
    dependents = {name: [] for name in relations}
    for e in system.equations:
        for name in dict.fromkeys(a.relation.name for b in e.branches for a in b.atoms
                                  if isinstance(a, Apply) and isinstance(a.relation, Summary)):
            if name in relations:
                dependents[name].append(e)
            elif name not in given:
                raise Unsupported(f"{e.summary.name} references {name}, which has no equation")
    ctx = _Context(grammar, env, {**given, **relations})
    queue, queued = deque(system.equations), {e.summary.name for e in system.equations}
    while queue:
        e = queue.popleft()
        queued.discard(e.summary.name)
        found = set()
        for i, branch in enumerate(e.branches):
            found |= evaluate_branch(branch, plans[(e.summary.name, i)], ctx)
        new = found - relations[e.summary.name]
        if new:
            relations[e.summary.name] |= new
            for d in dependents[e.summary.name]:
                if d.summary.name not in queued:
                    queue.append(d)
                    queued.add(d.summary.name)
    return {name: frozenset(rows) for name, rows in relations.items()}


def _names(x):
    if isinstance(x, Variable):
        return {x.name}
    if isinstance(x, Cons):
        return _names(x.head) | _names(x.tail)
    if isinstance(x, Apply):
        return set().union(*(_names(a) for a in x.args)) if x.args else set()
    if isinstance(x, Equal):
        return _names(x.left) | _names(x.right)
    if isinstance(x, (InDomain, StartsWith)):
        return _names(x.term)
    return set()


# Printing


def format_value(value):
    if isinstance(value, RelEnv):
        return "env"
    if isinstance(value, Atom):
        return value.name
    if isinstance(value, str):
        return '"' + value + '"'
    if isinstance(value, tuple):
        return "[" + ", ".join(format_value(v) for v in value) + "]"
    return repr(value)


def format_solution(system, solution):
    """Each summary with its rows, one per line, sorted by printed form."""
    blocks = []
    for e in system.equations:
        rows = sorted("(" + ", ".join(format_value(v) for v in row) + ")" for row in solution[e.summary.name])
        blocks.append(f"{e.summary.name} = {{" + ("" if not rows else "\n    " + "\n    ".join(rows) + "\n") + "}")
    return "\n".join(blocks) + "\n"
