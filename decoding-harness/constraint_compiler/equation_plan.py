"""Symbolic equation-to-plan transformation for completion equations (equations.py).

    plan = plan_equations(system, grammar)
    print(format_plan(plan))
    relations = execute_plan(plan, grammar, env)     # validation: compare with equation_solver.solve

The Env stays symbolic: a rewrite is decided from the equations and the grammar's declared
kinds and domain specs only, never from concrete tables.

Plan. The summaries are split into strongly connected components (SCCs) of the
summary-reference graph, in dependency order (an SCC comes after every SCC it references).
Each SCC becomes one node:
    Reachability   one equation of the shape below, rewritten
    Fixpoint       anything else (mutual recursion, no recursion, unmatched shape), kept as
                   its equations, each with the reason it was not rewritten

Recognized shape, modulo variable names, parameter order, and safe equality normalization
(equation_simplify.simplify_branch is applied to every branch first):
    R(C, x, z) = Identity_D(x, z)
                 Union Project[C, x, z](Edge(C, x, y) Join R(C, y, z))
C are context parameters, unchanged by the recursion; x is the source endpoint; z the
target endpoint; D the declared kind (vertex domain) of x and z.
Eligibility (every branch must be accounted for, or nothing is rewritten):
- R is alone in its SCC and references itself.
- Each recursive branch has distinct plain variables as its head and exactly one recursive
  reference, whose arguments equal the head except at one position, the same in every
  recursive branch: x. The argument there, y, is a fresh (non-head) variable.
- Each other branch (a base branch) is an identity over the declared domains: x and one other
  position z are equal (a repeated head variable, or an equality of two head variables),
  the other head variables (the context) are distinct, and its only other atoms are the
  guards InDomain(kind, v) for every head variable. z is the same in every base branch; z
  and x have the same kind D, which has a finite declared domain.
- In a recursive branch, the edge conditions are its atoms other than the recursive
  reference and the guard InDomain(D, z). They must not mention z (a target-dependent
  condition), and must not reference a summary in R's SCC. The guard on z may be dropped:
  every R row's z was introduced by a base branch, under the same guard, and the
  recursion passes z unchanged.
The edge relation is the union over recursive branches of
    Edge(C, x, y) = Project[C, x, y](edge conditions)
which keeps every remaining guard and every correlation among its atoms (e.g. a method's
complete signature row).

Meaning of a Reachability node: R(c, x, z) holds iff c is in the context domains, x and z in
D, and z is reachable from x (in zero or more steps) by the edges of context c. This is the
least fixed point of the recognized equation.
"""

import itertools
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from .equation_simplify import simplify_branch
from .equation_solver import _Context, evaluate_branch, is_finite, plan_branch, solve
from .equations import (
    Apply, Branch, Equation, EquationSystem, InDomain, Summary, format_atom, format_branch, format_kind, format_term,
)
from .source import Cons, Equal, Variable, check_env


@dataclass(frozen=True)
class Reachability:
    equation: Equation  # the original equation
    context_positions: tuple
    source_position: int
    target_position: int
    vertex_kind: Any
    edges: tuple  # Branch values with head (context variables..., x, y)
    head: tuple  # the head of the first recursive branch (names for printing)

    @property
    def name(self):
        return self.equation.summary.name


@dataclass(frozen=True)
class Fixpoint:
    equations: tuple
    reasons: tuple  # (summary name, why it was not rewritten)


@dataclass(frozen=True)
class Plan:
    nodes: tuple  # in dependency order


# Planning


def plan_equations(system, grammar):
    by_name = {e.summary.name: e for e in system.equations}
    nodes = []
    for scc in _sccs(system):
        names = set(scc)
        if len(scc) == 1:
            node, reason = _recognize(by_name[scc[0]], names, grammar)
            if node is not None:
                nodes.append(node)
                continue
            nodes.append(Fixpoint((by_name[scc[0]],), ((scc[0], reason),)))
        else:
            reasons = tuple((n, _recognize(by_name[n], names, grammar)[1]) for n in scc)
            nodes.append(Fixpoint(tuple(by_name[n] for n in scc), reasons))
    return Plan(tuple(nodes))


def _references(equation):
    return list(dict.fromkeys(a.relation.name for b in equation.branches for a in b.atoms
                              if isinstance(a, Apply) and isinstance(a.relation, Summary)))


def _sccs(system):
    """Tarjan's algorithm; SCCs in dependency order, members in system order."""
    order = [e.summary.name for e in system.equations]
    graph = {e.summary.name: [n for n in _references(e) if n in order] for e in system.equations}
    index, low, stack, on_stack, result = {}, {}, [], set(), []

    def visit(v):
        index[v] = low[v] = len(index)
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            members = set()
            while True:
                w = stack.pop()
                on_stack.discard(w)
                members.add(w)
                if w == v:
                    break
            result.append([n for n in order if n in members])

    for v in order:
        if v not in index:
            visit(v)
    return result


def _recognize(equation, scc, grammar):
    """(Reachability, None), or (None, the reason the equation was not rewritten)."""
    name = equation.summary.name
    kinds = equation.parameter_kinds
    others = sorted(scc - {name})
    mutual = f"mutually recursive with {', '.join(others)}" if others else None
    branches = [(i, b) for i, b in ((i, simplify_branch(b)) for i, b in enumerate(equation.branches)) if b is not None]
    recursive = [(i, b, _summary_refs(b, {name})) for i, b in branches if _summary_refs(b, {name})]
    base = [(i, b) for i, b in branches if not _summary_refs(b, {name})]
    if not recursive:
        return None, mutual + "; no direct recursion" if mutual else "not recursive"
    if not base:
        return None, "no base branch"

    positions = set()
    for i, b, refs in recursive:
        if len(refs) > 1:
            return None, f"branch {i}: {len(refs)} recursive references (nonlinear recursion)"
        if not _distinct_variables(b.head):
            return None, f"branch {i}: head ({_terms(b.head)}) is not distinct plain variables"
        changed = [k for k, (a, h) in enumerate(zip(refs[0].args, b.head)) if a != h]
        if len(changed) != 1:
            return None, (f"branch {i}: the recursive reference {format_atom(refs[0])} changes {len(changed)} "
                          "arguments; exactly one (the source endpoint) may change")
        positions.add(changed[0])
    if len(positions) > 1:
        return None, f"recursive branches change different argument positions {sorted(positions)}"
    x = positions.pop()

    z = None
    for i, b in base:
        found, reason = _identity_target(b, x, kinds)
        if reason is not None:
            return None, f"base branch {i}: {reason}"
        if z is not None and found != z:
            return None, f"base branches pair the source with different positions ({z}, {found})"
        z = found
    vertex = kinds[x]
    if kinds[z] != vertex:
        return None, f"source and target kinds differ ({format_kind(vertex)}, {format_kind(kinds[z])})"
    if not is_finite(vertex, grammar):
        return None, f"vertex kind {format_kind(vertex)} has no finite declared domain"
    context = tuple(k for k in range(len(kinds)) if k not in (x, z))

    edges = []
    for i, b, (ref,) in recursive:
        y, target = ref.args[x], b.head[z]
        if not isinstance(y, Variable) or y in b.head:
            return None, f"branch {i}: the next vertex {_terms((y,))} is not a fresh variable"
        rest = [a for a in b.atoms if a != ref and a != InDomain(vertex, target)]
        for a in rest:
            if target.name in _names(a):
                return None, f"branch {i}: condition {format_atom(a)} depends on the target endpoint {target.name}"
            same = _summary_refs(Branch((), (a,), ()), scc)
            if same:
                return None, (f"branch {i}: edge condition {format_atom(a)} references {same[0].relation.name}, "
                              "which is in the same recursive SCC")
        head = tuple(b.head[k] for k in context) + (b.head[x], y)
        used = set().union(*(_names(a) for a in rest)) if rest else set()
        edges.append(Branch(head, tuple(rest), tuple(sorted(used - {v.name for v in head}))))
    if mutual:
        return None, mutual
    return Reachability(equation, context, x, z, vertex, tuple(edges), recursive[0][1].head), None


def _identity_target(branch, x, kinds):
    """(z, None) if `branch` is the identity between positions x and z over the declared
    domains, else (None, reason)."""
    head = branch.head
    if not all(isinstance(t, Variable) for t in head):
        return None, f"head ({_terms(head)}) is not plain variables"
    source = head[x]
    atoms = list(branch.atoms)
    candidates = [j for j, t in enumerate(head) if j != x and t == source]
    for a in atoms:
        if isinstance(a, Equal) and source in (a.left, a.right):
            other = a.right if a.left == source else a.left
            candidates += [j for j, t in enumerate(head) if j != x and t == other]
            atoms.remove(a)
            break
    if len(candidates) != 1:
        return None, "not an identity: no unique head position equal to the source endpoint"
    z = candidates[0]
    rest = [head[k] for k in range(len(head)) if k not in (x, z)]
    if len(set(rest)) != len(rest) or source in rest or head[z] in rest:
        return None, "not an identity: context variables are repeated or equal to an endpoint"
    guards = {InDomain(kinds[k], head[k]) for k in range(len(head))}
    extra = [a for a in atoms if a not in guards]
    if extra:
        return None, f"not an identity over the declared domain: extra condition {format_atom(extra[0])}"
    if guards - set(atoms):
        return None, "not an identity over the declared domain: a head guard is missing"
    return z, None


def _summary_refs(branch, names):
    return [a for a in branch.atoms if isinstance(a, Apply) and isinstance(a.relation, Summary)
            and a.relation.name in names]


def _distinct_variables(terms):
    return all(isinstance(t, Variable) for t in terms) and len(set(terms)) == len(terms)


def _names(x):
    if isinstance(x, Variable):
        return {x.name}
    if isinstance(x, Cons):
        return _names(x.head) | _names(x.tail)
    if isinstance(x, Apply):
        return set().union(*(_names(a) for a in x.args)) if x.args else set()
    if isinstance(x, Equal):
        return _names(x.left) | _names(x.right)
    if isinstance(x, InDomain):
        return _names(x.term)
    return set()


def _terms(terms):
    return ", ".join(format_term(t) for t in terms)


# Validation: execute a plan


def execute_plan(plan, grammar, env):
    """Every summary relation: Fixpoint nodes by the reference solver, Reachability nodes by
    evaluating the edge rows and a breadth-first traversal (independent of the worklist)."""
    check_env(grammar, env)
    relations = {}
    for node in plan.nodes:
        if isinstance(node, Fixpoint):
            relations.update(solve(EquationSystem(node.equations), grammar, env, given=relations))
        else:
            relations[node.name] = frozenset(_reachability(node, grammar, env, relations))
    return relations


def _reachability(node, grammar, env, relations):
    ctx = _Context(grammar, env, relations)
    successors = defaultdict(set)  # (context values, x) -> {y}
    for edge in node.edges:
        for row in evaluate_branch(edge, plan_branch(edge, grammar, node.name), ctx):
            *context, source, target = row
            successors[(tuple(context), source)].add(target)
    vertices = ctx.domain(node.vertex_kind)
    kinds = node.equation.parameter_kinds
    rows = set()
    for context in itertools.product(*(sorted(ctx.domain(kinds[k]), key=repr) for k in node.context_positions)):
        for start in vertices:
            seen, queue = {start}, deque([start])
            while queue:
                v = queue.popleft()
                for w in successors.get((context, v), ()):
                    if w in vertices and w not in seen:
                        seen.add(w)
                        queue.append(w)
            for end in seen:
                row = [None] * len(kinds)
                for k, value in zip(node.context_positions, context):
                    row[k] = value
                row[node.source_position], row[node.target_position] = start, end
                rows.add(tuple(row))
    return rows


# Printing


def format_plan(plan):
    blocks = []
    for node in plan.nodes:
        if isinstance(node, Reachability):
            head = node.head
            context = ", ".join(head[k].name for k in node.context_positions) or "none"
            x, z = head[node.source_position].name, head[node.target_position].name
            lines = [f"Reachability {node.name}  ({x} -> {z} over {format_kind(node.vertex_kind)}; context: {context})",
                     f"    {node.name}({_terms(head)}) holds iff {z} is reachable from {x} by these edges:"]
            for edge in node.edges:
                lines.append("    Edge " + format_branch(edge).replace("\n", "\n    "))
            blocks.append("\n".join(lines))
        else:
            names = ", ".join(e.summary.name for e in node.equations)
            lines = [f"Fixpoint {{{names}}}"]
            lines += [f"    not rewritten: {n}: {reason}" for n, reason in node.reasons]
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"
