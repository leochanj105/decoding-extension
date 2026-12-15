"""Reachability: whether a prefixified state can still be completed.

compile_reachability wraps a SuffixConstraint in Any: some assignment of strings to its
unknowns satisfies the grammar condition and then the semantic condition. It reuses the
constraint's unknowns and condition expressions as they are: no substitution, no
simplification, and nothing is evaluated (Env stays a free input). The grammar condition
comes first, so the And evaluates it first and stops there when it fails. suffix_text is not
part of this Boolean condition.
"""

from .evaluate import check_bool, eval_expr
from .ir import And, Any, IRError
from .simplify import simplify


def compile_reachability(suffix):
    return Any(bound=suffix.unknowns, condition=And((suffix.grammar_condition, suffix.semantic_condition)))


def eval_reachability(condition, env):
    """Whether a compiled reachability condition holds in `env`: it is simplified (supported
    Any shapes are rewritten into evaluable operators), then evaluated. An Any that remains
    raises NotImplementedError: it is never silently accepted or rejected."""

    def text_of(node):  # a reachability condition has no free texts: its Unknowns are bound
        raise IRError(f"unbound text in a reachability condition: {node!r}")

    simplified = simplify(condition)
    return check_bool(eval_expr(simplified, env, {}, text_of), simplified)
