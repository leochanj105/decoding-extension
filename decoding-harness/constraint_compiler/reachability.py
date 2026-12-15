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


def compile_reachability(suffix):
    return Any(bound=suffix.unknowns, condition=And((suffix.grammar_condition, suffix.semantic_condition)))


def eval_reachability(condition, env):
    """Whether a compiled reachability condition holds in `env`. A stub for now: it goes
    through eval_expr, which does not support Any yet and raises NotImplementedError."""

    def text_of(node):  # a reachability condition has no free texts: its Unknowns are bound
        raise IRError(f"unbound text in a reachability condition: {node!r}")

    return check_bool(eval_expr(condition, env, {}, text_of), condition)
