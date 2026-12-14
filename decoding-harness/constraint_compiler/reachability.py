"""Reachability: whether a prefixified state can still be completed.

compile_reachability wraps a SuffixConstraint in Any: some assignment of strings to its
unknowns satisfies the grammar condition and then the semantic condition. It reuses the
constraint's unknowns and condition expressions as they are: no substitution, no
simplification, and nothing is evaluated (Env stays a free input). The grammar condition
comes first, so the And evaluates it first and stops there when it fails. suffix_text is not
part of this Boolean condition.
"""

from .ir import And, Any


def compile_reachability(suffix):
    return Any(bound=suffix.unknowns, condition=And((suffix.grammar_condition, suffix.semantic_condition)))
