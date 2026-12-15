"""Callable hooks for the parser, built from the compiled constraints.

onscan decides whether scanning one more character c within the active lexical leaf keeps
the state completable. onenter decides whether a child can be entered at all, and returns the
requirement the child inherits. oncomplete decides whether a complete match of the current
rule satisfies its conditions and the inherited requirement. The caller (later, the parser) supplies syntactically valid
positions and scans, enters children, and commits or discards candidate states; grammar
transitions are its responsibility. Nothing here changes the given states.
"""

from dataclasses import replace

from .prefix import can_enter, complete_condition, prefixify, requirement_for
from .reachability import compile_reachability, eval_reachability


def onscan(grammar, summary, state, env, c, inherited=None, evaluate=eval_reachability):
    """Whether the candidate state, `state` with c appended to the active leaf's scanned text,
    can still be completed in `env`: prefixify the candidate (with the parent's requirement,
    `inherited`, a ChildRequirement for summary.rule or None), wrap it in Any, and evaluate.
    `evaluate` defaults to eval_reachability, which raises NotImplementedError for shapes it
    does not support."""
    if not isinstance(c, str) or len(c) != 1:
        raise ValueError(f"onscan takes one concrete character, got {c!r}")
    candidate = replace(state, scanned=state.scanned + c)  # a new state; `state` is unchanged
    condition = compile_reachability(prefixify(grammar, summary, candidate, inherited))
    return evaluate(condition, env)


def onenter(grammar, summary, entry, env, inherited=None, evaluate=eval_reachability):
    """(whether some completion of the child at `entry` can satisfy the parent, the child's
    ChildRequirement). The requirement is not evaluated: it keeps the child's texts free and
    is meant as the child's `inherited`. Only its entry check, can_enter, is evaluated. The
    parser decides whether to enter; `entry` is unchanged."""
    requirement = requirement_for(grammar, summary, entry, inherited)
    return evaluate(can_enter(grammar, requirement), env), requirement


def oncomplete(grammar, summary, completed, env, inherited=None, evaluate=eval_reachability):
    """Whether the current rule's syntactically complete match (completed: leaf path -> text,
    paths relative to summary.rule) satisfies the rule's own conditions and then the inherited
    requirement in `env`. The caller supplies a complete match; `completed` and `env` are only
    read. Unsupported shapes (e.g. an inherited Any over later fields) raise
    NotImplementedError from the default evaluator."""
    return evaluate(complete_condition(grammar, summary, completed, inherited), env)
