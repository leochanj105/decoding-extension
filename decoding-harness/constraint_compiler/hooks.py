"""Callable hooks for the parser, built from the compiled constraints.

onscan decides whether scanning one more character c within the active lexical leaf keeps
the state completable. The caller (later, the parser) supplies a syntactically valid scan
within the current leaf and commits or discards the candidate state; grammar transitions are
its responsibility. Nothing here changes the given state.
"""

from dataclasses import replace

from .prefix import prefixify
from .reachability import compile_reachability, eval_reachability


def onscan(grammar, summary, state, env, c, evaluate=eval_reachability):
    """Whether the candidate state, `state` with c appended to the active leaf's scanned text,
    can still be completed in `env`: prefixify the candidate, wrap it in Any, and evaluate.
    `evaluate` is eval_reachability, a stub that raises NotImplementedError for now."""
    if not isinstance(c, str) or len(c) != 1:
        raise ValueError(f"onscan takes one concrete character, got {c!r}")
    candidate = replace(state, scanned=state.scanned + c)  # a new state; `state` is unchanged
    condition = compile_reachability(prefixify(grammar, summary, candidate))
    return evaluate(condition, env)
