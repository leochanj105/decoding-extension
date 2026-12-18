"""Masks over the full pinned Qwen vocabulary for the compiler-backed x. and x.a cases
(field_chain.GRAMMAR with test_compact.ENV), in both modes, compared bit by bit with each
other and with the complete strings enumerated from the Env.
Run from decoding-harness/:
    python3 -m constraint_compiler.qwen_masks

Each mode uses a fresh Continuation (fresh prepared checks and relation caches). Times are
single wall-clock runs on this machine, reported separately: vocabulary load, trie build,
check preparation (token_check + prepare, per length used, and the EOS check), and the rest
of the mask call (evaluation). They are not benchmarks.
"""

import hashlib
import time

from .compact import completion_query, optimize
from .mask import Continuation, VocabularyTrie, token_mask
from .relational import lower_relational
from .test_compact import AFTER_X_DOT, AFTER_X_DOT_A, CHAIN, ENV, GRAMMAR
from .test_mask import chains, expected_mask
from .vocabulary import FETCH_SCRIPT, QWEN_DIR, load_qwen, qwen_identity

CASES = [("x.", AFTER_X_DOT, b"x."), ("x.a", AFTER_X_DOT_A, b"x.a")]


def _timed(f):
    start = time.perf_counter()
    result = f()
    return result, time.perf_counter() - start


def _differing(a, b):
    return [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]


def verify_pins(sums, directory=QWEN_DIR):
    """Raises unless every tokenizer file's sha256 equals its pin."""
    differing = [name for name, digest in sums.items()
                 if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest]
    if differing:
        raise RuntimeError(f"tokenizer files differ from the sha256 pins in {FETCH_SCRIPT.name}: {differing}")


def main():
    repo, revision, sums = qwen_identity()
    print(f"tokenizer {repo} @ {revision}")
    verify_pins(sums)
    print(f"  sha256 matches the pin: {', '.join(sums)}")
    vocabulary, load_s = _timed(load_qwen)
    trie, trie_s = _timed(lambda: VocabularyTrie(vocabulary))
    print(f"vocab_size {vocabulary.size}, ordinary {len(vocabulary.ordinary)}, stop {vocabulary.stop}, "
          f"other (denied) {vocabulary.size - len(vocabulary.ordinary) - len(vocabulary.stop)}")
    print(f"load {load_s:.2f}s (build/dump_tokenizer_info), trie build {trie_s:.2f}s")
    by_id = dict(vocabulary.ordinary)
    for label, state, prefix in CASES:
        query, compile_s = _timed(lambda: lower_relational(optimize(completion_query(GRAMMAR, CHAIN, state))))
        expected = expected_mask(vocabulary, chains(ENV), prefix)
        print(f"\ncase {label!r} (Env test_compact.ENV): query compiled in {compile_s * 1000:.1f}ms")
        masks = {}
        for mode, t in (("unpruned", None), ("pruned", trie)):
            source = Continuation(query, ENV)
            mask, total_s = _timed(lambda: token_mask(source, vocabulary, t))
            masks[mode] = mask
            print(f"  {mode:8}: allowed {sum(mask):6}  continuation checks {source.calls:6}  "
                  f"lengths prepared {len(source._prepared):3}  preparation {source.prepare_seconds:.2f}s  "
                  f"mask (rest) {total_s - source.prepare_seconds:.2f}s  differing from oracle {len(_differing(mask, expected))}")
        print(f"  unpruned vs pruned: {len(_differing(masks['unpruned'], masks['pruned']))} differing bits of {vocabulary.size}")
        mask = masks["unpruned"]
        allowed = [i for i in range(vocabulary.size) if mask[i]]
        rejected = [i for i, data in vocabulary.ordinary if not mask[i] and data[:1] in (b"a", b"b")][:6]
        print("  allowed:  " + ", ".join(f"{i}={by_id.get(i, '<stop>')!r}" for i in allowed[:8]) + (" ..." if len(allowed) > 8 else ""))
        print("  rejected: " + ", ".join(f"{i}={by_id[i]!r}" for i in rejected))


if __name__ == "__main__":
    main()
