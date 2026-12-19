"""Scaling benchmark for relational mask generation (mask.py over execute.py) on the pinned
Qwen vocabulary, field_chain.GRAMMAR, parser prefix "x." (test_compact.AFTER_X_DOT).
Run from decoding-harness/:
    python3 -m constraint_compiler.bench_masks

Each case runs in a child process (`--child CASE KIND MODE PRE`) with a 60 s alarm per
measured step (the cold step covers construction, precomputation and the first mask call)
and an address-space limit (RLIMIT_AS) of 8 GiB; within a sweep, a precompute mode stops at
its first case over budget. Every run uses a fresh Continuation, with precompute mode "off"
(the existing path, the baseline), "lazy" (shared boundary results produced on demand) or
"eager" (the same, produced at construction); see precompute.py.

Cases (deterministic Envs, lowercase identifiers):
    baseline          test_compact.ENV
    unrelated-N       ENV plus N field records on types unreachable from x (N = 0..10000)
    branching-d       x -> type 1 with d fields -> d distinct types with d fields: d^2 chains
    sharing-distinct  branching-16 with 8-letter first-field names, distinct first letters
    sharing-shared    the same, the names sharing their first seven letters

Correctness (before any timing is reported): every mask bit, cold and warm, is compared with
an oracle mask built only from the Env: the complete strings test_mask.chains(env) that start
with "x.", their non-empty byte prefixes after "x."; an ordinary id is allowed iff its bytes
are such a prefix, a stop id iff "" is a complete suffix, any other id is False. The oracle
is not used by the code being measured.

Kinds of child run:
    time      cold: construct a fresh Continuation (including precomputation), then
              token_mask. Reported separately: construction without precomputation,
              precomputation, check preparation, execution (the mask call minus preparation);
              cold total is the wall time of the whole step, which equals their sum. Then
              three warm token_mask calls on the same Continuation, reported by median. Warm
              calls measure reuse at the same parser prefix, not between decoding steps.
    count     execute.STATS counters and tracemalloc, both started before construction:
              cold (construction + first mask call) and one warm call; retained cache
              records count each cache once (shared caches are not repeated per length);
              per boundary: records produced so far and whether its producer is exhausted
    cprofile  cProfile from before construction through the first mask call, and of one
              warm call
Timed runs leave execute.STATS None and run neither tracemalloc nor cProfile.
"""

import argparse
import cProfile
import inspect
import hashlib
import json
import pstats
import random
import resource
import signal
import statistics
import string
import subprocess
import sys
import time
import tracemalloc
from collections import Counter, defaultdict

from . import execute
from .compact import completion_query, optimize
from .ir import Env
from .mask import Continuation, VocabularyTrie, token_mask
from .qwen_masks import verify_pins
from .relational import lower_relational
from .test_compact import AFTER_X_DOT, CHAIN, ENV, GRAMMAR
from .test_mask import chains
from .vocabulary import load_qwen, qwen_identity

TIME_LIMIT = 60  # seconds per mask call
MEMORY_LIMIT = 8 << 30  # bytes of address space per child process
PREFIX = b"x."

# Fixtures


def _names(count, length, seed):
    rng, names = random.Random(seed), []
    while len(names) < count:
        name = "".join(rng.choice(string.ascii_lowercase) for _ in range(length))
        if name not in names:
            names.append(name)
    return names


def unrelated(n):
    fields = dict(ENV.fields)
    for i, name in enumerate(_names(n, 6, seed=1)):
        fields[(1000 + i // 10, name)] = 1000 + i // 10 + 1
    return Env(types={}, variables=dict(ENV.variables), fields=fields)


def branching(d, first=None):
    first = first or _names(d, 6, seed=2)
    fields = {}
    for i, f1 in enumerate(first):
        fields[(1, f1)] = 100 + i
        for f2 in _names(d, 6, seed=1000 + i):
            fields[(100 + i, f2)] = 10000
    return Env(types={}, variables={"x": 1}, fields=fields)


SHARED_TAIL = "qrstuvw"
CASES = {
    "baseline": lambda: ENV,
    **{f"unrelated-{n}": (lambda n=n: unrelated(n)) for n in (0, 100, 1000, 10000)},
    **{f"branching-{d}": (lambda d=d: branching(d)) for d in (2, 8, 32)},
    "sharing-distinct": lambda: branching(16, [chr(97 + i) + SHARED_TAIL for i in range(16)]),
    "sharing-shared": lambda: branching(16, [SHARED_TAIL + chr(97 + i) for i in range(16)]),
}
SWEEPS = [
    ("unrelated Env growth", ["unrelated-0", "unrelated-100", "unrelated-1000", "unrelated-10000"]),
    ("relevant branching", ["branching-2", "branching-8", "branching-32"]),
    ("prefix sharing (d=16)", ["sharing-distinct", "sharing-shared"]),
]


def reachable_fields(env):
    start = {env.variables["x"]}
    seen, frontier = set(start), set(start)
    while frontier:
        frontier = {t for (o, _), t in env.fields.items() if o in frontier} - seen
        seen |= frontier
    return sum(1 for (o, _) in env.fields if o in seen)


# Oracle (verification only)


def oracle_mask(vocabulary, env):
    suffixes = [c[len(PREFIX):] for c in chains(env) if c.startswith(PREFIX)]
    prefixes = {s[:k] for s in suffixes for k in range(1, len(s) + 1)}
    mask = [False] * vocabulary.size
    for token_id, data in vocabulary.ordinary:
        mask[token_id] = data in prefixes
    for token_id in vocabulary.stop:
        mask[token_id] = b"" in suffixes
    return mask, len(suffixes)


def _digest(mask):
    return hashlib.sha256(bytes(mask)).hexdigest()[:16]


# Child


class OverBudget(Exception):
    pass


def _alarm(signum, frame):
    raise OverBudget(f"over {TIME_LIMIT}s")



def _cold(query, env, pre, vocabulary, trie):
    """Construction (with precomputation) and the first mask call, under one alarm."""
    signal.alarm(TIME_LIMIT)
    try:
        start = time.perf_counter()
        source = Continuation(query, env, precompute=pre)
        built = time.perf_counter()
        mask = token_mask(source, vocabulary, trie)
        end = time.perf_counter()
    finally:
        signal.alarm(0)
    step = {"precompute_s": source.precompute_seconds, "construct_s": built - start - source.precompute_seconds,
            "prepare_s": source.prepare_seconds, "execute_s": end - built - source.prepare_seconds,
            "total_s": end - start, "checks": source.calls, "lengths_prepared": len(source._prepared)}
    return source, mask, step


def _warm(source, vocabulary, trie):
    calls, prep = source.calls, source.prepare_seconds
    signal.alarm(TIME_LIMIT)
    try:
        start = time.perf_counter()
        mask = token_mask(source, vocabulary, trie)
        total = time.perf_counter() - start
    finally:
        signal.alarm(0)
    prep = source.prepare_seconds - prep
    return mask, {"checks": source.calls - calls, "prepare_s": prep, "execute_s": total - prep}


def _retained(source):
    caches = source.caches()
    return {"caches": len(caches), "retained_rows": sum(len(c.buffer) for c in caches),
            "materialized_rows": source.materialized_rows(),
            "exhausted": [e for _, e in source.materialized()],
            "boundaries": 0 if source.precomputed is None else len(source.precomputed.proven)}


_JOIN_SOURCE, _JOIN_START = inspect.getsourcelines(execute._join)
_JOIN_LINES = range(_JOIN_START, _JOIN_START + len(_JOIN_SOURCE))  # _join and its generator expression
CATEGORIES = [  # (category, test on (file, line, function)), first match wins; tottime is summed
    ("IR hashing/equality", lambda f, l, n: n in ("__hash__", "__eq__")),
    ("precompute eligibility/boundaries", lambda f, l, n: f.endswith("precompute.py")),
    ("join", lambda f, l, n: f.endswith("execute.py") and l in _JOIN_LINES),
    ("relation scan/select/cache", lambda f, l, n: f.endswith("execute.py") and n in ("_produce", "_match", "_cursor", "_advance", "_records", "_holds", "accepts", "<genexpr>")),
    ("expression evaluation", lambda f, l, n: f.endswith(("evaluate.py", "re.py", "sre_compile.py", "sre_parse.py")) or (f.endswith("execute.py") and n in ("_value", "text_of")) or "fullmatch" in n),
    ("check compilation / IR traversal", lambda f, l, n: f.endswith(("relational.py", "compact.py", "simplify.py", "ir.py", "execute.py")) or (f.endswith("mask.py") and n in ("prepared", "_prepare", "can_stop", "__init__", "_strings", "_is_ascii"))),
    ("mask loop", lambda f, l, n: f.endswith("mask.py")),
]


def _profile_summary(profile):
    stats = pstats.Stats(profile).stats
    groups = defaultdict(float)
    rows = []
    preparation = precomputation = 0.0
    for (f, line, n), (_, calls, tottime, cumtime, _) in stats.items():
        category = next((c for c, test in CATEGORIES if test(f, line, n)), "other")
        groups[category] += tottime
        rows.append((tottime, f"{f.rsplit('/', 1)[-1]}:{n}", calls, category))
        if f.endswith("mask.py") and n in ("prepared", "can_stop"):
            preparation += cumtime
        if f.endswith("precompute.py") and n == "precompute":
            precomputation += cumtime
    rows.sort(reverse=True)
    return {"total_s": sum(groups.values()), "groups": dict(groups), "preparation_cumulative_s": preparation,
            "precompute_cumulative_s": precomputation,
            "top": [(name, round(t, 4), calls, cat) for t, name, calls, cat in rows[:10]]}


def child(case, kind, mode, pre):
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    signal.signal(signal.SIGALRM, _alarm)
    start = time.perf_counter()
    vocabulary = load_qwen()
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    trie = VocabularyTrie(vocabulary)
    trie_s = time.perf_counter() - start
    start = time.perf_counter()
    query = lower_relational(optimize(completion_query(GRAMMAR, CHAIN, AFTER_X_DOT)))
    compile_s = time.perf_counter() - start
    env = CASES[case]()
    expected, complete = oracle_mask(vocabulary, env)
    t = trie if mode == "pruned" else None
    out = {"case": case, "kind": kind, "mode": mode, "pre": pre, "load_s": load_s, "trie_s": trie_s,
           "compile_s": compile_s, "fields": len(env.fields), "reachable": reachable_fields(env), "chains": complete,
           "allowed_expected": sum(expected), "oracle_digest": _digest(expected)}

    def checked(mask, label):
        wrong = [i for i, (a, e) in enumerate(zip(mask, expected, strict=True)) if a != e]
        out.setdefault("differing_bits", {})[label] = len(wrong)
        out.setdefault("allowed", {})[label] = sum(mask)

    try:
        if kind == "time":
            source, mask, out["cold"] = _cold(query, env, pre, vocabulary, t)
            checked(mask, "cold")
            warm = []
            for k in range(3):
                mask, w = _warm(source, vocabulary, t)
                checked(mask, f"warm{k}")
                warm.append(w)
            out["warm"] = warm
            out["warm_median"] = {key: statistics.median(w[key] for w in warm) for key in warm[0]}
        elif kind == "count":
            execute.STATS = Counter()
            tracemalloc.start()
            source, mask, step = _cold(query, env, pre, vocabulary, t)
            checked(mask, "cold")
            out["cold"] = {"checks": step["checks"], "counters": dict(execute.STATS),
                           "tracemalloc_peak_mb": tracemalloc.get_traced_memory()[1] / 2**20, **_retained(source)}
            execute.STATS = Counter()
            tracemalloc.reset_peak()
            mask, step = _warm(source, vocabulary, t)
            checked(mask, "warm")
            out["warm"] = {"checks": step["checks"], "counters": dict(execute.STATS),
                           "tracemalloc_peak_mb": tracemalloc.get_traced_memory()[1] / 2**20, **_retained(source)}
            for label in ("cold", "warm"):
                c = out[label]["counters"]
                c["replayed"] = c.get("cache_reads", 0) - c.get("cache_appends", 0)
            execute.STATS = None
            tracemalloc.stop()
            out["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        elif kind == "cprofile":
            for label in ("cold", "warm"):
                profile = cProfile.Profile()
                signal.alarm(TIME_LIMIT)
                try:
                    profile.enable()
                    if label == "cold":
                        source = Continuation(query, env, precompute=pre)
                    mask = token_mask(source, vocabulary, t)
                    profile.disable()
                finally:
                    signal.alarm(0)
                checked(mask, label)
                out[label] = _profile_summary(profile)
    except OverBudget as error:
        out["over_budget"] = str(error)
    except MemoryError:
        out["over_budget"] = f"over the {MEMORY_LIMIT >> 30} GiB address-space limit"
    print(json.dumps(out))


# Parent


MODES = ("off", "lazy", "eager")


class ChildFailed(RuntimeError):
    """A child run failed for a reason other than a recognized time or memory limit."""


def run(case, kind, mode="pruned", pre="off"):
    args = [sys.executable, "-m", "constraint_compiler.bench_masks", "--child", case, kind, mode, pre]
    return _run_child(args, {"case": case, "kind": kind, "mode": mode, "pre": pre}, 5 * TIME_LIMIT + 60)


def _run_child(args, label, timeout):
    """The child's JSON result. Recognized limits are results with "over_budget": the child's
    own report (its alarm, or MemoryError under RLIMIT_AS) and the parent's timeout. Any other
    failure (nonzero exit, a signal, no JSON result) raises ChildFailed with the stderr."""
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {**label, "over_budget": f"child process timeout ({timeout}s)"}
    lines = done.stdout.strip().splitlines()
    if done.returncode == 0 and lines:
        try:
            return json.loads(lines[-1])
        except json.JSONDecodeError:
            pass
    raise ChildFailed(f"child {label} failed with exit status {done.returncode}; stderr:\n{done.stderr}")


def _ms(s):
    return f"{s * 1000:9.1f}"


def _check(result):
    if "over_budget" in result:
        return False
    bad = {k: v for k, v in result["differing_bits"].items() if v}
    if bad:
        raise AssertionError(f"{result['case']} {result['mode']} pre={result['pre']}: mask differs from the oracle: {bad}")
    return True


def _pre(r):
    return r["pre"]


def main():
    repo, revision, sums = qwen_identity()
    verify_pins(sums)
    print(f"tokenizer {repo} @ {revision} (sha256 pins verified)")
    print(f"limits: {TIME_LIMIT}s per measured step (cold step includes construction and precomputation), "
          f"RLIMIT_AS {MEMORY_LIMIT >> 30} GiB per child process")
    timed = {}
    for pre in MODES:
        timed[("baseline", "unpruned", pre)] = run("baseline", "time", "unpruned", pre)
    for pre in MODES:
        timed[("baseline", "pruned", pre)] = run("baseline", "time", "pruned", pre)
    base = timed[("baseline", "pruned", "off")]
    print(f"vocabulary load {base['load_s']:.2f}s, trie build {base['trie_s']:.2f}s, "
          f"query compilation {base['compile_s'] * 1000:.1f}ms (one process; the query does not depend on the Env)")
    print("\nTimes in ms. cold total = construct + precompute + prepare + execute (one wall-clock step). "
          "warm = median of 3 further calls on the same Continuation: reuse at the same parser prefix, "
          "NOT reuse between decoding steps.")
    header = (f"{'case':17} {'mode':8} {'pre':5} {'fields':>6} {'reach':>5} {'chains':>6} {'allowed':>7} {'bits≠':>5} | "
              f"{'construct':>9} {'precomp':>9} {'prepare':>9} {'execute':>9} {'cold tot':>9} {'checks':>6} | {'warm exec':>9}")
    print(header)
    print("-" * len(header))

    def row(r):
        if "over_budget" in r:
            print(f"{r['case']:17} {r['mode']:8} {_pre(r):5} OVER BUDGET: {r['over_budget']}")
            return
        c, w = r["cold"], r["warm_median"]
        print(f"{r['case']:17} {r['mode']:8} {_pre(r):5} {r['fields']:6} {r['reachable']:5} {r['chains']:6} "
              f"{r['allowed']['cold']:7} {sum(r['differing_bits'].values()):5} | "
              f"{_ms(c['construct_s'])} {_ms(c['precompute_s'])} {_ms(c['prepare_s'])} {_ms(c['execute_s'])} "
              f"{_ms(c['total_s'])} {c['checks']:6} | {_ms(w['execute_s'])}")

    for key in timed:
        _check(timed[key])
        row(timed[key])
    largest = {}
    for title, cases in SWEEPS:
        print(f"-- {title}")
        stopped = set()
        for case in cases:
            for pre in MODES:
                if pre in stopped:
                    continue
                r = timed[(case, "pruned", pre)] = run(case, "time", "pruned", pre)
                row(r)
                if _check(r):
                    largest[(title, pre)] = case
                else:
                    stopped.add(pre)
        if title.startswith("unrelated"):
            digests = {r["oracle_digest"] for (c, _, _), r in timed.items() if c in cases + ["baseline"] and "oracle_digest" in r}
            assert len(digests) == 1, f"unrelated growth changed the expected mask: {digests}"
            print(f"   expected masks identical across baseline and this sweep (sha256 prefix {digests.pop()})")

    print("\n== Rows and memory (count runs: counters and tracemalloc started before construction)")
    targets = [("baseline", "unpruned"), ("baseline", "pruned")]
    for title, _ in SWEEPS:
        cases = {largest.get((title, pre)) for pre in MODES} - {None}
        targets += [(c, "pruned") for c in sorted(cases)]
    counts = []
    for case, mode in targets:
        for pre in MODES:
            r = run(case, "count", mode, pre)
            _check(r)
            counts.append(r)
    keys = ["checks", "scan_rows", "join_pairs", "select_predicates", "produced_cached", "replayed"]
    print(f"{'case':17} {'mode':8} {'pre':5} {'call':4} | {'boundaries':>10} {'mat. rows':>9} {'retained':>9} {'caches':>6} "
          f"{'peak MB':>7} {'exhausted':>9} | " + " ".join(f"{k[:12]:>12}" for k in keys))
    for r in counts:
        if "over_budget" in r:
            print(f"{r['case']:17} {r['mode']:8} {_pre(r):5} OVER BUDGET: {r['over_budget']}")
            continue
        for label in ("cold", "warm"):
            c = r[label]
            values = {**c["counters"], "checks": c["checks"]}
            print(f"{r['case']:17} {r['mode']:8} {_pre(r):5} {label:4} | {c['boundaries']:10} {c['materialized_rows']:9} "
                  f"{c['retained_rows']:9} {c['caches']:6} {c['tracemalloc_peak_mb']:7.1f} {str(c['exhausted']):>9} | "
                  + " ".join(f"{values.get(k, 0):>12}" for k in keys))
        print(f"{'':39} process max RSS {r['max_rss_mb']:.0f} MB")

    print("\n== cProfile (pruned; from before construction): tottime (s) by category")
    for case, mode in targets:
        if mode != "pruned":
            continue
        for pre in MODES:
            prof = run(case, "cprofile", mode, pre)
            if not _check(prof):
                print(f"{case} pre={pre}: OVER BUDGET: {prof['over_budget']}")
                continue
            for label in ("cold", "warm"):
                p = prof[label]
                groups = ", ".join(f"{k} {v:.3f}" for k, v in sorted(p["groups"].items(), key=lambda kv: -kv[1]))
                print(f"{case} pre={pre} {label}: total {p['total_s']:.3f}; precompute cum "
                      f"{p['precompute_cumulative_s']:.3f}; preparation cum {p['preparation_cumulative_s']:.3f}; {groups}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", nargs=4, metavar=("CASE", "KIND", "MODE", "PRE"))
    options = parser.parse_args()
    if options.child:
        child(*options.child)
    else:
        main()
