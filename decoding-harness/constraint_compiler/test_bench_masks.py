"""Tests for the benchmark's handling of child processes (bench_masks._run_child).
Run from decoding-harness/:
    python3 -m unittest constraint_compiler.test_bench_masks
"""

import json
import sys
import unittest

from .bench_masks import ChildFailed, _run_child

LABEL = {"case": "c", "kind": "time", "mode": "pruned", "pre": "off"}


def python(code):
    return [sys.executable, "-c", code]


class ChildFailures(unittest.TestCase):
    def test_ordinary_failure_fails_the_benchmark_with_stderr(self):
        code = "import sys; print('partial'); sys.stderr.write('Traceback ...\\nValueError: boom\\n'); sys.exit(1)"
        with self.assertRaises(ChildFailed) as caught:
            _run_child(python(code), LABEL, timeout=30)
        self.assertIn("exit status 1", str(caught.exception))
        self.assertIn("ValueError: boom", str(caught.exception))

    def test_timeout_is_over_budget(self):
        result = _run_child(python("import time; time.sleep(30)"), LABEL, timeout=0.5)
        self.assertEqual(result, {**LABEL, "over_budget": "child process timeout (0.5s)"})

    def test_limit_reported_by_the_child_is_over_budget(self):
        reported = {**LABEL, "over_budget": "over 60s"}
        self.assertEqual(_run_child(python(f"print({json.dumps(json.dumps(reported))})"), LABEL, timeout=30), reported)

    def test_signal_without_a_recognized_limit_fails(self):
        with self.assertRaises(ChildFailed):
            _run_child(python("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"), LABEL, timeout=30)


if __name__ == "__main__":
    unittest.main()
