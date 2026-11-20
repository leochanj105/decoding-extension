// Tests for let declarations with CheckSymbols, starting from environment 0 = {output,
// len}. A declared name becomes visible only when its let statement completes, so its own
// initializer cannot use it. Only failures are printed.
//
// New environment ids depend on what the store has already allocated, so states are
// compared with a snapshot of the same checker, not with a separate checker.
#include "env_store.h"
#include "prefix_checker.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

using harness::PrefixChecker;

static int failures = 0;

#define CHECK(condition)                                  \
  do {                                                    \
    if (!(condition)) {                                   \
      printf("FAIL line %d: %s\n", __LINE__, #condition); \
      ++failures;                                         \
    }                                                     \
  } while (0)

static std::string ReadRustGrammar() {
  std::ifstream in(HARNESS_SOURCE_DIR "/grammars/rust_fragment_v0.ebnf");
  if (!in) {
    printf("cannot read the Rust grammar\n");
    exit(2);
  }
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

static const std::string kRust = ReadRustGrammar();

// x is declared from output, then used.
static void TestDeclareThenUse() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  CHECK(checker.TryAppend("{ let x = output; x }"));
  CHECK(checker.CanStop());
}

// x is not visible in its own initializer: the ';' after "x" is refused (offset 11).
static void TestOwnInitializer() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ let x = x; x }", &rejected_at));
  CHECK(rejected_at == 11);
}

// Shadowing: the initializer sees the existing len.
static void TestShadowing() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  CHECK(checker.TryAppend("{ let len = len; len }"));
  CHECK(checker.CanStop());
}

// The binder also completes as the partial name "x" on its way to "xy"; that alternative
// dies, and "x" never becomes visible. The final '}' is refused (offset 21).
static void TestPartialBinder() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ let xy = output; x }", &rejected_at));
  CHECK(rejected_at == 21);
}

// A Probe that declares x leaves the checker as it was: x is still not visible, and a
// valid append still succeeds.
static void TestProbe() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  CHECK(checker.TryAppend("{ "));
  std::string before = checker.DebugState();

  CHECK(checker.Probe("let x = output; x }"));
  CHECK(checker.DebugState() == before);
  CHECK(!checker.Probe("x }"));
  CHECK(checker.TryAppend("let y = len; y }"));
  CHECK(checker.CanStop());
}

// A refused TryAppend whose let statement completed before the refusal ('&') leaves the
// checker as it was: x is still not visible, and a valid append still succeeds.
static void TestFailedAppend() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  CHECK(checker.TryAppend("{ "));
  std::string before = checker.DebugState();

  int rejected_at = -1;
  CHECK(!checker.TryAppend("let x = output; x &", &rejected_at));
  CHECK(rejected_at == 18);
  CHECK(checker.DebugState() == before);
  CHECK(!checker.Probe("x }"));
  CHECK(checker.TryAppend("let x = output; x }"));
  CHECK(checker.CanStop());
}

int main() {
  TestDeclareThenUse();
  TestOwnInitializer();
  TestShadowing();
  TestPartialBinder();
  TestProbe();
  TestFailedAppend();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
