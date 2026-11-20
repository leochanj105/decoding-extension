// Tests for type checking with CheckTypes: every let needs an annotation, bool or i32, and
// an initializer of that type (true, false, a plain integer literal, or a variable of that
// type). A typed let that breaks this is refused at its ';', where the let completes.
// Environment 0 is {output, len}, both of unknown type. Only failures are printed.
//
// New environment ids depend on what the store has already allocated, so states are
// compared with a snapshot of the same checker, not with a separate checker.
#include "env_store.h"
#include "prefix_checker.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

using harness::PrefixChecker;
using harness::Type;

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
static const std::map<std::string, Type> kInitial = {{"output", Type::kUnknown}, {"len", Type::kUnknown}};

// Accepted by a fresh type-checking checker, and the program may end.
static bool Accepted(const std::string& program) {
  harness::EnvStore store = harness::EnvStore::Typed(kInitial);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store));
  return checker.TryAppend(program) && checker.CanStop();
}

// Refused by a fresh type-checking checker; the offset of the refused byte.
static int RefusedAt(const std::string& program) {
  harness::EnvStore store = harness::EnvStore::Typed(kInitial);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store));
  int rejected_at = -1;
  checker.TryAppend(program, &rejected_at);
  return rejected_at;
}

// Initializers of the annotated type.
static void TestMatching() {
  CHECK(Accepted("{ let b: bool = true; b }"));
  CHECK(Accepted("{ let x: i32 = 0; x }"));
}

// Initializers of the other type: refused at the ';'.
static void TestMismatch() {
  CHECK(RefusedAt("{ let b: bool = 0; b }") == 17);
  CHECK(RefusedAt("{ let x: i32 = true; x }") == 19);
}

// usize is not supported, as a literal suffix or as an annotation, and len's type is
// unknown: refused at the ';'.
static void TestUnsupported() {
  CHECK(RefusedAt("{ let x: i32 = 0usize; x }") == 21);
  CHECK(RefusedAt("{ let n: usize = 0; n }") == 18);
  CHECK(RefusedAt("{ let x: i32 = len; x }") == 18);
}

// A let without an annotation is refused at the ';' when checking types, and accepted
// when checking symbols only.
static void TestMissingAnnotation() {
  CHECK(RefusedAt("{ let x = 0; x }") == 11);

  harness::EnvStore store({"output", "len"});
  PrefixChecker symbols_only(kRust, "root", harness::CheckSymbols(&store));
  CHECK(symbols_only.TryAppend("{ let x = 0; x }"));
}

// A variable's declared type is used: y can be initialized from x, b cannot (second ';').
static void TestVariableLookup() {
  CHECK(Accepted("{ let x: i32 = 0; let y: i32 = x; y }"));
  CHECK(RefusedAt("{ let x: i32 = 0; let b: bool = x; b }") == 33);
}

// Shadowing: after the second let, x is bool. Its own initializer still sees the old
// i32 x, so `let x: bool = x;` is refused at the second ';'.
static void TestShadowing() {
  CHECK(Accepted("{ let x: i32 = 0; let x: bool = true; let b: bool = x; b }"));
  CHECK(RefusedAt("{ let x: i32 = 0; let x: bool = x; x }") == 33);
}

// A Probe and a refused TryAppend that declare x leave the checker as it was: x is still
// not visible, and a valid append still succeeds.
static void TestRollback() {
  harness::EnvStore store = harness::EnvStore::Typed(kInitial);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store));
  CHECK(checker.TryAppend("{ "));
  std::string before = checker.DebugState();

  CHECK(checker.Probe("let x: i32 = 0; x }"));
  CHECK(checker.DebugState() == before);
  CHECK(!checker.Probe("x }"));

  int rejected_at = -1;
  CHECK(!checker.TryAppend("let x: i32 = true;", &rejected_at));
  CHECK(rejected_at == 17);
  CHECK(checker.DebugState() == before);

  CHECK(checker.TryAppend("let x: i32 = 0; x }"));
  CHECK(checker.CanStop());
}

int main() {
  TestMatching();
  TestMismatch();
  TestUnsupported();
  TestMissingAnnotation();
  TestVariableLookup();
  TestShadowing();
  TestRollback();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
