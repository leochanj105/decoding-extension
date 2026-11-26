// Tests for constructor lookup with CheckSymbols and the BitWriter::new constructor table
// {BitWriter -> BitWriter, Self -> BitWriter}: in `N { ... }`, N (the record_name rule)
// must be in the table. Environment 0 is {output, len}. Empty field lists only. Only
// failures are printed.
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
static const harness::ConstructorTable kBitWriterConstructors = {{"BitWriter", "BitWriter"}, {"Self", "BitWriter"}};

// Both names in the table are accepted as constructors.
static void TestKnownConstructors() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker by_name(kRust, "root", harness::CheckSymbols(&store, &kBitWriterConstructors));
  CHECK(by_name.TryAppend("{ BitWriter {} }"));
  CHECK(by_name.CanStop());

  PrefixChecker by_self(kRust, "root", harness::CheckSymbols(&store, &kBitWriterConstructors));
  CHECK(by_self.TryAppend("{ Self {} }"));
  CHECK(by_self.CanStop());
}

// Unknown is neither a constructor nor a declared variable, so nothing can follow it:
// the space after it is refused (offset 9).
static void TestUnknownConstructor() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store, &kBitWriterConstructors));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Unknown {} }", &rejected_at));
  CHECK(rejected_at == 9);
}

// After "{ output", " }" ends a variable use of the declared output and is accepted;
// " {} }" would use output as a constructor, which is not in the table, so the '{' is
// refused (offset 1).
static void TestVariableOrConstructor() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker as_variable(kRust, "root", harness::CheckSymbols(&store, &kBitWriterConstructors));
  CHECK(as_variable.TryAppend("{ output"));
  CHECK(as_variable.TryAppend(" }"));
  CHECK(as_variable.CanStop());

  PrefixChecker as_constructor(kRust, "root", harness::CheckSymbols(&store, &kBitWriterConstructors));
  CHECK(as_constructor.TryAppend("{ output"));
  int rejected_at = -1;
  CHECK(!as_constructor.TryAppend(" {} }", &rejected_at));
  CHECK(rejected_at == 1);
}

int main() {
  TestKnownConstructors();
  TestUnknownConstructor();
  TestVariableOrConstructor();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
