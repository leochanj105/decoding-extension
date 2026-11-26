// Tests for opt-in move checking with CheckTypes, for BitWriter::new. With Copy types
// {bool, i32, usize}: a shorthand field moves a non-Copy value (output), copies a Copy one
// (len), and a method receiver (output in output.is_none()) is only borrowed. Using a moved
// variable is rejected. Every literal sets all four fields. Only failures are printed.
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
// The BitWriter::new tables, from bitwriter_new.prompt.txt.
static const harness::ConstructorTable kConstructors = {{"BitWriter", "BitWriter"}, {"Self", "BitWriter"}};
static const harness::FieldTable kFields = {
    {"BitWriter",
     {{"output", "Option<&'a mut [u8]>"}, {"len", "usize"}, {"cur_bit", "usize"}, {"count_only", "bool"}}},
};
static const harness::MethodTable kMethods = {{{"Option<&'a mut [u8]>", "is_none"}, "bool"}};
static const std::map<std::string, Type> kParameters = {{"output", Type{"Option<&'a mut [u8]>"}},
                                                         {"len", Type{"usize"}}};
static const harness::CopyTypes kCopyTypes = {"bool", "i32", "usize"};

// output is moved by the shorthand field, then used as a receiver: with ownership checking,
// the '.' after the second output is refused (offset 35).
static void TestMoveThenUse() {
  harness::EnvStore store = harness::EnvStore::Typed(kParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods, &kCopyTypes));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { output, count_only: output.is_none(), len, cur_bit: 0 } }", &rejected_at));
  CHECK(rejected_at == 35);
}

// The same body without ownership checking is accepted.
static void TestMoveThenUseWithoutOwnership() {
  harness::EnvStore store = harness::EnvStore::Typed(kParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods));
  CHECK(checker.TryAppend("{ Self { output, count_only: output.is_none(), len, cur_bit: 0 } }"));
  CHECK(checker.CanStop());
}

// Borrow first, then move: accepted.
static void TestUseThenMove() {
  harness::EnvStore store = harness::EnvStore::Typed(kParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods, &kCopyTypes));
  CHECK(checker.TryAppend("{ Self { count_only: output.is_none(), output, len, cur_bit: 0 } }"));
  CHECK(checker.CanStop());
}

// len is a usize, which is Copy: after the shorthand len, it is still available.
static void TestCopyIsNotMoved() {
  harness::EnvStore store = harness::EnvStore::Typed(kParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods, &kCopyTypes));
  CHECK(checker.TryAppend("{ Self { len, cur_bit: len, count_only: output.is_none(), output } }"));
  CHECK(checker.CanStop());
}

// A probe that moves output leaves it available: the following append borrows it, then
// moves it.
static void TestProbeDoesNotMove() {
  harness::EnvStore store = harness::EnvStore::Typed(kParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods, &kCopyTypes));
  CHECK(checker.TryAppend("{ Self { "));
  CHECK(checker.Probe("output,"));
  CHECK(checker.TryAppend("count_only: output.is_none(), output, len, cur_bit: 0 } }"));
  CHECK(checker.CanStop());
}

int main() {
  TestMoveThenUse();
  TestMoveThenUseWithoutOwnership();
  TestUseThenMove();
  TestCopyIsNotMoved();
  TestProbeDoesNotMove();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
