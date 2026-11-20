// Tests for variable-use lookup: with CheckVariableUses, a completed variable_use must name
// a variable in its environment; environment 0 is {output, len}. Only completed names are
// checked, so an unfinished unknown name is still accepted (no future-reachability check).
// Only failures are printed.
#include "env_store.h"
#include "prefix_checker.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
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
static const harness::EnvStore kStore({"output", "len"});

// A declared name is accepted, and the program may end after it.
static void TestDeclared() {
  PrefixChecker checker(kRust, "root", harness::CheckVariableUses(&kStore));
  CHECK(checker.TryAppend("{ output }"));
  CHECK(checker.CanStop());
}

// An undeclared name: its completion as a variable_use is rejected at the 'g', but the 'g'
// is still accepted because the name could grow. The space is accepted too, because
// "missing {" could begin a record, whose name is not checked. The '}' is refused
// (offset 10).
static void TestUndeclared() {
  PrefixChecker checker(kRust, "root", harness::CheckVariableUses(&kStore));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ missing }", &rejected_at));
  CHECK(rejected_at == 10);
}

// "{ out" is accepted although "out" is not declared: it may still grow. "put }" makes it
// "output" and is accepted; " }" would end it as the variable "out" and is refused at the
// '}' (offset 1; the space is accepted, as in TestUndeclared).
static void TestUnfinishedName() {
  PrefixChecker grows(kRust, "root", harness::CheckVariableUses(&kStore));
  CHECK(grows.TryAppend("{ out"));
  CHECK(grows.TryAppend("put }"));
  CHECK(grows.CanStop());

  PrefixChecker ends(kRust, "root", harness::CheckVariableUses(&kStore));
  CHECK(ends.TryAppend("{ out"));
  int rejected_at = -1;
  CHECK(!ends.TryAppend(" }", &rejected_at));
  CHECK(rejected_at == 1);
}

// A refused Probe and a refused TryAppend leave the checker equal to a reference checker,
// and the valid continuation "put }" then succeeds.
static void TestRollback() {
  PrefixChecker reference(kRust, "root", harness::CheckVariableUses(&kStore));
  CHECK(reference.TryAppend("{ out"));

  PrefixChecker probed(kRust, "root", harness::CheckVariableUses(&kStore));
  CHECK(probed.TryAppend("{ out"));
  CHECK(!probed.Probe(" }"));
  CHECK(probed.Probe("put }"));
  CHECK(probed.DebugState() == reference.DebugState());
  CHECK(probed.TryAppend("put }"));
  CHECK(probed.CanStop());

  PrefixChecker appended(kRust, "root", harness::CheckVariableUses(&kStore));
  CHECK(appended.TryAppend("{ out"));
  CHECK(!appended.TryAppend(" }"));
  CHECK(appended.DebugState() == reference.DebugState());
  CHECK(appended.TryAppend("put }"));
  CHECK(appended.CanStop());
}

// The refusal after completion: v can only be "ab", so once its completion is rejected at
// 'b' nothing can continue, and 'b' itself is refused (offset 1). The rollback leaves the
// checker as fresh, and "a" is still accepted afterwards.
static void TestRefusedAfterCompletion() {
  const std::string grammar = "root ::= v \"c\"\nv[on_complete] ::= \"ab\"\n";
  auto reject_v = [](const std::string& rule, const std::string&, int64_t, int64_t, int32_t env) {
    return rule == "v" ? xgrammar::kRejectCompletion : env;
  };
  PrefixChecker checker(grammar, "root", reject_v);
  PrefixChecker fresh(grammar, "root", reject_v);
  int rejected_at = -1;
  CHECK(!checker.TryAppend("ab", &rejected_at));
  CHECK(rejected_at == 1);
  CHECK(checker.DebugState() == fresh.DebugState());
  CHECK(checker.TryAppend("a"));
}

// An id that was never added is an error, not an empty environment.
static void TestInvalidId() {
  bool threw = false;
  try {
    kStore.Get(1);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  CHECK(threw);
}

int main() {
  TestDeclared();
  TestUndeclared();
  TestUnfinishedName();
  TestRollback();
  TestRefusedAfterCompletion();
  TestInvalidId();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
