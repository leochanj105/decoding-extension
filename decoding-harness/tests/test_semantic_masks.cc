// Integration tests: full next-token masks (ExhaustiveMask over the real Qwen vocabulary
// and stop ids) for the Rust grammar with CheckSymbols or CheckTypes. Each test commits a
// prefix, builds the whole mask, and inspects the entries of a few tokens, found by their
// decoded bytes. Environment 0 is {output, len}. Only failures are printed.
#include "env_store.h"
#include "exhaustive_mask.h"
#include "prefix_checker.h"
#include "vocabulary.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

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
// The real vocabulary, loaded on first use: XGrammar's own statics must be initialized
// first, so it cannot be loaded during static initialization.
static const xgrammar::TokenizerInfo& Qwen() {
  static const xgrammar::TokenizerInfo info =
      harness::LoadQwenTokenizer(std::string(HARNESS_DATA_DIR) + "/qwen2.5-coder-0.5b-instruct");
  return info;
}

// The one token id whose decoded bytes are `bytes`; any other count is a test bug.
static size_t TokenId(const std::string& bytes) {
  const std::vector<std::string>& vocab = Qwen().GetDecodedVocab();
  if (std::count(vocab.begin(), vocab.end(), bytes) != 1) {
    printf("test bug: \"%s\" is not exactly one token\n", bytes.c_str());
    exit(2);
  }
  return std::find(vocab.begin(), vocab.end(), bytes) - vocab.begin();
}

// Symbols: after "{ out", "put" may follow (the name may become "output"), but " }" may
// not (it would end the undeclared variable "out").
static void TestSymbols() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  CHECK(checker.TryAppend("{ out"));
  std::vector<bool> mask = harness::ExhaustiveMask(checker, Qwen().GetDecodedVocab(), Qwen().GetStopTokenIds());
  CHECK(mask[TokenId("put")]);
  CHECK(!mask[TokenId(" }")]);
}

// Types: ';' may end a let only if its initializer has the annotated type.
static void TestTypes() {
  const std::map<std::string, Type> initial = {{"output", Type::kUnknown}, {"len", Type::kUnknown}};
  struct Case {
    const char* prefix;
    bool semicolon_allowed;
  };
  const Case cases[] = {
      {"{ let b: bool = true", true},               // bool initializer for a bool
      {"{ let b: bool = 0", false},                 // an i32 literal for a bool
      {"{ let x: i32 = 0; let b: bool = x", false}, // an i32 variable for a bool
  };
  for (const Case& c : cases) {
    harness::EnvStore store = harness::EnvStore::Typed(initial);
    PrefixChecker checker(kRust, "root", harness::CheckTypes(&store));
    CHECK(checker.TryAppend(c.prefix));
    std::vector<bool> mask = harness::ExhaustiveMask(checker, Qwen().GetDecodedVocab(), Qwen().GetStopTokenIds());
    if (mask[TokenId(";")] != c.semicolon_allowed) {
      printf("FAIL after \"%s\": ';' is %s\n", c.prefix, c.semicolon_allowed ? "denied" : "allowed");
      ++failures;
    }
  }
}

// PrefixSharingMask gives the same mask as ExhaustiveMask, every entry, and leaves the
// checker as it was.
static void TestPrefixSharing() {
  const std::map<std::string, Type> initial = {{"output", Type::kUnknown}, {"len", Type::kUnknown}};
  for (const char* prefix : {"{ let b: bool = true", "{ let b: bool = 0", "{ let x: i32 = 0; let b: bool = x"}) {
    harness::EnvStore store = harness::EnvStore::Typed(initial);
    PrefixChecker checker(kRust, "root", harness::CheckTypes(&store));
    CHECK(checker.TryAppend(prefix));
    std::string before = checker.DebugState();
    std::vector<bool> reference = harness::ExhaustiveMask(checker, Qwen().GetDecodedVocab(), Qwen().GetStopTokenIds());
    std::vector<bool> shared = harness::PrefixSharingMask(checker, Qwen());
    CHECK(shared == reference);
    CHECK(checker.DebugState() == before);
  }
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store));
  CHECK(checker.TryAppend("{ out"));
  std::string before = checker.DebugState();
  std::vector<bool> reference = harness::ExhaustiveMask(checker, Qwen().GetDecodedVocab(), Qwen().GetStopTokenIds());
  std::vector<bool> shared = harness::PrefixSharingMask(checker, Qwen());
  CHECK(shared == reference);
  CHECK(checker.DebugState() == before);
}

int main() {
  TestSymbols();
  TestTypes();
  TestPrefixSharing();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
