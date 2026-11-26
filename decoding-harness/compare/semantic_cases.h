// The prefixes the semantic mask benchmarks use, and a checker for each mode, on the Rust
// grammar. Environment 0 is {output, len} (unknown types when checking types).
#pragma once

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "env_store.h"
#include "prefix_checker.h"

struct SemanticCase {
  std::string mode;    // "symbols" or "types"
  std::string prefix;  // committed before the mask
  std::string token;   // one token whose mask entry is known
  bool allowed;
};

inline std::vector<SemanticCase> SemanticCases() {
  return {
      {"symbols", "{ out", "put", true},
      {"types", "{ let b: bool = true", ";", true},
      {"types", "{ let b: bool = 0", ";", false},
      {"types", "{ let x: i32 = 0; let b: bool = x", ";", false},
  };
}

inline std::string ReadRustGrammar() {
  std::ifstream in(HARNESS_SOURCE_DIR "/grammars/rust_fragment_v0.ebnf");
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

// A fresh store and a checker that uses it, for one mode. Not copyable: the checker's
// callback points at this store.
struct SemanticChecker {
  harness::EnvStore store;
  harness::PrefixChecker checker;

  SemanticChecker(const std::string& grammar, const std::string& mode)
      : store(mode == "types" ? harness::EnvStore::Typed({{"output", harness::Type::kUnknown},
                                                           {"len", harness::Type::kUnknown}})
                              : harness::EnvStore({"output", "len"})),
        checker(grammar, "root", mode == "types" ? harness::CheckTypes(&store) : harness::CheckSymbols(&store)) {}
  SemanticChecker(const SemanticChecker&) = delete;
  SemanticChecker& operator=(const SemanticChecker&) = delete;
};
