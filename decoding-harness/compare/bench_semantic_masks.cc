// Latency of ExhaustiveMask with semantic checks: the Rust grammar with CheckSymbols or
// CheckTypes, over the real Qwen vocabulary and stop ids, at the prefixes of
// semantic_cases.h.
//
// Per prefix: 1 warmup run (not recorded), then kRuns runs. Each run builds a fresh store
// and checker, so environment records allocated by earlier masks' probes do not
// accumulate, and commits the prefix; then one ExhaustiveMask call is timed. Not timed:
// loading the vocabulary, building the store and checker, committing the prefix, and
// checking the expected mask entry afterwards.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench_timing.h"
#include "exhaustive_mask.h"
#include "semantic_cases.h"
#include "vocabulary.h"

using namespace harness;

static const int kRuns = 20;

int main() {
  const std::string rust = ReadRustGrammar();
  const xgrammar::TokenizerInfo info =
      LoadQwenTokenizer(std::string(HARNESS_DATA_DIR) + "/qwen2.5-coder-0.5b-instruct");
  const std::vector<std::string>& vocab = info.GetDecodedVocab();
  const std::vector<int32_t>& stops = info.GetStopTokenIds();

  printf("%-8s %-36s %6s %12s %12s %12s\n", "mode", "prefix", "runs", "median (us)", "mean (us)", "max (us)");
  for (const SemanticCase& c : SemanticCases()) {
    const size_t token_id = std::find(vocab.begin(), vocab.end(), c.token) - vocab.begin();
    std::vector<double> us;
    for (int run = 0; run <= kRuns; ++run) {  // run 0 is the warmup
      SemanticChecker s(rust, c.mode);
      if (!s.checker.TryAppend(c.prefix)) throw std::runtime_error("prefix refused");

      Clock::time_point t0 = Clock::now();
      std::vector<bool> mask = ExhaustiveMask(s.checker, vocab, stops);
      double t = MicrosSince(t0);

      // Outside timing: the expected entry (also keeps the result used).
      if (mask[token_id] != c.allowed) throw std::runtime_error("unexpected mask entry");
      if (run > 0) us.push_back(t);
    }
    printf("%-8s %-36s %6zu %12.0f %12.0f %12.0f\n", c.mode.c_str(), ("\"" + c.prefix + "\"").c_str(), us.size(),
           Median(us), Mean(us), Max(us));
  }
  return 0;
}
