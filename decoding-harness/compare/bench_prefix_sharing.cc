// PrefixSharingMask against ExhaustiveMask (the reference), on the prefixes of
// semantic_cases.h with the real Qwen vocabulary and stop ids.
//
// Per prefix, each on a fresh store and checker with the prefix committed:
//   1. both masks are computed once and compared bit by bit (all vocabulary entries);
//   2. after each mask call, the checker's state, CommittedBytes and CanStop equal those
//      before it;
//   3. latency: 1 warmup run (not recorded), then kRuns timed runs per implementation;
//      only the mask call is timed (GetSortedDecodedVocab is built with the tokenizer);
//   4. attempted byte advances, in a separate untimed run through CountingChecker: the
//      bytes ExhaustiveMask passes to Probe and PrefixSharingMask passes to TryAppend,
//      counting a refused byte once and the bytes after it not at all.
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

// Forwards to another checker, counting the bytes fed to the parser.
class CountingChecker : public Checker {
 public:
  explicit CountingChecker(Checker& inner) : inner_(inner) {}
  int64_t probe_bytes = 0;
  int64_t append_bytes = 0;

  bool TryAppend(std::string_view bytes, int* rejected_at = nullptr) override {
    int at = -1;
    bool ok = inner_.TryAppend(bytes, &at);
    append_bytes += ok ? static_cast<int64_t>(bytes.size()) : at + 1;
    if (rejected_at != nullptr) *rejected_at = at;
    return ok;
  }
  bool Probe(std::string_view bytes, int* rejected_at = nullptr) override {
    int at = -1;
    bool ok = inner_.Probe(bytes, &at);
    probe_bytes += ok ? static_cast<int64_t>(bytes.size()) : at + 1;
    if (rejected_at != nullptr) *rejected_at = at;
    return ok;
  }
  void Rollback(int bytes) override { inner_.Rollback(bytes); }
  bool CanStop() const override { return inner_.CanStop(); }
  int64_t CommittedBytes() const override { return inner_.CommittedBytes(); }

 private:
  Checker& inner_;
};

struct Snapshot {
  std::string state;
  int64_t committed;
  bool can_stop;
  bool operator==(const Snapshot& o) const {
    return state == o.state && committed == o.committed && can_stop == o.can_stop;
  }
};

static Snapshot Take(const PrefixChecker& c) { return {c.DebugState(), c.CommittedBytes(), c.CanStop()}; }

int main() {
  const std::string rust = ReadRustGrammar();
  const xgrammar::TokenizerInfo info =
      LoadQwenTokenizer(std::string(HARNESS_DATA_DIR) + "/qwen2.5-coder-0.5b-instruct");
  const std::vector<std::string>& vocab = info.GetDecodedVocab();
  const std::vector<int32_t>& stops = info.GetStopTokenIds();

  printf("%-8s %-36s %10s %9s %13s %13s %13s %13s\n", "mode", "prefix", "same bits", "restored",
         "exhaust. (us)", "sharing (us)", "exh. bytes", "shar. bytes");
  for (const SemanticCase& c : SemanticCases()) {
    // 1 and 2: one call of each, compared bit by bit, with restoration checked.
    std::vector<bool> reference, shared;
    bool restored = true;
    {
      SemanticChecker s(rust, c.mode);
      if (!s.checker.TryAppend(c.prefix)) throw std::runtime_error("prefix refused");
      Snapshot before = Take(s.checker);
      reference = ExhaustiveMask(s.checker, vocab, stops);
      restored = restored && Take(s.checker) == before;
      shared = PrefixSharingMask(s.checker, info);
      restored = restored && Take(s.checker) == before;
    }
    size_t differing = 0;
    for (size_t id = 0; id < reference.size(); ++id) differing += reference[id] != shared[id];
    bool same = reference.size() == shared.size() && reference.size() == static_cast<size_t>(info.GetVocabSize()) &&
                differing == 0;

    // 3: latency of each implementation.
    std::vector<double> exhaustive_us, sharing_us;
    for (int run = 0; run <= kRuns; ++run) {  // run 0 is the warmup
      SemanticChecker s(rust, c.mode);
      if (!s.checker.TryAppend(c.prefix)) throw std::runtime_error("prefix refused");
      Clock::time_point t0 = Clock::now();
      std::vector<bool> mask = ExhaustiveMask(s.checker, vocab, stops);
      double t = MicrosSince(t0);
      if (mask != reference) throw std::runtime_error("ExhaustiveMask changed");
      if (run > 0) exhaustive_us.push_back(t);
    }
    for (int run = 0; run <= kRuns; ++run) {
      SemanticChecker s(rust, c.mode);
      if (!s.checker.TryAppend(c.prefix)) throw std::runtime_error("prefix refused");
      Clock::time_point t0 = Clock::now();
      std::vector<bool> mask = PrefixSharingMask(s.checker, info);
      double t = MicrosSince(t0);
      if (mask != reference) throw std::runtime_error("PrefixSharingMask differs");
      if (run > 0) sharing_us.push_back(t);
    }

    // 4: attempted byte advances, untimed.
    int64_t exhaustive_bytes = 0, sharing_bytes = 0;
    {
      SemanticChecker s(rust, c.mode);
      s.checker.TryAppend(c.prefix);
      CountingChecker counting(s.checker);
      ExhaustiveMask(counting, vocab, stops);
      exhaustive_bytes = counting.probe_bytes;
    }
    {
      SemanticChecker s(rust, c.mode);
      s.checker.TryAppend(c.prefix);
      CountingChecker counting(s.checker);
      PrefixSharingMask(counting, info);
      sharing_bytes = counting.append_bytes;
    }

    printf("%-8s %-36s %10s %9s %13.0f %13.0f %13lld %13lld\n", c.mode.c_str(), ("\"" + c.prefix + "\"").c_str(),
           same ? "yes" : ("NO:" + std::to_string(differing)).c_str(), restored ? "yes" : "NO", Median(exhaustive_us),
           Median(sharing_us), static_cast<long long>(exhaustive_bytes), static_cast<long long>(sharing_bytes));
  }
  return 0;
}
