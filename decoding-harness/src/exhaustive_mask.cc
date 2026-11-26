#include "exhaustive_mask.h"

#include <stdexcept>

namespace harness {

std::vector<bool> ExhaustiveMask(Checker& checker, const std::vector<std::string>& decoded_vocab,
                                 const std::vector<int32_t>& eos_token_ids) {
  std::vector<bool> is_eos(decoded_vocab.size(), false);
  for (int32_t id : eos_token_ids) {
    if (id < 0 || static_cast<size_t>(id) >= decoded_vocab.size())
      throw std::invalid_argument("an eos token id is outside the vocabulary");
    is_eos[id] = true;
  }

  std::vector<bool> mask(decoded_vocab.size());
  for (size_t id = 0; id < decoded_vocab.size(); ++id) {
    if (is_eos[id]) {
      mask[id] = checker.CanStop();
    } else if (decoded_vocab[id].empty()) {
      mask[id] = false;
    } else {
      mask[id] = checker.Probe(decoded_vocab[id]);
    }
  }
  return mask;
}

std::vector<bool> PrefixSharingMask(Checker& checker, const xgrammar::TokenizerInfo& info) {
  std::vector<bool> mask(info.GetVocabSize(), false);
  const bool can_stop = checker.CanStop();
  for (int32_t id : info.GetStopTokenIds()) mask[id] = can_stop;

  const std::vector<std::pair<int32_t, std::string>>& sorted = info.GetSortedDecodedVocab();
  std::string path;  // bytes accepted beyond the starting state, still in the checker
  size_t i = 0;
  while (i < sorted.size()) {
    const int32_t id = sorted[i].first;
    const std::string& bytes = sorted[i].second;

    // Back to the longest common prefix of the path and this token.
    size_t common = 0;
    while (common < path.size() && common < bytes.size() && path[common] == bytes[common]) ++common;
    checker.Rollback(static_cast<int>(path.size() - common));
    path.resize(common);

    // Append the rest, one byte at a time.
    bool refused = false;
    while (path.size() < bytes.size()) {
      if (!checker.TryAppend(std::string_view(&bytes[path.size()], 1))) {
        refused = true;
        break;
      }
      path.push_back(bytes[path.size()]);
    }
    if (!refused) {
      mask[id] = true;
      ++i;
      continue;
    }

    // The checker is at `path`; the byte after it was refused. Every token starting with
    // path + that byte is refused too: they follow this one in byte order.
    const size_t refused_len = path.size() + 1;
    do {
      ++i;
    } while (i < sorted.size() && sorted[i].second.compare(0, refused_len, bytes, 0, refused_len) == 0);
  }

  checker.Rollback(static_cast<int>(path.size()));
  return mask;
}

}  // namespace harness
