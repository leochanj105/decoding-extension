// Token masks computed by trying every token: one entry per token id, true if the token
// may come next after the checker's current prefix. Uses only the checker (ExhaustiveMask:
// CanStop and Probe; PrefixSharingMask: CanStop, TryAppend and Rollback), never XGrammar's
// own mask code.
#pragma once

#include <xgrammar/xgrammar.h>

#include <cstdint>
#include <string>
#include <vector>

#include "checker.h"

namespace harness {

// For each id, in this order (the same rules as GreedyDecode):
//   - an id in eos_token_ids: allowed iff checker.CanStop(); its bytes are not used;
//   - empty bytes (e.g. padding ids): denied;
//   - otherwise: allowed iff checker.Probe(decoded_vocab[id]).
// Every token is checked from the same prefix: Probe leaves the checker as it was,
// so the checker is unchanged afterwards.
// Throws std::invalid_argument if an eos id is not in [0, decoded_vocab.size()).
std::vector<bool> ExhaustiveMask(Checker& checker, const std::vector<std::string>& decoded_vocab,
                                 const std::vector<int32_t>& eos_token_ids);

// The same mask as ExhaustiveMask(checker, info.GetDecodedVocab(), info.GetStopTokenIds()),
// computed by sharing byte prefixes between tokens:
//   - stop ids: allowed iff checker.CanStop() at the starting prefix;
//   - every other token with bytes is in info.GetSortedDecodedVocab(), as (id, bytes) in
//     byte order; empty-byte ids (Qwen's padding) are not, and stay denied.
// The tokens are visited in that order. The checker keeps the bytes it accepted on the
// current path: for each token it rolls back to the longest common prefix of that path and
// the token, then appends the token's remaining bytes one at a time. If a byte is refused,
// every following token that starts with the path plus that byte is denied and skipped.
// A rejected rule completion that does not refuse a byte causes no skip.
// At the end the checker is rolled back to its starting state.
std::vector<bool> PrefixSharingMask(Checker& checker, const xgrammar::TokenizerInfo& info);

}  // namespace harness
