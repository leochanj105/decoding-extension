// Environments for the symbol checker. The parser stores only integer environment ids in
// its states; this store maps each id to its contents. Entries never change after they
// are added, so a parser state's id always means the same set of names.
//
// At this step only environment 0 exists (no declarations yet).
#pragma once

#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "prefix_checker.h"

namespace harness {

// What is visible at a point of the program.
struct EnvState {
  std::set<std::string> names;  // declared variable names
};

// Environment id -> immutable EnvState.
class EnvStore {
 public:
  // Environment 0 holds `initial` (e.g. the function's parameter names).
  explicit EnvStore(std::set<std::string> initial);

  // The environment with this id. Throws std::out_of_range for an id that was never added.
  const EnvState& Get(int32_t id) const;

 private:
  std::vector<EnvState> states_;
};

// An OnComplete callback that checks variable uses: a completed variable_use whose text is
// not in its environment is rejected (kRejectCompletion); everything else, and allowed
// uses, keep their environment id unchanged. Only completed names are checked, so an
// unfinished unknown name (e.g. "out" on the way to "output") stays acceptable.
// `store` must outlive the checker that uses the callback.
OnComplete CheckVariableUses(const EnvStore* store);

}  // namespace harness
