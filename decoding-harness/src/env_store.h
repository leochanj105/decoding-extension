// Environments for the symbol checker. The parser stores only integer environment ids in
// its states; this store maps each id to its contents. Records never change after they
// are added and ids are never reused, so a parser state's id always means the same thing.
//
// Records added for input that is later rolled back (a Probe, a refused TryAppend) stay
// in the store but are no longer referenced by any parser state.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "prefix_checker.h"

namespace harness {

// What is visible at a point of the program.
struct EnvState {
  std::set<std::string> names;         // visible variable names
  std::optional<std::string> pending;  // name declared by an unfinished let; not yet visible
};

// Environment id -> immutable EnvState.
class EnvStore {
 public:
  // Environment 0 holds `initial` (e.g. the function's parameter names).
  explicit EnvStore(std::set<std::string> initial);

  // Adds a record and returns its new id.
  int32_t Add(EnvState state);

  // The environment with this id. Throws std::out_of_range for an id that was never added.
  const EnvState& Get(int32_t id) const;

 private:
  std::vector<EnvState> states_;
};

// The OnComplete callback for the Rust fragment's symbol rules:
//   variable_use  its text must be in names (pending is not visible); otherwise the
//                 completion is rejected (kRejectCompletion). The id is unchanged.
//   binder        a new record: the same names, pending = the declared name.
//   let_stmt      a new record: names plus the pending name, nothing pending.
//   other rules   the id is unchanged.
// Only completed names are checked, so an unfinished unknown name (e.g. "out" on the way
// to "output") stays acceptable. `store` must outlive the checker that uses the callback.
OnComplete CheckSymbols(EnvStore* store);

}  // namespace harness
