#include "env_store.h"

#include <stdexcept>
#include <utility>

namespace harness {

EnvStore::EnvStore(std::set<std::string> initial) { states_.push_back(EnvState{std::move(initial), std::nullopt}); }

int32_t EnvStore::Add(EnvState state) {
  states_.push_back(std::move(state));
  return static_cast<int32_t>(states_.size() - 1);
}

const EnvState& EnvStore::Get(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= states_.size())
    throw std::out_of_range("EnvStore::Get: no environment with id " + std::to_string(id));
  return states_[id];
}

OnComplete CheckSymbols(EnvStore* store) {
  return [store](const std::string& rule, const std::string& text, int64_t, int64_t, int32_t env) {
    if (rule == "variable_use") {
      return store->Get(env).names.count(text) > 0 ? env : xgrammar::kRejectCompletion;
    }
    if (rule == "binder") {
      EnvState declaring{store->Get(env).names, text};
      return store->Add(std::move(declaring));
    }
    if (rule == "let_stmt") {
      const EnvState& before = store->Get(env);
      if (!before.pending) throw std::logic_error("let_stmt completed without a pending binder");
      EnvState after{before.names, std::nullopt};
      after.names.insert(*before.pending);
      return store->Add(std::move(after));
    }
    return env;
  };
}

}  // namespace harness
