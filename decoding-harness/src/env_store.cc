#include "env_store.h"

#include <stdexcept>
#include <utility>

namespace harness {

EnvStore::EnvStore(std::set<std::string> initial) { states_.push_back(EnvState{std::move(initial)}); }

const EnvState& EnvStore::Get(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= states_.size())
    throw std::out_of_range("EnvStore::Get: no environment with id " + std::to_string(id));
  return states_[id];
}

OnComplete CheckVariableUses(const EnvStore* store) {
  return [store](const std::string& rule, const std::string& text, int64_t, int64_t, int32_t env) {
    if (rule != "variable_use") return env;
    return store->Get(env).names.count(text) > 0 ? env : xgrammar::kRejectCompletion;
  };
}

}  // namespace harness
