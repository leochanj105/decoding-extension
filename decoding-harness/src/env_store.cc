#include "env_store.h"

#include <cctype>
#include <stdexcept>
#include <utility>

namespace harness {

EnvStore::EnvStore(std::set<std::string> initial) {
  EnvState first;
  for (const auto& name : initial) first.names[name] = Type::kUnknown;
  states_.push_back(std::move(first));
}

EnvStore EnvStore::Typed(std::map<std::string, Type> initial) {
  EnvStore store({});
  store.states_[0].names = std::move(initial);
  return store;
}

int32_t EnvStore::Add(EnvState state) {
  states_.push_back(std::move(state));
  return static_cast<int32_t>(states_.size() - 1);
}

const EnvState& EnvStore::Get(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= states_.size())
    throw std::out_of_range("EnvStore::Get: no environment with id " + std::to_string(id));
  return states_[id];
}

// The steps of the checkers, one per hooked rule. Each takes the completed rule's env id
// and returns the id its parent continues with, or kRejectCompletion.
namespace {

enum class Checking { kSymbols, kTypes };

// variable_use: the name must be visible (a pending declaration is not).
int32_t LookUpVariable(const EnvStore& store, int32_t env, const std::string& name) {
  return store.Get(env).names.count(name) > 0 ? env : xgrammar::kRejectCompletion;
}

// binder: remember the declared name for this let; nothing collected for it yet.
int32_t BeginDeclaration(EnvStore* store, int32_t env, const std::string& name) {
  EnvState declaring = store->Get(env);
  declaring.pending = name;
  declaring.annotation = std::nullopt;
  declaring.expr_type = std::nullopt;
  return store->Add(std::move(declaring));
}

// record_name: the constructor must be in the table, when a table is given. When field
// labels are checked too, the literal's struct becomes current_struct; a literal inside
// another one is rejected (nesting is not supported yet).
int32_t LookUpConstructor(EnvStore* store, const ConstructorTable* constructors, const FieldTable* fields,
                          int32_t env, const std::string& name) {
  if (constructors == nullptr) return env;
  auto it = constructors->find(name);
  if (it == constructors->end()) return xgrammar::kRejectCompletion;
  if (fields == nullptr) return env;
  const EnvState& current = store->Get(env);
  if (current.current_struct) return xgrammar::kRejectCompletion;
  EnvState building = current;
  building.current_struct = it->second;
  return store->Add(std::move(building));
}

// field_label: the label must be a field of the struct being built.
int32_t LookUpField(const EnvStore& store, const FieldTable* fields, int32_t env, const std::string& label) {
  if (fields == nullptr) return env;
  const EnvState& current = store.Get(env);
  if (!current.current_struct) return xgrammar::kRejectCompletion;
  auto it = fields->find(*current.current_struct);
  if (it == fields->end() || it->second.count(label) == 0) return xgrammar::kRejectCompletion;
  return env;
}

// record: the literal is finished; a later, separate literal may start.
int32_t EndRecord(EnvStore* store, const FieldTable* fields, int32_t env) {
  if (fields == nullptr || !store->Get(env).current_struct) return env;
  EnvState done = store->Get(env);
  done.current_struct = std::nullopt;
  return store->Add(std::move(done));
}

// type_name: the let's annotation.
int32_t RecordAnnotation(EnvStore* store, int32_t env, const std::string& type_name) {
  EnvState annotated = store->Get(env);
  annotated.annotation = type_name == "bool" ? Type::kBool : type_name == "i32" ? Type::kI32 : Type::kUnknown;
  return store->Add(std::move(annotated));
}

bool IsDigits(const std::string& text) {
  if (text.empty()) return false;
  for (char c : text)
    if (!std::isdigit(static_cast<unsigned char>(c))) return false;
  return true;
}

// The type of a completed expression, from its text. The grammar guarantees that the text
// is a whole expression, so a name here is exactly a variable use.
Type ExpressionType(const EnvState& env, const std::string& text) {
  if (text == "true" || text == "false") return Type::kBool;
  if (IsDigits(text)) return Type::kI32;
  auto it = env.names.find(text);
  if (it != env.names.end()) return it->second;
  return Type::kUnknown;  // a compound expression, a suffixed literal, None, ...
}

// expr: the type of the expression just completed (unchanged id if already recorded).
int32_t RecordExpressionType(EnvStore* store, int32_t env, const std::string& text) {
  const EnvState& current = store->Get(env);
  Type type = ExpressionType(current, text);
  if (current.expr_type == type) return env;
  EnvState typed = current;
  typed.expr_type = type;
  return store->Add(std::move(typed));
}

// let_stmt: publish the pending name. When checking types, the annotation must be bool or
// i32 and the initializer must have that type; the name gets the annotated type.
int32_t CompleteDeclaration(EnvStore* store, int32_t env, Checking checking) {
  const EnvState& before = store->Get(env);
  if (!before.pending) throw std::logic_error("let_stmt completed without a pending binder");
  Type type = Type::kUnknown;
  if (checking == Checking::kTypes) {
    bool supported = before.annotation == Type::kBool || before.annotation == Type::kI32;
    if (!supported || before.expr_type != before.annotation) return xgrammar::kRejectCompletion;
    type = *before.annotation;
  }
  EnvState after = before;
  after.names[*before.pending] = type;
  after.pending = std::nullopt;
  after.annotation = std::nullopt;
  after.expr_type = std::nullopt;
  return store->Add(std::move(after));
}

// The OnComplete callback: dispatch each hooked rule to its step. Without type checking,
// type_name and expr keep their id.
OnComplete MakeChecker(EnvStore* store, Checking checking, const ConstructorTable* constructors,
                       const FieldTable* fields) {
  if (fields != nullptr && constructors == nullptr)
    throw std::invalid_argument("a field table needs a constructor table to resolve struct names");
  return [store, checking, constructors, fields](const std::string& rule, const std::string& text, int64_t,
                                                 int64_t, int32_t env) {
    if (rule == "variable_use") return LookUpVariable(*store, env, text);
    if (rule == "record_name") return LookUpConstructor(store, constructors, fields, env, text);
    if (rule == "field_label") return LookUpField(*store, fields, env, text);
    if (rule == "record") return EndRecord(store, fields, env);
    if (rule == "binder") return BeginDeclaration(store, env, text);
    if (rule == "let_stmt") return CompleteDeclaration(store, env, checking);
    if (checking == Checking::kTypes && rule == "type_name") return RecordAnnotation(store, env, text);
    if (checking == Checking::kTypes && rule == "expr") return RecordExpressionType(store, env, text);
    return env;
  };
}

}  // namespace

OnComplete CheckSymbols(EnvStore* store, const ConstructorTable* constructors, const FieldTable* fields) {
  return MakeChecker(store, Checking::kSymbols, constructors, fields);
}

OnComplete CheckTypes(EnvStore* store, const ConstructorTable* constructors, const FieldTable* fields) {
  return MakeChecker(store, Checking::kTypes, constructors, fields);
}

}  // namespace harness
