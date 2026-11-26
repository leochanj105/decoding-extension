#include "env_store.h"

#include <cctype>
#include <stdexcept>
#include <utility>

namespace harness {

EnvStore::EnvStore(std::set<std::string> initial) {
  EnvState first;
  for (const auto& name : initial) first.names[name] = Binding{Type::kUnknown};
  states_.push_back(std::move(first));
}

EnvStore EnvStore::Typed(std::map<std::string, Type> initial) {
  EnvStore store({});
  for (const auto& [name, type] : initial) store.states_[0].names[name] = Binding{type};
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

// variable_use: the name must be visible (a pending declaration is not), and, when ownership
// is checked, not moved. When methods are checked, its type is recorded: it may be a method
// call's receiver. A use here never moves the value.
int32_t LookUpVariable(EnvStore* store, const MethodTable* methods, const CopyTypes* copy_types, int32_t env,
                       const std::string& name) {
  const EnvState& current = store->Get(env);
  auto it = current.names.find(name);
  if (it == current.names.end()) return xgrammar::kRejectCompletion;
  if (copy_types != nullptr && it->second.moved) return xgrammar::kRejectCompletion;
  if (methods == nullptr) return env;
  EnvState used = current;
  used.variable_type = it->second.type;
  return store->Add(std::move(used));
}

// method_name: look the method up on the receiver's type (the variable just used). A known
// receiver type without this method is rejected; an unknown one leaves the call untyped.
int32_t LookUpMethod(EnvStore* store, const MethodTable* methods, int32_t env, const std::string& name) {
  if (methods == nullptr) return env;
  const EnvState& current = store->Get(env);
  if (!current.variable_type || *current.variable_type == Type::kUnknown) return env;
  auto it = methods->find({current.variable_type->name, name});
  if (it == methods->end()) return xgrammar::kRejectCompletion;
  EnvState called = current;
  called.call_type = Type{it->second};
  return store->Add(std::move(called));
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

// A type as written in an annotation or a field table.
Type TypeFromName(const std::string& name) { return Type{name}; }

// field_label: the label must be a field of the struct being built. When checking types,
// the field's declared type becomes the expected type of its value.
int32_t LookUpField(EnvStore* store, const FieldTable* fields, Checking checking, int32_t env,
                    const std::string& label) {
  if (fields == nullptr) return env;
  const EnvState& current = store->Get(env);
  if (!current.current_struct) return xgrammar::kRejectCompletion;
  auto it = fields->find(*current.current_struct);
  if (it == fields->end()) return xgrammar::kRejectCompletion;
  auto field = it->second.find(label);
  if (field == it->second.end()) return xgrammar::kRejectCompletion;
  if (checking != Checking::kTypes) return env;
  EnvState expecting = current;
  expecting.expected_field_type = TypeFromName(field->second);
  return store->Add(std::move(expecting));
}

// shorthand_field: `name` is both the field and its value. It must be a field of the struct
// being built and a visible variable; when both types are known, they must be equal. When
// ownership is checked, the variable must not be moved, and a value whose type is not Copy
// is moved into the field.
int32_t CheckShorthandField(EnvStore* store, const FieldTable* fields, const CopyTypes* copy_types, int32_t env,
                            const std::string& name) {
  if (fields == nullptr) return env;
  const EnvState& current = store->Get(env);
  if (!current.current_struct) return xgrammar::kRejectCompletion;
  auto it = fields->find(*current.current_struct);
  if (it == fields->end()) return xgrammar::kRejectCompletion;
  auto field = it->second.find(name);
  if (field == it->second.end()) return xgrammar::kRejectCompletion;
  auto variable = current.names.find(name);
  if (variable == current.names.end()) return xgrammar::kRejectCompletion;
  const Binding& binding = variable->second;
  Type declared = TypeFromName(field->second);
  bool both_known = declared != Type::kUnknown && binding.type != Type::kUnknown;
  if (both_known && declared != binding.type) return xgrammar::kRejectCompletion;
  if (copy_types == nullptr) return env;
  if (binding.moved) return xgrammar::kRejectCompletion;
  if (copy_types->count(binding.type.name) > 0) return env;  // copied, not moved
  EnvState moved = current;
  moved.names[name].moved = true;
  return store->Add(std::move(moved));
}

// Whether a value of type `actual` may be used where `expected` is required: the same type,
// or the integer literal 0 where an integer type is expected.
bool Compatible(const Type& expected, const std::optional<Type>& actual) {
  if (!actual) return false;
  if (*actual == expected) return true;
  return *actual == Type::kIntegerLiteral && (expected == Type::kI32 || expected == Type::kUsize);
}

// field: an explicit field's value must be compatible with the declared type, when that
// type is bool, i32 or usize (other types are not checked yet). Shorthand fields set no
// expected type.
int32_t CompleteField(EnvStore* store, int32_t env) {
  const EnvState& current = store->Get(env);
  if (!current.expected_field_type) return env;
  Type expected = *current.expected_field_type;
  bool checked = expected == Type::kBool || expected == Type::kI32 || expected == Type::kUsize;
  if (checked && !Compatible(expected, current.expr_type)) return xgrammar::kRejectCompletion;
  EnvState done = current;
  done.expected_field_type = std::nullopt;
  return store->Add(std::move(done));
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
  annotated.annotation = TypeFromName(type_name);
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
  if (text == "0") return Type::kIntegerLiteral;  // typed by context
  if (IsDigits(text)) return Type::kI32;
  auto it = env.names.find(text);
  if (it != env.names.end()) return it->second.type;
  return Type::kUnknown;  // a compound expression, a suffixed literal, None, ...
}

// expr: the type of the expression just completed (unchanged id if already recorded). An
// expression that is a method call takes the call's return type, which is then consumed.
int32_t RecordExpressionType(EnvStore* store, int32_t env, const std::string& text) {
  const EnvState& current = store->Get(env);
  Type type = ExpressionType(current, text);
  if (type == Type::kUnknown && current.call_type) type = *current.call_type;
  if (current.expr_type == type && !current.call_type) return env;
  EnvState typed = current;
  typed.expr_type = type;
  typed.call_type = std::nullopt;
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
    if (!supported || !Compatible(*before.annotation, before.expr_type)) return xgrammar::kRejectCompletion;
    type = *before.annotation;
  }
  EnvState after = before;
  after.names[*before.pending] = Binding{type};  // a new binding starts available
  after.pending = std::nullopt;
  after.annotation = std::nullopt;
  after.expr_type = std::nullopt;
  return store->Add(std::move(after));
}

// The OnComplete callback: dispatch each hooked rule to its step. Without type checking,
// type_name and expr keep their id.
OnComplete MakeChecker(EnvStore* store, Checking checking, const ConstructorTable* constructors,
                       const FieldTable* fields, const MethodTable* methods, const CopyTypes* copy_types) {
  if (fields != nullptr && constructors == nullptr)
    throw std::invalid_argument("a field table needs a constructor table to resolve struct names");
  return [store, checking, constructors, fields, methods, copy_types](
             const std::string& rule, const std::string& text, int64_t, int64_t, int32_t env) {
    if (rule == "variable_use") return LookUpVariable(store, methods, copy_types, env, text);
    if (rule == "method_name") return LookUpMethod(store, methods, env, text);
    if (rule == "record_name") return LookUpConstructor(store, constructors, fields, env, text);
    if (rule == "field_label") return LookUpField(store, fields, checking, env, text);
    if (checking == Checking::kTypes && rule == "field") return CompleteField(store, env);
    if (checking == Checking::kTypes && rule == "shorthand_field")
      return CheckShorthandField(store, fields, copy_types, env, text);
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
  return MakeChecker(store, Checking::kSymbols, constructors, fields, nullptr, nullptr);
}

OnComplete CheckTypes(EnvStore* store, const ConstructorTable* constructors, const FieldTable* fields,
                      const MethodTable* methods, const CopyTypes* copy_types) {
  return MakeChecker(store, Checking::kTypes, constructors, fields, methods, copy_types);
}

}  // namespace harness
