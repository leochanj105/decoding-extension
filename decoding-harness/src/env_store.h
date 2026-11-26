// Environments for the symbol and type checkers. The parser stores only integer
// environment ids in its states; this store maps each id to its contents. Records never
// change after they are added and ids are never reused, so a parser state's id always
// means the same thing.
//
// Records added for input that is later rolled back (a Probe, a refused TryAppend) stay
// in the store but are no longer referenced by any parser state.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "prefix_checker.h"

namespace harness {

// A type, named as written in the prompt: "bool", "usize", "Option<&'a mut [u8]>", ...
// An empty name is kUnknown. kIntegerLiteral is the type of the bare literal 0, which
// takes its type from context: it is accepted where i32 or usize is expected. Typed lets
// are checked for bool and i32, field values for bool, i32 and usize; other named types
// are used to look up methods.
struct Type {
  std::string name;
  bool operator==(const Type& other) const { return name == other.name; }
  bool operator!=(const Type& other) const { return name != other.name; }
  static const Type kUnknown, kBool, kI32, kUsize, kIntegerLiteral;
};
inline const Type Type::kUnknown{""};
inline const Type Type::kBool{"bool"};
inline const Type Type::kI32{"i32"};
inline const Type Type::kUsize{"usize"};
inline const Type Type::kIntegerLiteral{"{integer}"};

// A visible variable: its type, and whether its value has been moved out (set only when
// ownership checking is on).
struct Binding {
  Type type;
  bool moved = false;
};

// What is visible at a point of the program, plus what the unfinished let statement has
// collected so far.
struct EnvState {
  std::map<std::string, Binding> names;  // visible variables
  std::optional<std::string> pending;  // name declared by an unfinished let; not yet visible
  std::optional<Type> annotation;      // its type annotation, once type_name completes
  std::optional<Type> expr_type;       // type of the last completed expression
  std::optional<std::string> current_struct;  // struct of the literal being built, if any
  std::optional<Type> expected_field_type;    // declared type of the explicit field being built
  std::optional<Type> variable_type;          // type of the last completed variable use
  std::optional<Type> call_type;              // return type of the method call just completed
};

// Environment id -> immutable EnvState.
class EnvStore {
 public:
  // Environment 0 holds `initial`, every name of type kUnknown (symbol checking).
  explicit EnvStore(std::set<std::string> initial);

  // A store whose environment 0 holds `initial` with the given types (type checking).
  static EnvStore Typed(std::map<std::string, Type> initial);

  // Adds a record and returns its new id.
  int32_t Add(EnvState state);

  // The environment with this id. Throws std::out_of_range for an id that was never added.
  const EnvState& Get(int32_t id) const;

 private:
  std::vector<EnvState> states_;
};

// Constructor name -> the struct type it builds, e.g. for BitWriter::new
// {"BitWriter": "BitWriter", "Self": "BitWriter"}. Fixed for the whole function body.
using ConstructorTable = std::map<std::string, std::string>;

// Struct type -> (field name -> declared type, as written in the prompt), e.g. for
// BitWriter: output: Option<&'a mut [u8]>, len: usize, cur_bit: usize, count_only: bool.
// Only field names are checked so far; the types are kept for later.
using FieldTable = std::map<std::string, std::map<std::string, std::string>>;

// (receiver type, method name) -> return type, for zero-argument methods, e.g.
// {("Option<&'a mut [u8]>", "is_none"): "bool"}.
using MethodTable = std::map<std::pair<std::string, std::string>, std::string>;

// The types whose values are copied rather than moved, e.g. {"bool", "i32", "usize"}.
using CopyTypes = std::set<std::string>;

// The OnComplete callback for symbol checking (no types):
//   variable_use  its text must be in names (pending is not visible); otherwise the
//                 completion is rejected (kRejectCompletion). The id is unchanged.
//   binder        a new record: the same names, pending = the declared name.
//   let_stmt      a new record: names plus the pending name, nothing pending.
//   record_name   if `constructors` is given, the name must be in it; otherwise the
//                 completion is rejected. With `fields` too, the literal's struct (e.g.
//                 Self -> BitWriter) becomes current_struct, and a literal inside another
//                 one (current_struct already set) is rejected: nesting is not supported.
//   field_label   with `fields`, the label must be a field of current_struct.
//   record        with `fields`, current_struct is cleared again.
//   other rules   the id is unchanged.
// Only completed names are checked, so an unfinished unknown name (e.g. "out" on the way
// to "output") stays acceptable. `store` (and the tables, if given) must outlive the
// checker that uses the callback. Without `constructors`, constructor names are not
// checked; without `fields`, field labels are not. `fields` requires `constructors`.
OnComplete CheckSymbols(EnvStore* store, const ConstructorTable* constructors = nullptr,
                        const FieldTable* fields = nullptr);

// The OnComplete callback for type checking. Every let needs an annotation, bool or i32,
// and an initializer of that type: true, false, a plain integer literal (i32), or a
// variable of that type. Anything else in a let is rejected when the let completes.
//   variable_use  as in CheckSymbols.
//   binder        a new record: the same names, pending = the name, nothing collected.
//   type_name     a new record with annotation = bool, i32 or kUnknown.
//   expr          the record with expr_type = the expression's type: true/false bool,
//                 0 kIntegerLiteral, other plain digits i32, a name its variable's type,
//                 anything else kUnknown.
//   let_stmt      rejected unless annotation is bool or i32 and expr_type is compatible
//                 with it (equal, or 0 for i32); otherwise a new record with names plus
//                 pending: annotation.
//   record_name, record   as in CheckSymbols.
//   field_label   as in CheckSymbols; also records the field's declared type, as
//                 expected_field_type.
//   field         an explicit field whose declared type is bool, i32 or usize is rejected
//                 unless its value's type (expr_type) is compatible with it (equal, or 0
//                 for i32 and usize). Fields of other declared types are not checked yet.
//   shorthand_field  with `fields`, the name must be a field of current_struct and a
//                 visible variable, and when both types are known they must be equal.
// With `methods`, zero-argument calls x.m() are typed by their receiver:
//   variable_use  also records the variable's type, as variable_type.
//   method_name   m is looked up for the receiver's type: if that type is known and has
//                 no method m, the completion is rejected; otherwise call_type = m's
//                 return type.
//   expr          an expression that is a method call gets call_type as its type.
// With `copy_types`, values are moved (ownership checking, opt-in):
//   variable_use, shorthand_field   a moved variable is rejected.
//   shorthand_field   on success, a variable whose type is not in copy_types is moved.
//   A method receiver (x in x.m()) is only borrowed: it stays available.
//   other rules   the id is unchanged.
OnComplete CheckTypes(EnvStore* store, const ConstructorTable* constructors = nullptr,
                      const FieldTable* fields = nullptr, const MethodTable* methods = nullptr,
                      const CopyTypes* copy_types = nullptr);

}  // namespace harness
