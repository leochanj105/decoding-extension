// Tests for explicit field-label checking with CheckSymbols, for BitWriter::new: in
// `N { label: value }`, label must be a field of the struct N resolves to (Self ->
// BitWriter). Struct literals inside other literals are not supported yet and are
// rejected. Environment 0 is {output, len}. Only failures are printed.
#include "env_store.h"
#include "prefix_checker.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

using harness::PrefixChecker;

static int failures = 0;

#define CHECK(condition)                                  \
  do {                                                    \
    if (!(condition)) {                                   \
      printf("FAIL line %d: %s\n", __LINE__, #condition); \
      ++failures;                                         \
    }                                                     \
  } while (0)

static std::string ReadRustGrammar() {
  std::ifstream in(HARNESS_SOURCE_DIR "/grammars/rust_fragment_v0.ebnf");
  if (!in) {
    printf("cannot read the Rust grammar\n");
    exit(2);
  }
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

static const std::string kRust = ReadRustGrammar();
static const harness::ConstructorTable kConstructors = {{"BitWriter", "BitWriter"}, {"Self", "BitWriter"}};
// The fields of BitWriter, with their declared types, from bitwriter_new.prompt.txt.
static const harness::FieldTable kFields = {
    {"BitWriter",
     {{"output", "Option<&'a mut [u8]>"}, {"len", "usize"}, {"cur_bit", "usize"}, {"count_only", "bool"}}},
};

// count_only is a field of BitWriter (Self resolves to BitWriter).
static void TestKnownField() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store, &kConstructors, &kFields));
  CHECK(checker.TryAppend("{ Self { count_only: true } }"));
  CHECK(checker.CanStop());
}

// flag is not a field, even though a local variable flag exists: the ':' after it is
// refused (offset 30). Without the ':' it could still be a shorthand field.
static void TestUnknownField() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ let flag = true; Self { flag: true } }", &rejected_at));
  CHECK(rejected_at == 30);
}

// A literal inside another one is rejected: after the inner Self nothing can follow, so
// the space after it is refused (offset 25).
static void TestNestedLiteral() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { count_only: Self {} } }", &rejected_at));
  CHECK(rejected_at == 25);
}

// Two separate literals in a row are accepted: the first one clears current_struct when it
// completes.
static void TestSuccessiveLiterals() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store, &kConstructors, &kFields));
  CHECK(checker.TryAppend("{ let a = Self { len: len }; BitWriter { count_only: true } }"));
  CHECK(checker.CanStop());
}

// Without a field table, labels are not checked, as before.
static void TestNoFieldTable() {
  harness::EnvStore store({"output", "len"});
  PrefixChecker checker(kRust, "root", harness::CheckSymbols(&store, &kConstructors));
  CHECK(checker.TryAppend("{ Self { flag: true } }"));
  CHECK(checker.CanStop());
}

// Type checking: an explicit field's value must have the field's declared type (here bool
// for count_only). Parameters: output, len (types not supported here) and i: i32.
static const std::map<std::string, harness::Type> kTypedParameters = {
    {"output", harness::Type::kUnknown}, {"len", harness::Type::kUnknown}, {"i", harness::Type::kI32}};

// count_only is bool, and true is a bool.
static void TestFieldValueOfDeclaredType() {
  harness::EnvStore store = harness::EnvStore::Typed(kTypedParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  CHECK(checker.TryAppend("{ Self { count_only: true } }"));
  CHECK(checker.CanStop());
}

// i is an i32, not a bool. The space after i is still accepted (i could be a method
// receiver), so the '}' is refused (offset 23).
static void TestFieldValueOfOtherType() {
  harness::EnvStore store = harness::EnvStore::Typed(kTypedParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { count_only: i } }", &rejected_at));
  CHECK(rejected_at == 23);
}

// Method calls x.m(): x is looked up in the environment, m on x's type. The BitWriter::new
// parameters and the one method needed here, from the prompt.
static const std::map<std::string, harness::Type> kBitWriterParameters = {
    {"output", harness::Type{"Option<&'a mut [u8]>"}}, {"len", harness::Type{"usize"}}};
static const harness::MethodTable kMethods = {{{"Option<&'a mut [u8]>", "is_none"}, "bool"}};

// output is an Option<&'a mut [u8]>, whose is_none() returns bool, as count_only requires.
static void TestMethodOfReceiverType() {
  harness::EnvStore store = harness::EnvStore::Typed(kBitWriterParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods));
  CHECK(checker.TryAppend("{ Self { count_only: output.is_none() } }"));
  CHECK(checker.CanStop());
}

// len is a usize, which has no is_none: the '(' after the method name is refused (offset 32).
static void TestMethodOfOtherType() {
  harness::EnvStore store = harness::EnvStore::Typed(kBitWriterParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { count_only: len.is_none() } }", &rejected_at));
  CHECK(rejected_at == 32);
}

// Option<&'a mut [u8]> has no method unknown: the '(' is refused (offset 35).
static void TestUnknownMethod() {
  harness::EnvStore store = harness::EnvStore::Typed(kBitWriterParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields, &kMethods));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { count_only: output.unknown() } }", &rejected_at));
  CHECK(rejected_at == 35);
}

// Shorthand fields `Self { name }`: name must be a field of BitWriter and a visible variable
// of the field's type. The variables are given as the starting environment (a typed let
// supports only bool and i32 so far). The '}' or space after the name is refused (the
// space is still accepted when the name could begin an explicit `name: value` field).

// len is a field of type usize, and the local len is a usize.
static void TestShorthandOfDeclaredType() {
  harness::EnvStore store = harness::EnvStore::Typed({{"len", harness::Type{"usize"}}});
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  CHECK(checker.TryAppend("{ Self { len } }"));
  CHECK(checker.CanStop());
}

// The local len is a bool, not a usize: the '}' is refused (offset 13).
static void TestShorthandOfOtherType() {
  harness::EnvStore store = harness::EnvStore::Typed({{"len", harness::Type::kBool}});
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { len } }", &rejected_at));
  CHECK(rejected_at == 13);
}

// There is no local len: the '}' is refused (offset 13).
static void TestShorthandWithoutVariable() {
  harness::EnvStore store = harness::EnvStore::Typed({{"output", harness::Type{"Option<&'a mut [u8]>"}}});
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { len } }", &rejected_at));
  CHECK(rejected_at == 13);
}

// flag is a local bool but not a field of BitWriter, as shorthand or as a label: nothing can
// follow it, so the space after it is refused (offset 13).
static void TestShorthandNotAField() {
  harness::EnvStore store = harness::EnvStore::Typed({{"flag", harness::Type::kBool}});
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { flag } }", &rejected_at));
  CHECK(rejected_at == 13);
}

// The literal 0 takes its type from context: it fits cur_bit, a usize field. A bool, or
// a variable of another integer type, does not.

static void TestUsizeFieldFromZero() {
  harness::EnvStore store = harness::EnvStore::Typed(kTypedParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  CHECK(checker.TryAppend("{ Self { cur_bit: 0 } }"));
  CHECK(checker.CanStop());
}

// true is a bool; nothing can follow it here, so the space after it is refused (offset 22).
static void TestUsizeFieldFromBool() {
  harness::EnvStore store = harness::EnvStore::Typed(kTypedParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { cur_bit: true } }", &rejected_at));
  CHECK(rejected_at == 22);
}

// i keeps its declared type i32, not usize. The space after i is still accepted (i could
// be a method receiver), so the '}' is refused (offset 20).
static void TestUsizeFieldFromI32Variable() {
  harness::EnvStore store = harness::EnvStore::Typed(kTypedParameters);
  PrefixChecker checker(kRust, "root", harness::CheckTypes(&store, &kConstructors, &kFields));
  int rejected_at = -1;
  CHECK(!checker.TryAppend("{ Self { cur_bit: i } }", &rejected_at));
  CHECK(rejected_at == 20);
}

int main() {
  TestKnownField();
  TestUnknownField();
  TestNestedLiteral();
  TestSuccessiveLiterals();
  TestNoFieldTable();
  TestFieldValueOfDeclaredType();
  TestFieldValueOfOtherType();
  TestMethodOfReceiverType();
  TestMethodOfOtherType();
  TestUnknownMethod();
  TestShorthandOfDeclaredType();
  TestShorthandOfOtherType();
  TestShorthandWithoutVariable();
  TestShorthandNotAField();
  TestUsizeFieldFromZero();
  TestUsizeFieldFromBool();
  TestUsizeFieldFromI32Variable();
  printf("%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
