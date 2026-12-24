"""The recursive expression fragment as source IR data (source.py). Already tail-transformed:
every recursive call follows consumed tokens.

    expr(E,T) ::= atom(E,U) tail(E,U,T)

    atom(E,T) ::= identifier(x)                              where Var(E,x,T)
    atom(E,T) ::= literal(E,T)
    atom(E,T) ::= "(" expr(E,T) ")"
    atom(E,T) ::= function_path(p) "(" args(E,Ts) ")"        where Func(E,p,Ts,T)

    tail(E,U,T) ::= epsilon                                  where U = T
    tail(E,U,T) ::= "." identifier(f) tail(E,V,T)            where Field(E,U,f,V)
    tail(E,U,T) ::= "." identifier(m) "(" args(E,Ts) ")" tail(E,V,T)
                                                             where Method(E,U,m,Ts,V)

    args(E,[]) ::= epsilon
    args(E,[T|Ts]) ::= expr(E,T) arg_tail(E,Ts)
    arg_tail(E,[]) ::= epsilon | ","
    arg_tail(E,[T|Ts]) ::= "," expr(E,T) arg_tail(E,Ts)

    literal(E,Bool) ::= "true" | "false"
    literal(E,Unit) ::= "(" ")"
    literal(E,Usize) ::= USIZE(s)                            where ValidUsize(E,s)

    function_path([x|xs]) ::= identifier(x) path_tail(xs)
    path_tail([]) ::= epsilon
    path_tail([x|xs]) ::= "::" identifier(x) path_tail(xs)

identifier(x): an ASCII identifier, not a Rust keyword and not a lone "_". USIZE(s): the
digits s immediately followed by "usize". Whitespace is allowed between tokens.
ValidUsize is a pure relation whose ground check accepts the digit strings denoting
0..2**64 - 1 (any length, leading zeros allowed): this fixture assumes a 64-bit platform.
"""

import re

from .source import (
    ENV_KIND,
    Atom,
    Cons,
    Constant,
    EnvAtoms,
    Equal,
    Grammar,
    LexicalRule,
    ListOf,
    LiteralText,
    Nil,
    Production,
    RelationRef,
    RelationSignature,
    RuleRef,
    RuleSignature,
    Strings,
    Suffixes,
    TheEnv,
    ValueKind,
    Variable,
)

TYPE, NAME, DIGITS = ValueKind("Type"), ValueKind("Name"), ValueKind("Digits")
TYPES, PATH = ListOf(TYPE), ListOf(NAME)
BOOL, UNIT, USIZE = (Atom(TYPE, n) for n in ("bool", "unit", "usize"))

RUST_KEYWORDS = frozenset("""
    as async await break const continue crate dyn else enum extern false fn for if impl in
    let loop match mod move mut pub ref return self Self static struct super trait true type
    unsafe use where while abstract become box do final macro override priv try typeof
    unsized virtual yield""".split())
IDENTIFIER_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*"
RESERVED = RUST_KEYWORDS | {"_"}

USIZE_MAX = 2**64 - 1
_USIZE_MAX_DIGITS = str(USIZE_MAX)


def valid_usize(s):
    """Ground check of ValidUsize (the Env argument excluded): the ASCII digit string s denotes
    a number in the 64-bit range. Works on any length: leading zeros are stripped, then the
    digits are compared with the bound by length and then lexicographically, without
    converting s to an int."""
    if not isinstance(s, str) or re.fullmatch(r"[0-9]+", s) is None:
        return False
    digits = s.lstrip("0") or "0"
    return (len(digits), digits) <= (len(_USIZE_MAX_DIGITS), _USIZE_MAX_DIGITS)


E, T, U, V, Ts = (Variable(n) for n in ("E", "T", "U", "V", "Ts"))
x, xs, f, m, p, s = (Variable(n) for n in ("x", "xs", "f", "m", "p", "s"))


def rule_ref(rule, *args):
    return RuleRef(rule, args)


def prod(rule, head, body=(), where=(), locals=()):
    return Production(rule, head, tuple(body), frozenset(where), frozenset(locals))


SIGNATURES = (
    RuleSignature("expr", (ENV_KIND, TYPE)),
    RuleSignature("atom", (ENV_KIND, TYPE)),
    RuleSignature("tail", (ENV_KIND, TYPE, TYPE)),
    RuleSignature("args", (ENV_KIND, TYPES)),
    RuleSignature("arg_tail", (ENV_KIND, TYPES)),
    RuleSignature("literal", (ENV_KIND, TYPE)),
    RuleSignature("function_path", (PATH,)),
    RuleSignature("path_tail", (PATH,)),
)

LEXICAL = (
    LexicalRule("identifier", NAME, IDENTIFIER_PATTERN, reserved=RESERVED),
    LexicalRule("USIZE", DIGITS, r"([0-9]+)usize", group=1),
)

RELATIONS = (
    RelationSignature("Var", (ENV_KIND, NAME, TYPE), "env"),
    RelationSignature("Field", (ENV_KIND, TYPE, NAME, TYPE), "env"),
    RelationSignature("Func", (ENV_KIND, PATH, TYPES, TYPE), "env"),
    RelationSignature("Method", (ENV_KIND, TYPE, NAME, TYPES, TYPE), "env"),
    RelationSignature("ValidUsize", (ENV_KIND, DIGITS), "pure", check=valid_usize),
)

DOMAINS = {
    ENV_KIND: TheEnv(),
    TYPE: EnvAtoms(),
    NAME: Strings(IDENTIFIER_PATTERN, RESERVED),
    DIGITS: Strings(r"[0-9]+"),
    TYPES: Suffixes((("Func", 2), ("Method", 3))),  # signature parameter lists and suffixes
    PATH: Suffixes((("Func", 1),)),  # function paths and their suffixes
}

USIZE_LITERAL = prod("literal", (E, Constant(USIZE, TYPE)), [rule_ref("USIZE", s)], [RelationRef("ValidUsize", (E, s))])

PRODUCTIONS = (
    prod("expr", (E, T), [rule_ref("atom", E, U), rule_ref("tail", E, U, T)]),

    prod("atom", (E, T), [rule_ref("identifier", x)], [RelationRef("Var", (E, x, T))]),
    prod("atom", (E, T), [rule_ref("literal", E, T)]),
    prod("atom", (E, T), [LiteralText("("), rule_ref("expr", E, T), LiteralText(")")]),
    prod("atom", (E, T), [rule_ref("function_path", p), LiteralText("("), rule_ref("args", E, Ts), LiteralText(")")],
         [RelationRef("Func", (E, p, Ts, T))]),

    prod("tail", (E, U, T), [], [Equal(U, T)]),
    prod("tail", (E, U, T), [LiteralText("."), rule_ref("identifier", f), rule_ref("tail", E, V, T)],
         [RelationRef("Field", (E, U, f, V))]),
    prod("tail", (E, U, T), [LiteralText("."), rule_ref("identifier", m), LiteralText("("), rule_ref("args", E, Ts),
                             LiteralText(")"), rule_ref("tail", E, V, T)],
         [RelationRef("Method", (E, U, m, Ts, V))]),

    prod("args", (E, Nil(TYPES))),
    prod("args", (E, Cons(T, Ts)), [rule_ref("expr", E, T), rule_ref("arg_tail", E, Ts)]),
    prod("arg_tail", (E, Nil(TYPES))),
    prod("arg_tail", (E, Nil(TYPES)), [LiteralText(",")]),
    prod("arg_tail", (E, Cons(T, Ts)), [LiteralText(","), rule_ref("expr", E, T), rule_ref("arg_tail", E, Ts)]),

    prod("literal", (E, Constant(BOOL, TYPE)), [LiteralText("true")]),
    prod("literal", (E, Constant(BOOL, TYPE)), [LiteralText("false")]),
    prod("literal", (E, Constant(UNIT, TYPE)), [LiteralText("("), LiteralText(")")]),
    USIZE_LITERAL,

    prod("function_path", (Cons(x, xs),), [rule_ref("identifier", x), rule_ref("path_tail", xs)]),
    prod("path_tail", (Nil(PATH),)),
    prod("path_tail", (Cons(x, xs),), [LiteralText("::"), rule_ref("identifier", x), rule_ref("path_tail", xs)]),
)

GRAMMAR = Grammar(SIGNATURES, LEXICAL, PRODUCTIONS, RELATIONS, DOMAINS)

# The same fragment without literal(E,Usize) ::= USIZE(s) where ValidUsize(E,s): USIZE
# captures a group of the token (not the whole text) and ValidUsize would need a search over
# digit strings, both outside the reference solver's initial scope (equation_solver.py).
EXPR_GRAMMAR_WITHOUT_USIZE = Grammar(SIGNATURES, LEXICAL, tuple(p for p in PRODUCTIONS if p is not USIZE_LITERAL),
                                     RELATIONS, DOMAINS)
