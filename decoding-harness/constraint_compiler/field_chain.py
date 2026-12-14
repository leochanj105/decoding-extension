"""The field-chain fragment: grammar metadata and completion checks, as data objects.

    chain ::= v:variable_use "." f1:field_use "." f2:field_use
    variable_use ::= n:identifier
    field_use ::= n:identifier
    identifier ::= [a-z]+
"""

from .grammar import Lexical, Child, Literal
from .ir import (
    ENV,
    TEXT_ONLY,
    HasKey,
    Let,
    Lookup,
    Ref,
    Require,
    RuleSemantics,
    Tuple,
)

GRAMMAR = {
    "chain": (
        Child("v", "variable_use"),
        Literal("."),
        Child("f1", "field_use"),
        Literal("."),
        Child("f2", "field_use"),
    ),
    "variable_use": (Child("n", "identifier"),),
    "field_use": (Child("n", "identifier"),),
    "identifier": Lexical("[a-z]+"),
}

VARIABLES = Ref(ENV, "variables")
FIELDS = Ref(ENV, "fields")

# The variable must exist.
VARIABLE_USE = RuleSemantics(completion=(Require(HasKey(VARIABLES, Ref("n", "text"))),))

# No checks of its own: chain checks each field against the type before it.
FIELD_USE = RuleSemantics(completion=())

# Each field must exist on the type of what precedes it. The Lookup in statement 0 is safe:
# chain's completion runs only after variable_use (child v) has completed, which required
# the variable to exist. The last field's type is not computed: nothing uses it.
CHAIN = RuleSemantics(
    completion=(
        Let("t0", Lookup(VARIABLES, Ref("v", "text"))),  # statement 0
        Require(HasKey(FIELDS, Tuple((Ref("t0"), Ref("f1", "text"))))),  # statement 1
        Let("t1", Lookup(FIELDS, Tuple((Ref("t0"), Ref("f1", "text"))))),  # statement 2
        Require(HasKey(FIELDS, Tuple((Ref("t1"), Ref("f2", "text"))))),  # statement 3
    ),
)

SEMANTICS = {
    "chain": CHAIN,
    "variable_use": VARIABLE_USE,
    "field_use": FIELD_USE,
    "identifier": TEXT_ONLY,
}
