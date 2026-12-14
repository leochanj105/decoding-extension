"""Grammar metadata, kept separate from the constraint IR: for each rule, its labeled
children in grammar order. Terminals (such as ".") are not children. This is written by
hand; there is no grammar parser.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Child:
    label: str  # distinct within its rule, so repeated child rules are told apart
    rule: str


# A grammar is a mapping: rule name -> tuple of Child, in grammar order.
